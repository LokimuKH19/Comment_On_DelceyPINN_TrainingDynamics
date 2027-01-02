"""Continuous-time cylinder PINN, arXiv:2611.33489 eqs. 1-3 and 6.

Modified for initialization x constraint ablation:
  --init warm|scratch|noisy|lastlayer|all
  --mode all|both|consistent|velocity|pressure|div
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

STOP_FILE = ".stop_requested"
STOP_EXIT = 75


class StopRequested(Exception):
    """A user stop was requested; the last completed window is already saved."""


class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("space", torch.randn(2, 128) * 2.5)
        self.register_buffer("time", torch.randn(1, 128) * .25)
        self.net = nn.Sequential(
            nn.Linear(512, 193), nn.GELU(),
            nn.Linear(193, 193), nn.GELU(),
            nn.Linear(193, 193), nn.GELU(),
            nn.Linear(193, 3),
        )

    def forward(self, q):
        z = torch.cat((q[:, :2] @ self.space, q[:, 2:] @ self.time), 1)
        return self.net(torch.cat((z.sin(), z.cos()), 1))


def grad(a, q):
    return torch.autograd.grad(a.sum(), q, create_graph=True)[0]


def losses(net, prev, first, pressure_ic, div_t, n, report_pressure=False):
    def rand(m, d=1):
        return torch.rand(m, d, device="cuda")

    def interior(m):
        xy = torch.cat((14.3 * rand(m) - 5, 10 * rand(m) - 5), 1)
        return xy, (xy.square().sum(1) > .25).float()

    xy, mask = interior(n)
    q = torch.cat((xy, .4 * rand(n)), 1).requires_grad_()
    u, v, p = net(q).unbind(1)
    du, dv, dp = [grad(a, q) for a in (u, v, p)]

    div = du[:, 0] + dv[:, 1]
    res = div.square()
    for i, d in enumerate((du, dv)):
        lap = grad(d[:, 0], q)[:, 0] + grad(d[:, 1], q)[:, 1]
        res = res + (
            d[:, 2] + u * d[:, 0] + v * d[:, 1] + dp[:, i] - .01 * lap
        ).square()

    hidden = grad(div, q)[:, 2].square()
    pde = (mask * res).sum() / mask.sum()
    ht = (mask * hidden).sum() / mask.sum()

    m = n // 4
    theta = 2 * torch.pi * rand(m)
    wall = torch.cat((.5 * theta.cos(), .5 * theta.sin(), .4 * rand(m)), 1)
    inlet = torch.cat((torch.full_like(theta, -5), 10 * rand(m) - 5, .4 * rand(m)), 1)
    side = torch.cat(
        (14.3 * rand(m) - 5, 10 * rand(m).round() - 5, .4 * rand(m)), 1
    ).requires_grad_()

    a, b, c = net(torch.cat((wall, inlet, side))).chunk(3)
    bc = a[:, :2].square().sum(1).mean() + (
        (b[:, 0] - 1).square() + b[:, 1].square()
    ).mean()
    bc = bc + (c[:, 1].square() + grad(c[:, 0], side)[:, 1].square()).mean()

    xy, mask = interior(n)
    t = torch.zeros_like(xy[:, :1])
    ic = net(torch.cat((xy, t), 1))
    with torch.no_grad():
        past = prev(torch.cat((xy, t + .4), 1))
        init = torch.stack((.5 + (xy[:, 1] >= 0).float(), t[:, 0], t[:, 0]), 1)
        target = torch.where(first.bool(), init, past)

    err = (ic - target).square()
    jump = err[:, 0] + err[:, 1] + int(pressure_ic) * (1 - first) * err[:, 2]
    initial = (jump * mask).sum() / mask.sum()

    if report_pressure:
        return torch.stack((pde, bc, initial, ht, (mask * err[:,2]).sum()/mask.sum()))
    return torch.stack((pde, bc, initial, ht))


def apply_init(net, prev, init_state, mode, noise_scale):
    """Initialize net at the start of a new window.

    prev always remains the previous window's final network and is used as
    the IC target. Only net's starting weights are changed.
    """
    if mode == "warm":
        return

    if mode == "scratch":
        net.load_state_dict(init_state)
        return

    if mode == "noisy":
        net.load_state_dict(prev.state_dict())
        with torch.no_grad():
            for p in net.parameters():
                p.add_(noise_scale * torch.randn_like(p))
        return

    if mode == "lastlayer":
        net.load_state_dict(prev.state_dict())
        sd = net.state_dict()
        for k, v in sd.items():
            if k.startswith("net.6."):
                v.copy_(init_state[k])
        return

    raise ValueError(f"unknown init mode: {mode}")


def train(args, init_mode, pressure_ic, div_t):
    from inspect_delcey import lift
    torch.manual_seed(10492)

    tag = f"{init_mode}_p{int(pressure_ic)}_d{int(div_t)}"
    out = Path(args.root) / tag
    out.mkdir(exist_ok=True, parents=True)

    print("\n" + "=" * 78, flush=True)
    print(f"[train] start tag={tag}", flush=True)
    print(f"[train] init={init_mode} pressure_ic={pressure_ic} div_t={div_t}", flush=True)
    print(f"[train] root={Path(args.root).resolve()} out={out.resolve()}", flush=True)
    print(
        f"[train] device={torch.cuda.get_device_name()} "
        f"torch={torch.__version__} cuda={torch.version.cuda}",
        flush=True,
    )
    print(
        f"[train] windows={args.windows} steps={args.steps} "
        f"points={args.points} resume={args.resume} noise_scale={args.noise_scale}",
        flush=True,
    )
    print("=" * 78, flush=True)
    if (out.parent / STOP_FILE).exists():
        raise StopRequested(f"{tag}: stop requested before starting")

    net, prev = PINN().cuda(), PINN().cuda().requires_grad_(False)
    prev.load_state_dict(net.state_dict())

    init_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

    first = torch.ones((), device="cuda")
    opt = torch.optim.Adam(
        net.parameters(), lr=.0001, capturable=True, fused=True
    )

    def step():
        opt.zero_grad(set_to_none=True)
        terms = losses(net, prev, first, pressure_ic, div_t, args.points)
        loss = terms[0] + terms[1] + 10 * terms[2] + int(div_t) * terms[3]
        loss.backward()
        opt.step()
        return terms.detach()

    print("[graph] warmup 5 steps...", flush=True)
    for _ in range(5):
        step()

    print("[graph] capturing CUDA graph...", flush=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        terms = step()
    print("[graph] capture done", flush=True)

    net.load_state_dict(prev.state_dict())

    if args.resume:
        resume_path = out / f"w{args.resume - 1:03}.pt"
        saved = torch.load(resume_path, map_location="cuda", weights_only=True)
        prev.load_state_dict(saved)
        net.load_state_dict(saved)
        first.zero_()
        torch.cuda.manual_seed(400000 + args.resume - 1)
        print(f"[resume] loaded {resume_path}, first=0", flush=True)

    start = time.monotonic()

    if args.resume:
        with (out / "history.csv").open() as history:
            start -= float(list(csv.DictReader(history))[-1]["seconds"])
    mode = "a" if args.resume else "w"
    with (out / "history.csv").open(mode, newline="") as f, (out / "steps.csv").open(mode, newline="") as live, (out / "validation.csv").open(mode, newline="") as val:
        trace, validation = csv.writer(live), csv.writer(val)
        if not args.resume:
            trace.writerow(["window","step","pde","bc","ic","hidden","seconds"])
            validation.writerow(["window","pde","bc","uv_ic","hidden","cl_start","cl_end","cl_jump"])
        log = csv.writer(f)
        if not args.resume:
            log.writerow(["window", "end", "pde", "bc", "ic", "hidden", "seconds"])

        for w in range(args.resume, args.windows):
            end_t = .4 * (w + 1)

            if w > 0:
                print(
                    f"[window {w:03d}] begin end={end_t:.3f} "
                    f"init={init_mode} first={int(first.item())}",
                    flush=True,
                )
                apply_init(net, prev, init_state, init_mode, args.noise_scale)

                with torch.no_grad():
                    delta = sum(
                        (p - q).square().sum()
                        for p, q in zip(net.parameters(), prev.parameters())
                    ).sqrt()
                print(
                    f"[window {w:03d}] init_delta=||net-prev||_2={delta.item():.4e}",
                    flush=True,
                )
            else:
                print(
                    f"[window {w:03d}] begin end={end_t:.3f} "
                    f"first={int(first.item())} (initial network)",
                    flush=True,
                )

            for state in opt.state.values():
                for value in state.values():
                    value.zero_()

            # Pair the CUDA graph's collocation draws across initialization strategies.
            torch.cuda.manual_seed(200000 + w)
            for k in range(1, args.steps + 1):
                graph.replay()
                if k == 1 or k % 250 == 0 or k == args.steps:
                    stats = terms.tolist()
                    if not np.isfinite(stats).all():
                        raise ArithmeticError((tag, w, k, stats))
                    trace.writerow([w,k,*stats,time.monotonic()-start])
                    live.flush()

            stats = terms.tolist()
            if not np.isfinite(stats).all():
                raise ArithmeticError(stats)

            loss = stats[0] + stats[1] + 10 * stats[2] + int(div_t) * stats[3]
            elapsed = time.monotonic() - start
            row = [w, end_t, *stats, elapsed]
            log.writerow(row)
            f.flush()

            print(
                f"[window {w:03d}] end   "
                f"pde={stats[0]:.4e} bc={stats[1]:.4e} "
                f"ic={stats[2]:.4e} hidden={stats[3]:.4e} "
                f"loss={loss:.4e} elapsed={elapsed:.1f}s",
                flush=True,
            )

            save_path = out / f"w{w:03d}.pt"
            torch.cuda.manual_seed(300000)
            *metrics, p_ic = losses(net, prev, first, False, False, 4096, True).detach().tolist()
            cl0, cl1 = lift(net, torch.tensor([0.,.4], device="cuda")).flatten().tolist()
            jump = abs(cl0-lift(prev,torch.tensor([.4],device="cuda")).item()) if w else ""
            if not np.isfinite([*metrics, cl0, cl1]).all():
                raise ArithmeticError((tag,w,metrics,cl0,cl1))
            torch.save(net.state_dict(), save_path.with_suffix(".tmp"))
            save_path.with_suffix(".tmp").replace(save_path)
            validation.writerow([w,*metrics,cl0,cl1,jump])
            val.flush()
            with (out/"pressure.csv").open("a" if w else "w", newline="") as extra:
                writer = csv.writer(extra)
                if not w or extra.tell()==0:
                    writer.writerow(["window","p_ic"])
                writer.writerow([w,p_ic if w else ""])
            torch.cuda.manual_seed(400000 + w)
            print(f"[window {w:03d}] saved {save_path}", flush=True)

            prev.load_state_dict(net.state_dict())
            first.zero_()
            if (out.parent / STOP_FILE).exists():
                print(f"[window {w:03d}] stop requested; checkpoint saved, exiting", flush=True)
                raise StopRequested(f"{tag} window {w}")

    print(
        f"[train] done tag={tag} total={time.monotonic() - start:.1f}s "
        f"history={out / 'history.csv'}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--windows", type=int, default=25)
    parser.add_argument("--resume", type=int, default=0)
    parser.add_argument("--points", type=int, default=1024)
    parser.add_argument("--root", default="DelceyRe100")

    parser.add_argument(
        "--init",
        choices=["warm", "scratch", "noisy", "lastlayer", "all"],
        default="warm",
        help="window initialization strategy; 'all' runs all four",
    )
    parser.add_argument("--noise-scale", type=float, default=0.01)

    parser.add_argument(
        "--mode",
        choices=["all", "both", "consistent", "velocity", "pressure", "div"],
        default="all",
        help=(
            "all = 4 constraint combos; both/consistent = p+div; "
            "velocity = neither; pressure = p only; div = div_t only"
        ),
    )
    args = parser.parse_args()
    if args.init == args.mode == "all" and args.root == "DelceyRe100":
        args.root = "DelceyFormal100"
    if args.init == args.mode == "all" and not args.resume and any(Path(args.root).glob("*/history.csv")):
        parser.error("Existing experiments found. Choose a fresh --root.")

    if args.mode == "all":
        configs = [
            (False, False),  # velocity junction
            (True, False),   # pressure IC only
            (False, True),   # L_div,t only
            (True, True),    # consistent junction
        ]
    elif args.mode in ("both", "consistent"):
        configs = [(True, True)]
    elif args.mode == "velocity":
        configs = [(False, False)]
    elif args.mode == "pressure":
        configs = [(True, False)]
    elif args.mode == "div":
        configs = [(False, True)]
    else:
        raise ValueError(args.mode)

    init_modes = (
        ["warm", "scratch", "noisy", "lastlayer"]
        if args.init == "all"
        else [args.init]
    )

    print("[main] args =", vars(args), flush=True)
    print(f"[main] init_modes = {init_modes}", flush=True)
    print(f"[main] configs (pressure_ic, div_t) = {configs}", flush=True)

    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            for init_mode in init_modes:
                for pressure_ic, div_t in configs:
                    train(args, init_mode, pressure_ic, div_t)
    except StopRequested as exc:
        print(f"[stop] {exc}; exiting cleanly at window boundary", flush=True)
        sys.exit(STOP_EXIT)
