"""Replay the start of a formal window, keeping the formal trainer untouched."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector as flat
from delcey_windows import PINN, losses, apply_init


def wake(net, q):
    # Odd part under vector reflection: streamwise odd, transverse even.
    top, bottom = net(q)[:, :2].chunk(2)
    return .5 * torch.stack((top[:, 0]-bottom[:, 0], top[:, 1]+bottom[:, 1]), 1)


def run(a):
    src = Path("DelceyFormal100/warm_p0_d0")
    dest = Path("DelceyPaths") / f"w{a.window:03}_{a.init}_{a.steps}"
    dest.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(10492)
    net, prev = PINN().cuda(), PINN().cuda().requires_grad_(False)
    initial = {k:v.clone() for k,v in net.state_dict().items()}
    prev.load_state_dict(net.state_dict())
    ps = list(net.parameters())
    opt = torch.optim.Adam(ps, lr=.0001, capturable=True, fused=True)
    first = torch.ones((), device="cuda")

    def step():
        opt.zero_grad(set_to_none=True)
        t = losses(net, prev, first, False, False, 1024)
        (t[0]+t[1]+10*t[2]+0*t[3]).backward()
        opt.step()
        return t.detach()

    for _ in range(5):
        step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        terms = step()
    for state in opt.state.values():
        for v in state.values():
            v.zero_()
    prev.load_state_dict(torch.load(src/f"w{a.window-1:03}.pt", weights_only=True))
    net.load_state_dict(prev.state_dict())
    first.zero_()
    torch.cuda.manual_seed(400000+a.window-1)
    apply_init(net,prev,initial,a.init,.01)
    xy = torch.cartesian_prod(torch.linspace(.6,5,45),torch.linspace(.025,1.5,30)).cuda()
    xy = torch.cat((xy,xy*xy.new_tensor([1,-1])))
    q = torch.cat((xy,torch.full_like(xy[:,:1],.4)),1)
    ref = wake(prev,q)
    amp = lambda w: w.square().sum(1).mean().sqrt()
    def cosine(x,y):
        return (x@y)/(x.norm()*y.norm()).clamp_min(1e-30)
    def gradient(t):
        return flat(torch.autograd.grad(t,ps,retain_graph=True))
    start = flat(ps).detach()
    path = np.lib.format.open_memmap(dest/"theta.npy",mode="w+",dtype="float32",
                                     shape=(a.steps+1,start.numel()))
    path[0] = start.cpu().numpy()
    torch.save(net.state_dict(),dest/"start.pt")
    torch.save(prev.state_dict(),dest/"previous.pt")
    torch.cuda.manual_seed(200000+a.window)
    with (dest/"trace.csv").open("w",newline="") as f:
        log = csv.writer(f)
        log.writerow("step,pde,bc,ic,hidden,fixed_pde,fixed_bc,fixed_ic,cos_pde_ic,cos_update_neg_grad,cos_update_neg_pde,cos_update_neg_ic,grad_pde,grad_bc,grad_10ic,step_norm,distance,wake_before,wake_after,wake_ref,dA_linear,dA_actual".split(","))
        for k in range(1,a.steps+1):
            with torch.random.fork_rng(devices=[0]):
                torch.cuda.manual_seed(300000)
                test = losses(net,prev,first,False,False,4096)
                gp,gb,gi = [gradient(t) for t in (test[0],test[1],10*test[2])]
            before = amp(wake(net,q))
            ga = gradient(before)
            old = flat(ps).detach()
            graph.replay()
            new = flat(ps).detach()
            delta = new-old
            g = flat([p.grad for p in ps])
            after = amp(wake(net,q)).detach()
            path[k] = new.cpu().numpy()
            row = torch.stack([*terms,*test[:3],cosine(gp,gi),cosine(delta,-g),
                               cosine(delta,-gp),cosine(delta,-gi),gp.norm(),gb.norm(),gi.norm(),
                               delta.norm(),(new-start).norm(),before,after,amp(ref),ga@delta,after-before])
            log.writerow([k,*row.detach().tolist()])
    path.flush()
    with (src/"steps.csv").open() as f:
        original = {int(r["step"]):r for r in csv.DictReader(f) if int(r["window"])==a.window}
    with (dest/"trace.csv").open() as f:
        rows = list(csv.DictReader(f))
    for k in (1,250,a.steps):
        if k in original and k<=a.steps:
            print(k, [(n,rows[k-1][n],original[k][n]) for n in ("pde","ic")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--window",type=int,default=67)
    parser.add_argument("--steps",type=int,default=250)
    parser.add_argument("--init",choices=["warm","scratch","noisy","lastlayer"],default="warm")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(parser.parse_args())
