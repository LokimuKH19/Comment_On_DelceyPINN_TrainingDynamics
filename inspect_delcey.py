import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from delcey_windows import PINN, grad


def lift(net, times):
    theta = (torch.arange(200, device=times.device)+.5) * (2*torch.pi/200)
    nx, ny = theta.cos().repeat(len(times)), theta.sin().repeat(len(times))
    q = torch.stack((.5*nx,.5*ny,times.repeat_interleave(200)),1).requires_grad_()
    u,v,p = net(q).unbind(1)
    du,dv = grad(u,q),grad(v,q)
    traction = .01*(du[:,1]+dv[:,0])*nx + (.02*dv[:,1]-p)*ny
    return (2*torch.pi)*traction.view(-1,200).mean(1,keepdim=True).detach()


def inspect(folder):
    net = PINN().eval().requires_grad_(False)
    x = torch.linspace(-1, 8, 451)
    y = torch.linspace(-2, 2, 201)
    grid = torch.cartesian_prod(y, x).flip(1)
    probe = torch.tensor([[-4.49,.01],[0,.8],[1,0],[4,0]])
    times = torch.linspace(0, .4, 21)
    q = torch.cat((probe.repeat(21,1), times.repeat_interleave(4)[:,None]), 1)
    signals, jumps, snaps = [], [], []
    files = sorted(folder.glob("w*.pt"))
    for i, file in enumerate(files):
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        data = net(q).reshape(21,4,3)
        data[:,:,2] -= data[:,0:1,2].clone()
        if i:
            jumps.append([i*.4, *(data[0,1:]-last[1:]).flatten().tolist()])
        last = data[-1]
        signals.append(torch.cat((times[:,None]+.4*i,data[:,1:].flatten(1),lift(net,times)),1)[int(i>0):])
        if i in (4, 11, 24, 49, 59, 64, 69, len(files)-1):
            fields = []
            for xy in grid.split(4096):
                points = torch.cat((xy,torch.full_like(xy[:,:1],.4)),1).requires_grad_()
                u,v,p = net(points).unbind(1)
                omega = grad(v,points)[:,0]-grad(u,points)[:,1]
                fields.append(torch.stack((omega,v),1).detach())
            field = torch.cat(fields).reshape(len(y),len(x),2).numpy()
            snaps.append(((i+1)*.4,field))
    header = "t,uA,vA,pA,uB,vB,pB,uC,vC,pC"
    a = torch.cat(signals).numpy()
    np.savetxt(folder/"probes.csv",a,delimiter=",",header=header+",CL",comments="")
    np.savetxt(folder/"jumps.csv",jumps,delimiter=",",header=header,comments="")
    np.savez_compressed(folder/"wake.npz",x=x.numpy(),y=y.numpy(),t=[s[0] for s in snaps],
                        omega_v=np.stack([s[1] for s in snaps]))
    for group,name in [(snaps[:4],"wake"),(snaps[4:],"shedding")]:
        if group:
            plot_fields(folder,group,name)
    return a


def plot_fields(folder,snaps,name):
    fig, axes = plt.subplots(len(snaps),2,figsize=(12,2.85*len(snaps)),squeeze=False)
    for row,(t,field) in zip(axes,snaps):
        for j,ax in enumerate(row):
            limit = (4,.6)[j]
            im=ax.imshow(field[:,:,j],extent=(-1,8,-2,2),origin="lower",cmap="RdBu_r",vmin=-limit,vmax=limit)
            ax.add_patch(plt.Circle((0,0),.5,color="0.18"))
            ax.set_title(f"{('Vorticity','V')[j]}    t* = {t:g}")
            fig.colorbar(im,ax=ax,shrink=.75)
    fig.tight_layout()
    fig.savefig(folder/f"{name}.png",dpi=110)
    plt.close(fig)
    

def report(folder,a):
    tail = a[:,0]>=8
    if tail.any():
        d = np.loadtxt(folder/"jumps.csv",delimiter=",",skiprows=1)
        print(folder,"pA jump median 2<=t*<10",np.median(abs(d[(d[:,0]>=2)&(d[:,0]<10),3])),
              "V range B,C",np.ptp(a[tail][:,[5,8]],axis=0))
        t = a[tail,0]
        cl = a[tail,-1]-a[tail,-1].mean()
        idx = np.where((cl[:-1]<0)&(cl[1:]>=0))[0]
        crossings = t[idx]-cl[idx]*np.diff(t)[idx]/np.diff(cl)[idx]
        print("CL upward crossings after t*=8",crossings)
    return a


if __name__ == "__main__":
    torch.set_num_threads(4)
    root = Path(sys.argv[1])
    fig,axs=plt.subplots(4,1,figsize=(10,8),sharex=True)
    for folder in sorted(root.glob("*/history.csv")):
        a=inspect(folder.parent)
        report(folder.parent,a)
        for ax,k,label in zip(axs,[3,5,8,10],["pA - pref","V at x/D=1","V at x/D=4","CL"]):
            ax.plot(a[:,0],a[:,k],label=folder.parent.name)
            ax.set_ylabel(label)
    axs[0].legend()
    axs[-1].set_xlabel("t U/D")
    fig.tight_layout()
    fig.savefig(root/"comparison.png",dpi=150)
