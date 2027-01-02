"""Render committed windows on CPU, independently of the CUDA trainer."""
import argparse
import csv
import time
import traceback
import numpy as np
import torch
from inspect_delcey import plt, PINN, lift
from delcey_watch import root, tags, rows


def save(fig, folder, name):
    tmp = folder / (name + ".tmp")
    fig.savefig(tmp, format="png", dpi=155, bbox_inches="tight")
    plt.close(fig)
    tmp.replace(folder / (name + ".png"))


def report(folder, val, archive=False):
    n = len(val)
    label = f"{folder.name}    /    Re 100    /    {n} windows    /    t* = {n*.4:.1f}"
    net = PINN().eval().requires_grad_(False)
    tau = torch.linspace(0,.4,21)
    q = torch.stack((torch.full_like(tau,4.),torch.zeros_like(tau),tau),1)
    signals = []
    for i in range(n):
        net.load_state_dict(torch.load(folder/f"w{i:03}.pt",map_location="cpu",weights_only=True))
        signals.append(torch.column_stack((tau+.4*i,lift(net,tau),net(q)[:,1])).numpy())
    t,cl,v = np.concatenate(signals).T
    fig,axes = plt.subplots(3,2,figsize=(13,9),layout="constrained")
    fig.suptitle(label)
    a,b,c,d,e,f = axes.flat
    steps = [r for r in rows(folder/"steps.csv") if int(r["window"])==n-1]
    for key in ("pde","bc","ic","hidden"):
        a.semilogy([int(r["step"]) for r in steps],[float(r[key]) for r in steps],label=key)
    ends = .4*np.arange(1,n+1)
    for key in ("pde","bc","uv_ic","hidden"):
        b.semilogy(ends,[float(r[key]) for r in val],".-",label=key)
    c.plot(t,cl,color="#007a73")
    d.plot(t,v,color="#b14a23")
    e.plot(ends[:-1],[float(r["cl_jump"]) for r in val[1:]],".-",color="#8348ac")
    a.legend(ncol=4,fontsize=8)
    b.legend(ncol=4,fontsize=8)
    for ax,title in zip([a,b,c,d,e],["Last window / raw training terms","Fixed validation points","Lift coefficient","V at (4, 0)","Absolute lift jump at interface"]):
        ax.set_title(title)
        ax.set_xlabel("Adam step" if ax is a else "t*")
        ax.grid(alpha=.2)
    f.axis("off")
    data=[]
    for key in ("pde","bc","uv_ic","hidden","cl_jump"):
        x=[float(r[key]) for r in val[1:]]
        if x:
            data.append([key,*[f"{v:.3e}" for v in np.percentile(x,[25,50,75])]])
    if data:
        f.set_title("Validation / windows 2 to "+str(n))
        f.table(cellText=data,colLabels=["Metric","Q1","Median","Q3"],loc="center").scale(1,1.55)
    target=folder/"milestones"/f"window_{n:03}" if archive else folder
    target.mkdir(parents=True,exist_ok=True)
    save(fig,target,"statistics")

    x,y = torch.linspace(-1.5,9,841),torch.linspace(-2.5,2.5,401)
    fields=[]
    for xy in torch.cartesian_prod(y,x).flip(1).split(4096):
        pts=torch.cat((xy,torch.full_like(xy[:,:1],.4)),1).requires_grad_()
        u,v,p=net(pts).unbind(1)
        du=torch.autograd.grad(u.sum(),pts,retain_graph=True)[0]
        dv=torch.autograd.grad(v.sum(),pts)[0]
        fields.append(torch.stack((u,v,p,dv[:,0]-du[:,1])).detach())
    u,v,p,w=torch.cat(fields,1).reshape(4,len(y),len(x)).numpy()
    p-=net(torch.tensor([[-4.49,.01,.4]]))[0,2].item()
    x,y=x.numpy().astype(float),y.numpy().astype(float)
    mask=x[None,:]**2+y[:,None]**2<=.25
    fig,axs=plt.subplots(2,2,figsize=(16,8.6),layout="constrained")
    fig.suptitle(label+"    /    final validated wake")
    for ax,z,title,lo,hi in zip(axs.flat,[u,v,p,w],["U + streamlines","V","P relative to (-4.49, 0.01)","Vorticity"],[-.5,-.8,-1.5,-5],[1.5,.8,1.5,5]):
        im=ax.imshow(z,extent=(-1.50625,9.00625,-2.50625,2.50625),origin="lower",cmap="RdBu_r",vmin=lo,vmax=hi)
        if z is u:
            ax.streamplot(np.linspace(x[0],x[-1],len(x)),np.linspace(y[0],y[-1],len(y)),
                          np.ma.masked_where(mask,u),np.ma.masked_where(mask,v),
                          density=(3.2,2.1),color="#212832",linewidth=.48,arrowsize=.65)
        ax.add_patch(plt.Circle((0,0),.5,color="#20252b",zorder=5))
        ax.set(title=title,xlabel="x/D",ylabel="y/D")
        fig.colorbar(im,ax=ax,shrink=.72,extend="both")
    save(fig,target,"final_field")
    if archive:
        return
    (folder/"report_window.txt").write_text(str(n))
    print(label,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(4)
    while True:
        finished=0
        for tag in tags:
            folder=root/tag
            val=rows(folder/"validation.csv")
            if not val:
                continue
            try:
                marker=folder/"report_window.txt"
                if not marker.exists() or marker.read_text()!=str(len(val)) or not all(
                        (folder/name).exists() for name in ("statistics.png","final_field.png")):
                    report(folder,val)
                for n in (10,20,30,40,50,60,70,80,88):
                    if n<=len(val) and not (folder/"milestones"/f"window_{n:03}"/"final_field.png").exists():
                        report(folder,val[:n],True)
                finished+=len(val)>=88
            except Exception:
                plt.close("all")
                if not args.watch:
                    raise
                traceback.print_exc()
        if not args.watch or finished==len(tags):
            break
        time.sleep(30)
