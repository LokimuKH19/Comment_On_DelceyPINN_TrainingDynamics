import numpy as np
import torch
from inspect_delcey import PINN, lift, plt
from delcey_watch import root

torch.set_num_threads(3)
folder=root/"warm_p0_d0"
net=PINN().requires_grad_(False)
fig,axs=plt.subplots(3,2,figsize=(11,7.5),layout="constrained")
times=torch.linspace(0,.4,21)
grid=torch.cartesian_prod(torch.linspace(-2,2,241),torch.linspace(-1,9,601)).flip(1)
cl=[]
for i in range(88):
    net.load_state_dict(torch.load(folder/f"w{i:03}.pt",map_location="cpu",weights_only=True))
    cl.extend(lift(net,times[1:]).flatten().tolist())
    if i+1 in (10,20,30,40,50,88):
        ax=axs.flat[(10,20,30,40,50,88).index(i+1)]
        fields=[]
        for xy in grid.split(4096):
            q=torch.cat((xy,torch.full_like(xy[:,:1],.4)),1).requires_grad_()
            u,v,p=net(q).unbind(1)
            fields.append(torch.autograd.grad(v.sum(),q,retain_graph=True)[0][:,0]-torch.autograd.grad(u.sum(),q)[0][:,1])
        im=ax.imshow(torch.cat(fields).reshape(241,601),origin="lower",extent=(-1,9,-2,2),vmin=-5,vmax=5,cmap="RdBu_r")
        ax.add_patch(plt.Circle((0,0),.5,color=".15"))
        ax.set_title(f"Window {i+1}    t* = {(i+1)*.4:g}")
fig.colorbar(im,ax=axs,label="Vorticity")
fig.savefig(folder/"wake_compare.png",dpi=130)
cl=np.array(cl)
idx=np.where((cl[:-1]<0)&(cl[1:]>=0))[0]
print("upcrossings",.02*(idx+1))
for i in range(0,80,10):
    a=cl[i*20:(i+10)*20]
    print(i+10,a.min(),a.max(),a.std())
