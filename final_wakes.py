"""Matched endpoint vorticity from all 16 final checkpoints."""
import torch
from inspect_delcey import PINN, plt
from delcey_watch import root,tags

torch.set_num_threads(3)
net=PINN().requires_grad_(False)
grid=torch.cartesian_prod(torch.linspace(-2,2,161),torch.linspace(-1,9,401)).flip(1)
fig,axes=plt.subplots(4,4,figsize=(16,7),layout="constrained")
for i,tag in enumerate(tags):
    net.load_state_dict(torch.load(root/tag/"w087.pt",map_location="cpu",weights_only=True))
    fields=[]
    for xy in grid.split(4096):
        q=torch.cat((xy,torch.full_like(xy[:,:1],.4)),1).requires_grad_()
        u,v,p=net(q).unbind(1)
        fields.append(torch.autograd.grad(v.sum(),q,retain_graph=True)[0][:,0]-torch.autograd.grad(u.sum(),q)[0][:,1])
    ax=axes.flat[i]
    im=ax.imshow(torch.cat(fields).reshape(161,401),origin="lower",extent=(-1,9,-2,2),vmin=-5,vmax=5,cmap="RdBu_r")
    ax.add_patch(plt.Circle((0,0),.5,color=".15"))
    ax.set(xticks=[],yticks=[])
    if i<4:
        ax.set_title(tag.split("_",1)[1].replace("_","").upper())
    if i%4==0:
        ax.set_ylabel(tag.split("_")[0])
fig.colorbar(im,ax=axes,label="Vorticity at t* = 35.2")
fig.savefig("evidence/wakes88.png",dpi=110)
