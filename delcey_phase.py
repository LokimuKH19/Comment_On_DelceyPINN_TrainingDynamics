"""Compare wake shape to previous-window endpoints at each Adam step."""
import sys
from pathlib import Path
import numpy as np
import torch
from delcey_windows import PINN
from delcey_path import wake

torch.set_num_threads(3)
folder = Path(sys.argv[1])
net = PINN().requires_grad_(False)
net.load_state_dict(torch.load(folder/"start.pt",map_location="cpu",weights_only=True))
xy = torch.cartesian_prod(torch.linspace(.6,5,45), torch.linspace(.025,1.5,30))
xy = torch.cat((xy,xy*xy.new_tensor([1,-1])))
def field(t):
    return wake(net,torch.cat((xy,torch.full_like(xy[:,:1],t)),1)).flatten()

previous = folder/"previous.pt"
if previous.exists():
    net.load_state_dict(torch.load(previous,map_location="cpu",weights_only=True))
elif "_warm_" not in folder.name:
    raise FileNotFoundError(previous)
u0,u1 = field(0),field(.4)
direction = u1-u0
if direction.norm() < 1e-8:
    raise ValueError("Degenerate reference chord")
def project(u):
    alpha = (u-u0)@direction / direction.square().sum()
    return alpha.item(), ((u-u0-alpha*direction).norm()/direction.norm()).item()

rows = []
for k,p in enumerate(np.load(folder/"theta.npy",mmap_mode="c")):
    torch.nn.utils.vector_to_parameters(torch.from_numpy(p),net.parameters())
    rows.append((k,*project(field(0)),*project(field(.4))))
np.savetxt(folder/"projection.csv",rows,delimiter=",",header="step,start,start_perp,end,end_perp",comments="")
print(np.array(rows)[[0,1,10,50,100,-1]])
