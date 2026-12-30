import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(sys.argv[1])
t = np.genfromtxt(folder/"trace.csv", delimiter=",", names=True)
if (folder/"theta.npy").exists():
    x = np.load(folder/"theta.npy",mmap_mode="r")
    # Diagonalize the centered snapshot Gram matrix.
    y = x-x[0]
    y -= y.mean(0)
    eig,vec = np.linalg.eigh(y@y.T)
    pc = vec[:,::-1][:,:2]*np.sqrt(eig[::-1][:2])
    fraction = eig[-2:].sum()/eig.sum()
    np.savetxt(folder/"pc.csv",np.column_stack((pc,np.full(len(pc),fraction))),
               delimiter=",",header="pc1,pc2,explained_fraction",comments="")
else:
    data = np.loadtxt(folder/"pc.csv",delimiter=",",skiprows=1)
    pc,fraction = data[:,:2],data[0,2]
x = pc
assert len(t)+1 == len(x)
label = "w067_warm_250" if folder.name=="evidence" else folder.name
fig,axs=plt.subplots(3,2,figsize=(12,10),layout="constrained")
fig.suptitle(f"Adam trajectory   /   {label}   /   P0 D0",fontsize=16)
a,b,c,d,e,f=axs.flat
s=t["step"]
a.plot(*pc.T,color="#a4b4c1",lw=1)
a.scatter(*pc.T,c=np.arange(len(x)),s=10,cmap="viridis")
for k in [0,10,50,len(t)]:
    if k<len(x):
        a.annotate(str(k),pc[k],xytext=(4,4),textcoords="offset points")
a.set_title(f"Parameter path: PC1 vs PC2 ({fraction:.1%} variance)")
for key,w,col in [("pde",1,"#047765"),("bc",1,"#3862ae"),("ic",10,"#cc5622")]:
    b.semilogy(s,w*t["fixed_"+key],label=f"{w} x {key}",color=col)
    c.semilogy(s,t["grad_"+("10ic" if key=="ic" else key)],label=f"{w} x {key}",color=col)
b.set_title("Fixed-point losses before update")
c.set_title("Gradient L2 norms on fixed points")
d.plot(s,t["cos_pde_ic"],label="PDE vs IC",color="#a34165")
d.plot(s,t["cos_update_neg_grad"],label="Adam vs -batch gradient",color="#047765")
d.axhline(0,c="gray",lw=.8)
d.set_title("Directional cosine")
e.plot(s,t["distance"],label="Distance from start")
e.plot(s,t["step_norm"].cumsum(),label="Path length")
e.set_title("Parameter displacement")
f.plot(np.arange(len(x)),np.r_[t["wake_before"][0],t["wake_after"]],label="Window end",c="#047765")
f.axhline(t["wake_ref"][0],color="#cc5622",ls="--",label="Previous end")
f.set_title("Wake reflection-odd RMS velocity")
for ax in axs.flat:
    ax.grid(alpha=.17)
    if ax!=a:
        ax.legend(fontsize=8)
        ax.set_xlabel("Adam step")
fig.savefig(folder/"path.png",dpi=150)
for i in [0,9,49,99,-1]:
    print(t[i][["step","fixed_pde","fixed_ic","grad_pde","grad_10ic","wake_after"]])
print("PCA",fraction,"arc",sum(t["step_norm"]),"distance",t["distance"][-1],
      "negative cos",sum(t["cos_pde_ic"]<0),"min wake",t["wake_after"].min(),
      "at",np.argmin(t["wake_after"])+1,"linear corr",np.corrcoef(t["dA_actual"],t["dA_linear"])[0,1])
