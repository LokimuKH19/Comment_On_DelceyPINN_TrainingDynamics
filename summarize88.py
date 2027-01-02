"""Export matched-window diagnostics. Run from the repository root."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from delcey_watch import tags,root

out=Path("evidence")
source=out/"windows88.csv"
if all((root/tag/"validation.csv").exists() for tag in tags):
    frames=[]
    for tag in tags:
        folder=root/tag
        v=pd.read_csv(folder/"validation.csv")
        p=pd.read_csv(folder/"pressure.csv")
        assert v.window.tolist()==p.window.tolist()==list(range(88))
        v["p_ic"]=p.p_ic
        v["case"]=tag
        frames.append(v)
    pd.concat(frames).to_csv(source,index=False)
df=pd.read_csv(source)
fig,axes=plt.subplots(2,2,figsize=(13,7),sharex=True,sharey=True,layout="constrained")
results=[]
for i,tag in enumerate(tags):
    v=df[df.case==tag]
    assert v.window.tolist()==list(range(88))
    assert np.isfinite(v.iloc[1:].drop(columns="case").values).all()
    t=(1+v.window)*.4
    init,p,d=tag.split("_")
    ax=axes.flat[i%4]
    ax.plot(t,v.cl_end,label=init,lw=1.5,color=["#087869","#ce4e22","#384ab2","#ae4986"][i//4])
    ax.set_title((p+d).upper())
    ax.grid(alpha=.2)
    ax.set_xlim(12,35.2)
    tail=v.iloc[38:]
    a=tail.cl_end.to_numpy()
    z=a-a.mean()
    k=np.where((z[:-1]<0)&(z[1:]>=0))[0]
    crossings=.4*(k-z[k]/(z[k+1]-z[k]))
    row=tail[["pde","bc","uv_ic","p_ic","hidden","cl_jump"]].median().to_dict()
    row.update(case=tag,cl_std=a.std(),cycles=len(crossings)-1,
               St=1/np.diff(crossings).mean() if len(k)>=3 else np.nan)
    results.append(row)
axes[0,0].legend(ncol=2)
fig.supxlabel("t*")
fig.supylabel("Window-end lift coefficient")
fig.savefig(out/"lift88.png",dpi=155)
s=pd.DataFrame(results).set_index("case")
s.to_csv(out/"summary88.csv")
print(s.drop(columns=["bc","uv_ic"]).to_string(float_format=lambda x:f"{x:.3g}"))
