"""Re-evaluate fixed validation points without training or editing original logs."""
import csv
import numpy as np
import torch
from delcey_windows import PINN, losses
from delcey_watch import tags, root, rows, STOP_FILE

if __name__ == "__main__":
    assert STOP_FILE.exists()
    net, prev = [PINN().cuda().requires_grad_(False) for _ in range(2)]
    for tag in tags:
        folder=root/tag
        vals=rows(folder/"validation.csv")
        history=rows(folder/"history.csv")
        assert len(vals)==len(history)==len(list(folder.glob("w*.pt"))),tag
        out=[]
        for i,row in enumerate(vals):
            assert int(row["window"])==int(history[i]["window"])==i
            net.load_state_dict(torch.load(folder/f"w{i:03}.pt",map_location="cuda",weights_only=True))
            torch.cuda.manual_seed(300000)
            a=losses(net,prev,torch.tensor(float(i==0),device="cuda"),False,False,4096,True).detach().cpu().numpy()
            assert np.isfinite(a).all()
            np.testing.assert_allclose(a[:4],[float(row[k]) for k in ("pde","bc","uv_ic","hidden")],rtol=1e-4,atol=1e-9,err_msg=f"{tag} {i}")
            out.append([i,float(a[4]) if i else ""])
            net,prev=prev,net
        tmp=folder/"pressure.tmp"
        with tmp.open("w",newline="") as f:
            csv.writer(f).writerows([["window","p_ic"],*out])
        tmp.replace(folder/"pressure.csv")
        print(tag,len(out),flush=True)
