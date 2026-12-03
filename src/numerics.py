"""Separate FP32 iteration trajectories against a truncated FP64 SVD reference."""
import csv
import time

import numpy as np
import torch

from data import ROOT, dump
from experiment import setup
from polynomial import JORDAN, advance, compose
from training import C, probe_bank, ratio


@torch.no_grad()
def main():
    tic=time.perf_counter()
    records=[]
    for domain in C["domains"]:
        path=ROOT/"data/momenta"/f"{domain}-{C['test_seeds'][0]}-shadow.npz"
        with np.load(path) as samples:
            for name in sorted(samples.files):
                m=torch.from_numpy(samples[name].copy())
                u,s,vh=torch.linalg.svd(m.double(),full_matrices=False)
                keep=s>s[0]*1e-6
                u,vh=u[:,keep],vh[keep]
                eye=torch.eye(len(vh),dtype=torch.float64)
                v=probe_bank({name:m})[m.shape[1]]
                for family,seq,scale in [("Jordan",JORDAN*2,1.),("PE",compose(.001,10)[0],1.01)]:
                    tall=m.shape[0]>m.shape[1]
                    prev=m / (float(m.norm())*scale+1e-7)
                    for j,coeff in enumerate(seq,1):
                        ans=advance(prev.T if tall else prev,coeff)
                        x=ans.T if tall else ans
                        error=float((u.T@x.double()@vh.T-eye).norm())/len(vh)**.5
                        records.append(dict(domain=domain,sample=name,family=family,j=j,rank=len(vh),
                              rows=m.shape[0],cols=m.shape[1],anti_identity_nullity=min(m.shape)-len(vh),
                              polar_error=error,exact=float((x-prev).norm()/x.norm()),sketch=ratio(x,prev,v)))
                        prev=x
    with (ROOT/"results/singular_trajectories.csv").open("w",newline="",encoding="utf-8") as out:
        writer=csv.DictWriter(out,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    dump(ROOT/"logs/numerics.json",dict(wall_s=time.perf_counter()-tic,rows=len(records),samples=len(records)//20,
         dtype="FP32 iterates, FP64 reference, relative singular cutoff 1e-6"))


if __name__=="__main__":
    setup()
    main()
