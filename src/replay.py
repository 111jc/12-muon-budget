"""Interleaved hardware microbenchmark of charged decision cost on real momentum samples."""
import random
import time

import numpy as np
import torch

from data import ROOT, dump, sha
from experiment import check_lock, setup
from polynomial import JORDAN, iterate
from training import C, norm_jump, permit, probe_bank, ratio


@torch.no_grad()
def timed(mats, banks, interval, policy, permitted, threshold):
    tic = time.perf_counter()
    skipped = 0
    result = []
    for key, m in mats.items():
        previous_norm, previous_ratio, short = None, None, False
        for s in range(4):
            n = float(m.norm())
            audit = s % interval == 0
            if policy == "live":
                jump = norm_jump(n,previous_norm)
                previous_norm = n
                if jump:
                    short = False
                cut = not audit and short
            elif policy == "schedule":
                cut = not audit and permitted[key]
            else:
                cut = False
            x, prev = iterate(m,n,JORDAN[:4] if cut else JORDAN,
                              want_previous=policy=="live" and audit)
            if policy=="live" and audit:
                score=ratio(x,prev,banks[m.shape[1]])
                short=permit(score,previous_ratio,threshold) and not jump
                previous_ratio=score
            skipped += int(cut)
        result.append(x[0,0])
    checksum = float(torch.stack(result).sum())
    return dict(seconds=time.perf_counter()-tic, omissions=skipped, checksum=checksum)


def replay():
    lock=check_lock()
    src, mats = {}, {}
    for domain in C["domains"]:
        path=ROOT/"data/momenta"/f"{domain}-{C['test_seeds'][0]}-shadow.npz"
        src[domain]=sha(path.read_bytes())
        with np.load(path) as z:
            for name in sorted(z.files):
                mats[domain+"_"+name]=torch.from_numpy(z[name].copy())
    banks = probe_bank(mats)
    permitted={}
    for key,m in mats.items():
        after,before=iterate(m,float(m.norm()),JORDAN,True)
        permitted[key]=permit(ratio(after,before,banks[m.shape[1]]),None,lock["threshold"])
    rows=[]
    for interval in (1,4):
        timed(mats,banks,interval,"live",permitted,lock["threshold"])
    for block in range(9):
        conditions=[(w,p) for w in (1,4) for p in ("full","schedule","live")]
        random.Random(8500+block).shuffle(conditions)
        for w,p in conditions:
            r=timed(mats,banks,w,p,permitted,lock["threshold"])
            rows.append(dict(block=block,interval=w,policy=p,**r))
    for w in (1,4):
        oracle,live=([r for r in rows if r["interval"]==w and r["policy"]==p] for p in ("schedule","live"))
        assert [(r["omissions"],r["checksum"]) for r in oracle] == [(r["omissions"],r["checksum"]) for r in live]
    dump(ROOT/"logs/replay.json",dict(samples=src,n_matrices=len(mats),repeats_per_matrix=4,
         threshold=lock["threshold"],eligible=permitted,rows=rows))


if __name__=="__main__":
    setup()
    replay()
