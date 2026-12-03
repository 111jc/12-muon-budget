"""Independent accounting, leakage checks and paired inference from archived observations."""
import csv
import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
L=ROOT/"logs"
D=ROOT/"data"
def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def mean(items):
    return statistics.mean(list(items))

def paired(values, p=.975):
    """The t quantile for df=2 is evaluated without the report's SciPy routine."""
    if len(values)!=3: raise ValueError("This release pairs three independent seeds")
    z=2*p-1
    radius=math.sqrt(2)*z/math.sqrt(1-z*z)*statistics.stdev(values)/math.sqrt(3)
    center=mean(values)
    return [center,center-radius,center+radius]

def sample_windows(files, seed, count, excluded=()):
    available=np.array([max(0,f["tokens"]-64) if i not in excluded else 0 for i,f in enumerate(files)])
    cdf=available.cumsum()
    draws=np.random.default_rng(seed).integers(cdf[-1],size=(count,4))
    ix=np.searchsorted(cdf,draws,side="right")
    positions=np.array([f["start"] for f in files])[ix]+draws-(cdf-available)[ix]
    return positions,set(ix.ravel().tolist())

def checksum_batches(stream, positions):
    windows=stream[positions[:,:,None]+np.arange(65)].astype(np.int64)
    return hashlib.sha256(windows.tobytes()).hexdigest()

def hit(r, target):
    return next((s["elapsed_s"] for s in r["rows"] if s["eval_nll"] is not None and s["eval_nll"]<=target),None)

def main():
    conf=read(ROOT/"configs/frozen.json")
    design=conf["design"]
    manifest=read(D/"manifest.json")["splits"]
    records=read(ROOT/"results/summary.json")
    filehashes=[f["sha256"] for v in manifest.values() for f in v["files"]]
    assert len(filehashes)==len(set(filehashes))
    outcome={"distinct_document_hashes":len(filehashes),"domains":{}}
    with (ROOT/"results/isolated_layers.csv").open(encoding="utf-8") as f:
        isolated={(x["domain"],x["group"]):x for x in csv.DictReader(f)}
    for d in design["domains"]:
        files=manifest[d+"-test"]["files"]
        stream=np.fromfile(D/(d+"-test.bin"),dtype="<u2")
        excluded=set()
        panels=[]
        for panel_seed in (23023,35137,47119):
            positions,ids=sample_windows(files,panel_seed,4,excluded)
            assert ids.isdisjoint(excluded)
            excluded |= ids
            panels.append({"files":sorted(files[i]["path"] for i in ids),"batch_digest":checksum_batches(stream,positions)})
        archives={}
        for name,folder,prefix in [("main","heldout",""),("QK","joint",""),("strict","devfiles","test-")]:
            group=[read(p) for p in (L/folder).glob(f"{prefix}{d}-*.json")]
            assert group
            panel_hash=panels[("main","QK","strict").index(name)]["batch_digest"]
            for run in group:
                assert run["val_sha256"]==panel_hash
                pos,_=sample_windows(manifest[d+"-train"]["files"],run["seed"]+13000,32)
                assert checksum_batches(np.memmap(D/(d+"-train.bin"),mode="r",dtype="<u2"),pos)==run["train_sha256"]
            archives[name]=len(group)
        scored={}
        for a in design["arms"]:
            trials=[read(p) for p in (L/"dev").glob(f"{d}-{a}-*.json")]
            assert len(trials)==2
            best=min(trials,key=lambda r:(r["rows"][-1]["eval_nll"],r["lr"]))
            assert best["lr"]==conf["dev_lr"][d][a]
            assert abs(sum(r["wall_s"] for r in trials)-conf["tune_s"][d][a])<1e-8
            scored[a]=best
        target=scored["fixed5"]["rows"][11]["eval_nll"]
        assert target==conf["target_nll"][d]
        eligible=[a for a,r in scored.items() if a not in ("adaptive","adaptiveclip","static") and hit(r,target) is not None and
                  r["rows"][-1]["eval_nll"]<=scored["fixed5"]["rows"][-1]["eval_nll"]+.03 and max(x["peak"] for x in r["rows"])<=100]
        selected=min(eligible,key=lambda a:(hit(scored[a],target),a))
        assert selected==conf["primary_reference"][d]=="cubic5"
        pairs=[(read(L/"heldout"/f"{d}-{s}-adaptive.json"),read(L/"heldout"/f"{d}-{s}-cubic5.json")) for s in design["test_seeds"]]
        warm=paired([100*(hit(a,target)/hit(b,target)-1) for a,b in pairs])
        delta_nll=paired([a["rows"][-1]["eval_nll"]-b["rows"][-1]["eval_nll"] for a,b in pairs])
        cold=paired([hit(a,target)-hit(b,target)+conf["calibration_s"]+conf["tune_s"][d]["adaptive"]-conf["tune_s"][d]["cubic5"] for a,b in pairs])
        archived={x["metric"]:x for x in records["comparisons"] if x["domain"]==d and x["reference"]=="cubic5"}
        assert np.allclose(warm,[archived["warm_s"][k] for k in ("pct","pct_lo95","pct_hi95")])
        assert np.allclose(cold,[archived["cold_s"][k] for k in ("delta","lo95","hi95")])
        assert np.allclose(delta_nll,[archived["final_nll"][k] for k in ("delta","lo95","hi95")])
        groups=[]
        for (dom,g),row in isolated.items():
            if dom!=d: continue
            diffs=[read(L/"interventions"/f"{d}-{s}-{g}.json")["rows"][-1]["eval_nll"]-
                   read(L/"interventions"/f"{d}-{s}-reference.json")["rows"][-1]["eval_nll"] for s in design["test_seeds"]]
            bound=paired(diffs,1-.05/20)[2]
            assert np.isclose(bound,float(row["upper_fwer95"]),atol=1e-10)
            if bound<=.03 and float(row["peak"])<=100: groups.append(g)
        joint=[(read(L/"joint"/f"{d}-{s}-joint.json"),read(L/"joint"/f"{d}-{s}-fixed5.json")) for s in (503,601,701)]
        joint_diff=[a["rows"][-1]["eval_nll"]-b["rows"][-1]["eval_nll"] for a,b in joint]
        joint_nll=paired(joint_diff,1-.05/2)
        # Descriptive signed-rank-free robustness check: exact sign test at the margin.
        wins=sum(v<.03 for v in joint_diff)
        sign_p=sum(math.comb(3,k) for k in range(wins,4))/8
        reported=next(v for v in read(ROOT/"results/joint_summary.json")["results"] if v["domain"]==d and v["ref"]=="fixed5")
        assert np.isclose(joint_nll[2],reported["nll_hi"])
        outcome["domains"][d]=dict(eval_panels=panels,checked_runs=archives,qualified_development_arms=eligible,
            reference=selected,adaptive_endpoint=delta_nll,adaptive_warm_pct=warm,adaptive_cold_seconds=cold,
            isolated_pass=groups,joint_NLL_differences=joint_diff,joint_NLL_interval=joint_nll,one_sided_sign_p=sign_p)
    location=ROOT/"audit/independent.json"
    location.parent.mkdir(exist_ok=True)
    location.write_text(json.dumps(outcome,indent=2)+"\n",encoding="utf-8")
    print("Verified distinct raw documents, exact window hashes, tuning, crossing and paired bounds.")

if __name__=="__main__":
    main()
