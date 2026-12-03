"""Regenerate tidy measurements and all interval estimates from per-step logs."""
import csv
import math
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr, t

from data import ROOT, dump, read

OUT = ROOT/"results"
LOG = ROOT/"logs"
CFG = ROOT/"configs"
C = read(CFG/"design.json")
LABELS = {"adam":"AdamW","fixed5":"Muon-5","fixed4":"Muon-4","clip5":"Clip-5","adaptive":"Probe",
          "adaptiveclip":"Probe+Clip","static":"Static","pe5":"PE-5","cubic5":"Cubic-5","a1":"AMO-A1","amo":"AMO-small"}
ROLES = ("q","k","v","o","up","down")


def table(name, rows):
    rows=list(rows)
    with (OUT/(name+".csv")).open("w", encoding="utf-8", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    return float(np.mean(list(values)))


def interval(values, probability=.975):
    a=np.array(values, dtype=float)
    if len(a)<2:
        return [None,None,None]
    center=float(a.mean())
    half=float(t.ppf(probability,len(a)-1)*a.std(ddof=1)/math.sqrt(len(a)))
    return [center,center-half,center+half]


def first(r,target):
    return next((row for row in r["rows"] if row["eval_nll"] is not None and row["eval_nll"]<=target),{})


def metrics(r,lock):
    rows=r["rows"]
    d,arm=r["domain"],r["arm"]
    hit=first(r,lock["target_nll"][d])
    tuning=lock["tune_s"][d][arm]
    calibration=lock["calibration_s"] if arm in ("adaptive","adaptiveclip","static") else 0.
    return dict(domain=d,seed=r["seed"],arm=arm,lr=r["lr"],final_nll=rows[-1]["eval_nll"],
           nll_target=lock["target_nll"][d],hit_step=hit.get("step"),warm_s=hit.get("elapsed_s"),
           cold_s=hit["elapsed_s"]+tuning+calibration if hit else None,setup_s=r["init_s"],
           full_wall_s=r["wall_s"],tuning_s=tuning,calibration_s=calibration,
           step_ms=1000*mean(a["step_s"] for a in rows),opt_ms=1000*mean(a["optimizer_s"] for a in rows),
           probe_ms=1000*mean(a["probe_s"] for a in rows),guard_ms=1000*mean(a["guard_s"] for a in rows),
           eval_total_s=sum(a["eval_s"] for a in rows),ns_gemms=sum(a["ns_gemms"] for a in rows),
           gflop=sum(a["ns_flops"] for a in rows)/1e9,probe_gflop=sum(a["probe_flops"] for a in rows)/1e9,
           omitted=sum(r["omitted"].values()),peak=max(a["peak"] for a in rows),
           spikes=sum(a["peak"]>C["clip_tau"] for a in rows),clipped=sum(a["clipped"] for a in rows),
           norm_fallbacks=sum(len(a["guard"]) for a in rows),zero_updates=sum(len(a["zero"]) for a in rows))


def analyze():
    lock=read(CFG/"frozen.json")
    ds=C["domains"]; seeds=C["test_seeds"]
    runs={(d,s,a):read(LOG/"heldout"/f"{d}-{s}-{a}.json") for d in ds for s in seeds for a in C["arms"]}
    complete=[metrics(r,lock) for r in runs.values()]
    for m in complete:
        m["static_trace_acquisition_s"]=runs[m["domain"],m["seed"],"adaptive"]["wall_s"] if m["arm"]=="static" else 0.
    table("runs",complete)
    by={(m["domain"],m["seed"],m["arm"]):m for m in complete}
    arms=[]; pairs=[]; layers=[]; diagnostics=[]; stages=[]; ablations=[]; micro=[]
    for d in ds:
        for a in C["arms"]:
            group=[by[d,s,a] for s in seeds]
            sumrow=dict(domain=d,arm=a,hits=sum(m["hit_step"] is not None for m in group),n=len(group))
            for k in ("final_nll","full_wall_s","warm_s","cold_s","setup_s","step_ms","opt_ms","probe_ms","guard_ms",
                      "gflop","probe_gflop","ns_gemms","omitted","tuning_s","calibration_s","static_trace_acquisition_s"):
                vals=[m[k] for m in group if m[k] is not None]
                sumrow[k]=mean(vals) if vals else None
            sumrow["peak_max"]=max(m["peak"] for m in group)
            sumrow["spikes"]=sum(m["spikes"] for m in group)
            sumrow["clipped"]=sum(m["clipped"] for m in group)
            arms.append(sumrow)
            for ref in dict.fromkeys(["fixed5",lock["primary_reference"][d],"static","pe5"]):
                baselines=[by[d,s,ref] for s in seeds]
                for k in ("final_nll","warm_s","cold_s","full_wall_s","gflop","step_ms","opt_ms"):
                    paired=[(m[k],base[k]) for m,base in zip(group,baselines) if m[k] is not None and base[k] is not None]
                    vals=[x-y for x,y in paired]
                    pct=[100*(x/y-1) for x,y in paired if y]
                    point,lo,hi=interval(vals); p,pl,ph=interval(pct)
                    pairs.append(dict(domain=d,arm=a,reference=ref,metric=k,n=len(vals),delta=point,lo95=lo,hi95=hi,
                                      pct=p,pct_lo95=pl,pct_hi95=ph))
        for b in range(C["blocks"]):
            for role in ROLES:
                name=f"{b}.{role}"
                for start,end in [(1,16),(17,32),(1,32)]:
                    rows=[x for s in seeds for x in runs[d,s,"adaptive"]["rows"][start-1:end]]
                    scores=[x["scores"][name] for x in rows if name in x["scores"] and x["scores"][name] is not None]
                    nshort=sum(name in x["short"] for x in rows)
                    layers.append(dict(domain=d,block=b,role=role,start=start,end=end,updates=len(rows),
                         shortened=nshort,short_pct=100*nshort/len(rows),audits=len(scores),median_score=float(np.median(scores))))
        shadows=read(LOG/"shadow"/f"{d}-{seeds[0]}-shadow.json")["shadow"]
        audits=[r for r in shadows if (r["step"]-1)%C["window"]==0]
        accepted=[r for r in audits if r["sketch"] is not None and r["sketch"]<lock["threshold"]]
        cut=[r for r in shadows if r["shortened"]]
        diffs=[abs(r["exact"]-r["sketch"]) for r in shadows if r["sketch"] is not None]
        svd=[r for r in shadows if "rank" in r]
        diagnostics.append(dict(domain=d,seed=seeds[0],n=len(shadows),audit=len(audits),accepted=len(accepted),
               false_current=sum(r["exact"]>=lock["threshold"] for r in accepted),shortened=len(cut),
               false_next=sum(r["exact"]>=lock["threshold"] for r in cut),mae=mean(diffs),
               p95_abs=float(np.quantile(diffs,.95)),spearman=float(spearmanr([r["sketch"] for r in shadows],
               [r["exact"] for r in shadows]).statistic),svd_n=len(svd),rank_min=min(r["rank"] for r in svd),
               rank_max=max(r["rank"] for r in svd),median_polar4=float(np.median([r["polar4"] for r in svd])),
               median_polar5=float(np.median([r["polar5"] for r in svd]))))
        for step in range(C["eval_every"],C["steps"]+1,C["eval_every"]):
            for a in C["arms"]:
                rs=[runs[d,s,a]["rows"][step-1] for s in seeds]
                stages.append(dict(domain=d,arm=a,step=step,nll=mean(x["eval_nll"] for x in rs),
                                   elapsed_s=mean(x["elapsed_s"] for x in rs)))
        for group in read(CFG/"layer_interventions.json")["groups"]:
            diffs=[]; times=[]; peaks=[]
            for s in seeds:
                ref=read(LOG/"interventions"/f"{d}-{s}-reference.json")
                change=read(LOG/"interventions"/f"{d}-{s}-{group}.json")
                assert ref["rows"][-1]["eval_nll"]==runs[d,s,"fixed5"]["rows"][-1]["eval_nll"]
                assert ref["train_sha256"]==change["train_sha256"] and ref["val_sha256"]==change["val_sha256"]
                delta=change["rows"][-1]["eval_nll"]-ref["rows"][-1]["eval_nll"]
                diffs.append(delta); times.append(change["wall_s"]-ref["wall_s"])
                peaks.append(max(r["peak"] for r in change["rows"]))
            est,lo,hi=interval(diffs); u=interval(diffs,1-.05/20)[2]
            ablations.append(dict(domain=d,group=group,n=len(diffs),delta_nll=est,lo95=lo,hi95=hi,upper_fwer95=u,
                 pass_limit=u<=C["nll_noninferiority"] and max(peaks)<=C["clip_tau"],peak=max(peaks),
                 wall_delta_s=mean(times),per_seed=" ".join(f"{x:.10f}" for x in diffs)))
    rr=read(LOG/"replay.json")
    for w in (1,4):
        b={(r["block"],r["policy"]):r for r in rr["rows"] if r["interval"]==w}
        n=rr["n_matrices"]*rr["repeats_per_matrix"]
        for term,firstp,secondp in [("gross_saved","full","schedule"),("controller","live","schedule"),("net_saved","full","live")]:
            vals=[(b[i,firstp]["seconds"]-b[i,secondp]["seconds"])*1000/n for i in range(9)]
            value,lo,hi=interval(vals)
            micro.append(dict(interval=w,quantity=term,n_blocks=9,matrix_updates=n,omitted=b[0,"live"]["omissions"],
                 ms_per_matrix_update=value,lo95=lo,hi95=hi))
    for name,rows in [("arms",arms),("paired",pairs),("layers",layers),("diagnostics",diagnostics),("learning_curves",stages),
                      ("isolated_layers",ablations),("replay",micro)]:
        table(name, rows)
    trajectories=list(csv.DictReader((OUT/"singular_trajectories.csv").open(encoding="utf-8")))
    polar=[]
    for fam in ("Jordan","PE"):
        group=[r for r in trajectories if r["family"]==fam]
        for j in range(1,11):
            rows=[r for r in group if int(r["j"])==j]
            polar.append(dict(family=fam,j=j,n=len(rows),median_error=float(np.median([float(r["polar_error"]) for r in rows])),
                         median_change=float(np.median([float(r["exact"]) for r in rows]))))
    table("polar_summary",polar)
    resource={}
    for k in ("pilot","dev","heldout","shadow","interventions","joint","devfiles"):
        v=[read(p)["wall_s"] for p in (LOG/k).glob("*.json")]
        resource[k]={"runs":len(v),"wall_s":sum(v)}
    resource["replay_measured_conditions_s"]=sum(r["seconds"] for r in rr["rows"])
    resource["numerics_s"]=read(LOG/"numerics.json")["wall_s"]
    resource["cached_corpus_preparation_s"]=read(LOG/"shared_preparation.json")["seconds"]
    resource["shared_warmups_s"]=sum(read(p)["seconds"] for p in LOG.glob("warmup-*.json"))
    resource["failures_logged"]=len(list((LOG/"failures").glob("*.json")))
    dump(OUT/"resource_account.json",resource)
    winner=[g for g in read(CFG/"layer_interventions.json")["groups"] if all(a["pass_limit"] for a in ablations if a["group"]==g)]
    dump(OUT/"summary.json",dict(arms=arms,comparisons=[p for p in pairs if p["arm"]=="adaptive"],
          diagnostics=diagnostics,isolated=ablations,confirmed_both_domains=winner,replay=micro,polar=polar,resources=resource))
    return runs,arms,pairs,layers,diagnostics,ablations,micro,polar


if __name__=="__main__":
    analyze()
