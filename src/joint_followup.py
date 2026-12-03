"""Exploratory joint-Q/K confirmation on fresh seeds and file-disjoint evaluation panels."""
import math
import random
import time

import numpy as np

import training
from data import Corpus, ROOT, dump, read, sha
from experiment import CFG, LOG, check_lock, now, record, setup, warmup
from polynomial import ROLES
from results import interval, mean, table

C=training.C
SEEDS=(503,601,701)
NEW_PANEL=35137


class FollowupCorpus(Corpus):
    def __init__(self, domain, split):
        super().__init__(domain,split)
        self.held=split=="test"
        if self.held:
            valid=np.maximum(self.lengths-C["context"],0)
            cdf=np.cumsum(valid)
            draws=np.random.default_rng(23023).integers(cdf[-1],size=(C["val_batches"],C["batch"]))
            self.original_documents=np.unique(np.searchsorted(cdf,draws,side="right"))
            self.lengths=self.lengths.copy()
            self.lengths[self.original_documents]=0

    def batches(self,seed,count,batch,length):
        return super().batches(NEW_PANEL if self.held else seed,count,batch,length)


def allocation():
    ranked={"256x256":[], "1024x256":[], "256x1024":[]}
    for role in ROLES:
        for b in range(C["blocks"]):
            shape="256x256" if role in ROLES[:4] else ("1024x256" if role=="up" else "256x1024")
            ranked[shape].append(f"{b}.{role}")
    return ranked, {"256x256":8*C["steps"]}


def register():
    target=CFG/"joint_followup.json"
    source=sha((ROOT/"src/joint_followup.py").read_bytes())
    if target.exists():
        assert read(target)["script_sha256"]==source
        return
    assert not list((LOG/"joint").glob("*.json"))
    dump(target,dict(registered_utc=now(),script_sha256=source,motivation="Both separate Q and K interventions met the two-domain endpoint criterion. Test the combination on new observations.",
         seeds=SEEDS, eval_seed=NEW_PANEL, exclude="Every source document touched by the original held-out evaluation panel, per domain.",
         candidates=["fixed5","joint Q+K four rounds","cubic5"],lr="Frozen fixed-five and Cubic-5 development LRs; joint inherits fixed-five LR.",
         primary="Joint minus fixed-five: endpoint NLL margin +0.03 and peak <=100 in both domains; one-sided t upper limits with Bonferroni across two domains. Timing requires all crossings and paired relative upper 95% limit <= -5%.",
         comparator="Cubic-5 as descriptive cost/quality comparator.",target="Unchanged original domain-specific development targets; 32 updates; evaluate every 4.",
         cost="Report reusable fixed rule; no online sketches. If one new job had to discover these two projections by repeating the complete isolated screen, add all 66 screen runs and the local two-LR fixed5 tune. This is a fully charged scenario, not a marginal cost for users of the released rule."))


def main():
    register()
    lock=check_lock()
    training.Corpus=FollowupCorpus
    warmup("joint")
    collected=[]; summaries=[]
    panel={}
    for s in SEEDS:
        for d in C["domains"]:
            order=["joint","fixed5","cubic5"]
            random.Random(s+len(d)).shuffle(order)
            for a in order:
                joint=a=="joint"
                r=record(LOG/"joint"/f"{d}-{s}-{a}.json",domain=d,seed=s,arm="static" if joint else a,
                      lr=lock["dev_lr"][d]["fixed5" if joint else a],steps=C["steps"],split="test",
                      static_args=allocation() if joint else None)
                hit=next((x for x in r["rows"] if x["eval_nll"] is not None and x["eval_nll"]<=lock["target_nll"][d]),{})
                collected.append(dict(domain=d,seed=s,arm=a,nll=r["rows"][-1]["eval_nll"],warm_s=hit.get("elapsed_s"),
                     hit_step=hit.get("step"),elapsed_s=r["wall_s"],peak=max(x["peak"] for x in r["rows"]),
                     train_hash=r["train_sha256"],eval_hash=r["val_sha256"],ns_flops=sum(x["ns_flops"] for x in r["rows"])))
    table("joint_runs",collected)
    discovery=sum(read(p)["wall_s"] for p in (LOG/"interventions").glob("*.json"))
    for d in C["domains"]:
        paneldata=FollowupCorpus(d,"test")
        docs=read(ROOT/"data/manifest.json")["splits"][d+"-test"]["files"]
        panel[d]=dict(excluded=[docs[i]["path"] for i in paneldata.original_documents],remaining=int(sum(paneldata.lengths>0)))
        held=read(LOG/"heldout"/f"{d}-211-fixed5.json")
        group={(r["seed"],r["arm"]):r for r in collected if r["domain"]==d}
        assert group[SEEDS[0],"joint"]["eval_hash"]!=held["val_sha256"]
        for ref in ("fixed5","cubic5"):
            pairs=[(group[s,"joint"],group[s,ref]) for s in SEEDS]
            assert all(k["train_hash"]==b["train_hash"] and k["eval_hash"]==b["eval_hash"] for k,b in pairs)
            nd=[k["nll"]-b["nll"] for k,b in pairs]
            reached=[(k,b) for k,b in pairs if k["warm_s"] is not None and b["warm_s"] is not None]
            nt=interval(nd)
            td=interval([k["warm_s"]-b["warm_s"] for k,b in reached])
            rel=interval([100*(k["warm_s"]/b["warm_s"]-1) for k,b in reached])
            hit=[k["warm_s"] for k,_ in reached]
            summaries.append(dict(domain=d,ref=ref,joint_nll=mean(k["nll"] for k,_ in pairs),reference_nll=mean(b["nll"] for _,b in pairs),
                nll_delta=nt[0],nll_lo=nt[1],nll_hi=nt[2],nll_pass=nt[2]<=.03 and all(k["peak"]<=100 for k,_ in pairs),
                hits=len(reached),time_delta=td[0],time_lo=td[1],time_hi=td[2],pct=rel[0],pct_lo=rel[1],pct_hi=rel[2],
                joint_hit_s=mean(hit) if hit else None,reference_hit_s=mean(b["warm_s"] for _,b in reached) if hit else None,
                discovery_s=discovery,from_scratch_joint_s=mean(hit)+discovery+lock["tune_s"][d]["fixed5"] if hit else None))
    table("joint_followup",summaries)
    dump(ROOT/"results/joint_summary.json",dict(panel=panel,results=summaries,screen_s=discovery))


if __name__=="__main__":
    setup()
    main()
