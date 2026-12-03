"""Development-file-only calibration replication and a third, file-disjoint evaluation panel."""
import time

import numpy as np

import training
from data import Corpus, ROOT, dump, read, sha
from experiment import CFG, LOG, check_lock, now, record, setup, warmup
from results import first, interval, mean, table

C=training.C
SEEDS=(809,811,821)


def sampled_docs(lengths, seed):
    cdf=np.cumsum(np.maximum(lengths-C["context"],0))
    draws=np.random.default_rng(seed).integers(cdf[-1],size=(C["val_batches"],C["batch"]))
    return np.unique(np.searchsorted(cdf,draws,side="right"))


class FreshCorpus(Corpus):
    def __init__(self,domain,split):
        super().__init__(domain,split)
        self.is_test=split=="test"
        if self.is_test:
            self.lengths=self.lengths.copy()
            first_docs=sampled_docs(self.lengths,23023)
            self.lengths[first_docs]=0
            next_docs=sampled_docs(self.lengths,35137)
            self.lengths[next_docs]=0
            self.eligible_files=int(sum(self.lengths>C["context"]))
            self.panel_docs=sampled_docs(self.lengths,47119)
            assert set(self.panel_docs).isdisjoint(set(first_docs)|set(next_docs))

    def batches(self,seed,count,batch,length):
        return super().batches(47119 if self.is_test else seed,count,batch,length)


class DevelopmentFiles(Corpus):
    def __init__(self,domain,split):
        super().__init__(domain,"dev")


def main():
    original=check_lock()
    registration=CFG/"devfiles_registration.json"
    script_hash=sha((ROOT/"src/devfiles.py").read_bytes())
    if not registration.exists():
        assert not list((LOG/"devfiles").glob("*.json"))
        dump(registration,dict(registered_utc=now(),sha256=script_hash,seeds=SEEDS,panel_seed=47119,
             arms=["adaptive","cubic5"],lr_grid=C["matrix_lr"],pilot_source="Only files assigned to the dev partition, for all gradient updates in both calibration runs.",
             rule="Repeat the original quantile, guards, fixed-five calibration, 2-LR selection and primary flags unchanged. Freeze the numeric threshold and LRs before accessing a new evaluation panel. Exclude all files touched by either earlier evaluation panel. Reuse the originally frozen per-domain target and Cubic-5 reference."))
    else:
        assert read(registration)["sha256"]==script_hash
    root=LOG/"devfiles"
    store=CFG/"devfiles_frozen.json"
    if not store.is_file():
        warmup("devfiles")
        training.Corpus=DevelopmentFiles
        pilots=[record(root/f"cal-{d}.json",domain=d,seed=59,arm="fixed5",lr=C["pilot_lr"],steps=16,
                      split="dev",capture="calibrate") for d in C["domains"]]
        start=time.perf_counter()
        scores=[v["sketch"] for p in pilots for v in p["shadow"] if v["sketch"] is not None]
        tau=min(.55,float(np.quantile(scores,.4)))
        cost=sum(p["wall_s"] for p in pilots)+(time.perf_counter()-start)
        training.Corpus=Corpus
        tuned={}; tune_s={}
        for d in C["domains"]:
            tuned[d]={}; tune_s[d]={}
            for a in ("adaptive","cubic5"):
                trials=[record(root/f"dev-{d}-{a}-{lr}.json",domain=d,seed=71,arm=a,lr=lr,steps=16,
                            split="dev",threshold=tau) for lr in C["matrix_lr"]]
                tuned[d][a]=min(trials,key=lambda r:(r["rows"][-1]["eval_nll"],r["lr"]))["lr"]
                tune_s[d][a]=sum(r["wall_s"] for r in trials)
        dump(store,dict(frozen_utc=now(),threshold=tau,calibration_s=cost,tuned=tuned,tune_s=tune_s,
                        scores=len(scores),registration_sha256=sha(registration.read_bytes())))
    lock=read(store)
    training.Corpus=FreshCorpus
    measured=[]; stats=[]
    for i,seed in enumerate(SEEDS):
        for k,d in enumerate(C["domains"][::1 if i%2==0 else -1]):
            for a in ("adaptive","cubic5")[::1 if (i+k)%2==0 else -1]:
                r=record(root/f"test-{d}-{seed}-{a}.json",domain=d,seed=seed,arm=a,lr=lock["tuned"][d][a],
                         steps=32,split="test",threshold=lock["threshold"])
                hit=first(r,original["target_nll"][d])
                if hit:
                    cold=hit["elapsed_s"]+lock["tune_s"][d][a]+(lock["calibration_s"] if a=="adaptive" else 0)
                else: cold=None
                measured.append(dict(domain=d,seed=seed,arm=a,nll=r["rows"][-1]["eval_nll"],warm_s=hit.get("elapsed_s"),
                    cold_s=cold,peak=max(s["peak"] for s in r["rows"]),val_sha=r["val_sha256"],omitted=sum(r["omitted"].values())))
    table("devfiles_runs",measured)
    by={(v["domain"],v["seed"],v["arm"]):v for v in measured}
    for d in C["domains"]:
        pairs=[(by[d,s,"adaptive"],by[d,s,"cubic5"]) for s in SEEDS]
        reached=[(a,b) for a,b in pairs if a["warm_s"] is not None and b["warm_s"] is not None]
        delta=interval([a["nll"]-b["nll"] for a,b in pairs])
        warm=interval([100*(a["warm_s"]/b["warm_s"]-1) for a,b in reached])
        cold=interval([a["cold_s"]-b["cold_s"] for a,b in reached])
        panel=FreshCorpus(d,"test")
        docs=read(ROOT/"data/manifest.json")["splits"][d+"-test"]["files"]
        stats.append(dict(domain=d,threshold=lock["threshold"],calibration_s=lock["calibration_s"],
            claims_nll=bool(delta[2]<=.03),nll_delta=delta,hit_pairs=len(reached),warm_pct=warm,cold_delta_s=cold,
            available_files=panel.eligible_files,panel_files=[docs[i]["path"] for i in panel.panel_docs]))
    dump(ROOT/"results/devfiles_summary.json",dict(frozen=lock,stats=stats))


if __name__=="__main__":
    setup()
    main()
