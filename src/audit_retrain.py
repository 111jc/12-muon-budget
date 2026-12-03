"""Re-execute the decisive comparisons and one seed of every main baseline.

Run in a clean pinned environment. Every invocation starts new models. Archived
losses are read only after each new training run has finished.
"""
import argparse
import csv
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

import training
from data import Corpus, ROOT, dump, read
from experiment import check_lock, run_order, setup
from joint_followup import FollowupCorpus, allocation, SEEDS


def undertake(panel, domain, seed, arm, lr, threshold, calendar, out):
    training.Corpus = FollowupCorpus if panel == "joint" else Corpus
    optimizer = "static" if arm == "joint" else arm
    fresh, _ = training.run(domain, seed, optimizer, lr, training.C["steps"], "test",
                            threshold=threshold, static_args=calendar)
    expected = read(ROOT / "logs" / panel / f"{domain}-{seed}-{arm}.json")
    assert (fresh["train_sha256"], fresh["val_sha256"]) == (expected["train_sha256"], expected["val_sha256"])
    assert fresh["omitted"] == expected["omitted"]
    max_delta = 0.
    for a, b in zip(fresh["rows"], expected["rows"], strict=True):
        for k in ("step", "short", "scores", "guard", "zero", "clipped", "ns_gemms", "ns_flops", "probe_flops"):
            assert a[k] == b[k], (panel, domain, seed, arm, k, a["step"])
        for k in ("train_nll", "eval_nll", "peak"):
            if b[k] is not None:
                max_delta = max(max_delta, abs(a[k]-b[k]))
                assert a[k] == b[k], (panel, domain, seed, arm, k, a["step"], a[k], b[k])
    dump(out / "raw" / f"{panel}-{domain}-{seed}-{arm}.json", fresh)
    print(f"{panel} {domain} {seed} {arm} {fresh['wall_s']:.3f}s", flush=True)
    return dict(panel=panel, domain=domain, seed=seed, arm=arm, endpoint=fresh["rows"][-1]["eval_nll"],
                max_abs_reproduction_error=max_delta, wall_s=fresh["wall_s"], steps=len(fresh["rows"])), fresh["omitted"]


def main(out):
    if (out/"raw").exists():
        raise SystemExit("Choose an unused output directory for the new run")
    out.mkdir(parents=True, exist_ok=True)
    setup()
    lock = check_lock()
    c = training.C
    versions = {line.split("==")[0]:importlib.metadata.version(line.split("==")[0]) for line in
                (ROOT/"requirements-win-py313.lock").read_text().splitlines() if "==" in line}
    for key,version in versions.items():
        assert f"{key}=={version}" in (ROOT/"requirements-win-py313.lock").read_text().splitlines()
    dump(out/"environment.json",dict(python=platform.python_version(), isolated=sys.prefix!=sys.base_prefix,
         runtime_isa=torch.backends.cpu.get_cpu_capability(), torch_threads=torch.get_num_threads(),
         deterministic=torch.are_deterministic_algorithms_enabled(), CUDA=torch.cuda.is_available(),
         utc=datetime.now(timezone.utc).isoformat(), packages=versions))
    training.run("docs",13,"fixed5",c["pilot_lr"],1,"dev")
    rows=[]
    rankings=read(ROOT/"configs/calibration.json")["ranks"]
    for seed in c["test_seeds"]:
        for d in c["domains"]:
            quota=None
            for arm in run_order(seed*3+c["domains"].index(d)):
                if seed!=c["test_seeds"][0] and arm not in ("adaptive","cubic5"):
                    continue
                cal=(rankings[d],quota) if arm=="static" else None
                row,counts=undertake("heldout",d,seed,arm,lock["dev_lr"][d][arm],lock["threshold"],cal,out)
                if arm=="adaptive": quota=counts
                rows.append(row)
    for seed in SEEDS:
        for d in c["domains"]:
            for arm in ("joint","fixed5","cubic5"):
                lr=lock["dev_lr"][d]["fixed5" if arm=="joint" else arm]
                row,_=undertake("joint",d,seed,arm,lr,None,allocation() if arm=="joint" else None,out)
                rows.append(row)
    with (out/"runs.csv").open("w",encoding="utf-8",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    dump(out/"summary.json",dict(runs=len(rows),updates=sum(r["steps"] for r in rows),
         maximum_abs_error=max(r["max_abs_reproduction_error"] for r in rows),
         run_wall_s=sum(r["wall_s"] for r in rows),complete_utc=datetime.now(timezone.utc).isoformat()))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args().out.resolve())
