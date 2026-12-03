"""Phase-separated runner. A hashed development lock is required for held-out evaluation."""
import argparse
import collections
import datetime
import json
import os
import platform
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from data import ROOT, dump, read, sha
from training import C, run

LOG = ROOT / "logs"
CFG = ROOT / "configs"


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def record(path, **kwargs):
    """Only complete runs can be reused. Retain dated failure records on exceptions."""
    if path.is_file():
        return read(path)
    t = time.perf_counter()
    try:
        print(path.name, flush=True)
        result, samples = run(**kwargs)
        result["completed_utc"] = now()
        if samples:
            folder = ROOT / "data/momenta"
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / (path.stem + ".npz"), **samples)
        dump(path, result)
        print(f"  {result['wall_s']:.2f}s, NLL {result['rows'][-1]['eval_nll']:.4f}", flush=True)
        return result
    except Exception as exc:
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        dump(LOG / "failures" / f"{path.stem}-{stamp}.json", dict(args=kwargs, utc=now(), elapsed_s=time.perf_counter()-t,
             error=repr(exc), traceback=traceback.format_exc()))
        raise


def warmup(phase):
    tic = time.perf_counter()
    run("docs", 13, "fixed5", C["pilot_lr"], 1, "dev")
    dump(LOG / f"warmup-{phase}.json", dict(seconds=time.perf_counter()-tic, utc=now(), phase=phase))


def setup():
    torch.set_num_threads(C["threads"])
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    (ROOT / "results").mkdir(exist_ok=True)


def calibration():
    existing = CFG / "calibration.json"
    if existing.exists():
        return read(existing)
    pilot = {}
    for d in C["domains"]:
        pilot[d] = record(LOG/"pilot"/f"{d}.json", domain=d, seed=C["pilot_seed"], arm="fixed5",
                          lr=C["pilot_lr"], steps=C["pilot_steps"], split="dev", capture="calibrate")
    tic = time.perf_counter()
    all_scores = [r["sketch"] for p in pilot.values() for r in p["shadow"] if r["sketch"] is not None]
    threshold = min(C["ceiling"], float(np.quantile(all_scores, C["calibration_quantile"])))
    ranks = {}
    for d,p in pilot.items():
        by_shape = collections.defaultdict(lambda: collections.defaultdict(list))
        for row in p["shadow"]:
            by_shape[row["shape"]][row["name"]].append(row["sketch"])
        ranks[d] = {k: sorted(v, key=lambda name: (np.median(v[name]), name)) for k,v in by_shape.items()}
    reduction = time.perf_counter()-tic
    result = dict(threshold=threshold, ranks=ranks, samples=len(all_scores), utc=now(), reduction_s=reduction,
                  calibration_s=sum(v["wall_s"] for v in pilot.values())+reduction)
    dump(existing, result)
    return result


def grid(arm):
    return C["adam_lr"] if arm=="adam" else C["matrix_lr"]


def devpath(d, arm, lr):
    return LOG/"dev"/f"{d}-{arm}-{lr}.json"


def crossing(result, target):
    return next((row for row in result["rows"] if row["eval_nll"] is not None and row["eval_nll"] <= target), None)


def end_nll(result):
    return result["rows"][-1]["eval_nll"]


def run_order(seed):
    order = list(C["arms"])
    random.Random(seed).shuffle(order)
    i, j = order.index("adaptive"), order.index("static")
    if j<i:
        order[i], order[j] = order[j], order[i]
    return order


def code_hashes():
    paths = [ROOT/"src"/name for name in ("training.py","model.py","polynomial.py","experiment.py","data.py")]
    paths += [CFG/"design.json", CFG/"calibration.json", ROOT/"data/manifest.json"]
    return {p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in paths}


def freeze():
    if (CFG/"frozen.json").exists():
        return check_lock()
    cal = calibration()
    chosen, charges, target, reference = {}, {}, {}, {}
    for di,d in enumerate(C["domains"]):
        for j in range(2):
            for arm in run_order(902+23*di+j):
                lr = grid(arm)[j]
                args = None
                if arm=="static":
                    buy = read(devpath(d,"adaptive",grid("adaptive")[j]))["omitted"]
                    args = cal["ranks"][d], buy
                record(devpath(d,arm,lr), domain=d, seed=C["dev_seed"], arm=arm, lr=lr, steps=C["dev_steps"],
                       split="dev", threshold=cal["threshold"], static_args=args)
        selected = {}
        charges[d] = {}
        for arm in C["arms"]:
            attempts = [read(devpath(d,arm,lr)) for lr in grid(arm)]
            selected[arm] = min(attempts, key=lambda r: (end_nll(r), r["lr"]))
            charges[d][arm] = sum(a["wall_s"] for a in attempts)
        chosen[d] = {arm: r["lr"] for arm,r in selected.items()}
        target[d] = selected["fixed5"]["rows"][C["target_dev_step"]-1]["eval_nll"]
        options = [arm for arm,r in selected.items() if arm not in ("adaptive","adaptiveclip","static")
                   and crossing(r,target[d]) and end_nll(r)<=end_nll(selected["fixed5"])+C["nll_noninferiority"]
                   and max(x["peak"] for x in r["rows"])<=C["clip_tau"]]
        reference[d] = min(options, key=lambda a:(crossing(selected[a],target[d])["elapsed_s"], a))
    lock = dict(frozen_utc=now(), file_sha256=code_hashes(), dev_lr=chosen, tune_s=charges,
                target_nll=target, primary_reference=reference, calibration_s=cal["calibration_s"],
                threshold=cal["threshold"], design=C)
    dump(CFG/"frozen.json", lock)
    (CFG/"frozen.sha256").write_text(sha((CFG/"frozen.json").read_bytes())+"\n", encoding="ascii")
    print("FROZEN", target, reference, "probe", cal["threshold"], flush=True)
    return lock


def check_lock():
    path = CFG/"frozen.json"
    lock = read(path)
    if sha(path.read_bytes()) != (CFG/"frozen.sha256").read_text().strip() or lock["file_sha256"] != code_hashes():
        raise ValueError("Frozen design, code, calibration or split manifest changed")
    return lock


def heldout():
    lock = check_lock()
    cal = read(CFG/"calibration.json")
    for si, seed in enumerate(C["test_seeds"]):
        for d in C["domains"][::1 if si%2==0 else -1]:
            for arm in run_order(seed*3+C["domains"].index(d)):
                path = LOG/"heldout"/f"{d}-{seed}-{arm}.json"
                args = None
                if arm=="static":
                    dynamic = read(LOG/"heldout"/f"{d}-{seed}-adaptive.json")
                    args = cal["ranks"][d], dynamic["omitted"]
                record(path, domain=d, seed=seed, arm=arm, lr=lock["dev_lr"][d][arm], steps=C["steps"],
                       split="test", threshold=lock["threshold"], static_args=args)


def shadow():
    lock = check_lock()
    for d in C["domains"]:
        seed = C["test_seeds"][0]
        path = LOG/"shadow"/f"{d}-{seed}-shadow.json"
        result = record(path, domain=d, seed=seed, arm="adaptive", lr=lock["dev_lr"][d]["adaptive"],
                        steps=C["steps"], split="test", threshold=lock["threshold"], capture="shadow")
        orig = read(LOG/"heldout"/f"{d}-{seed}-adaptive.json")
        assert result["omitted"] == orig["omitted"] and end_nll(result)==end_nll(orig)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("phase", choices=["pilot","dev","heldout","shadow","all"])
    phase = a.parse_args().phase
    setup()
    dump(LOG/"environment.json", dict(python=sys.version, platform=platform.platform(), numpy=np.__version__,
          torch=torch.__version__, config=torch.__config__.show(), cpu_isa=torch.backends.cpu.get_cpu_capability(),
          cuda=torch.cuda.is_available(), threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
          precision=torch.get_float32_matmul_precision(), env={k:os.environ.get(k) for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS")}))
    warmup(phase)
    if phase in ("pilot","all"):
        calibration()
    if phase in ("dev","all"):
        freeze()
    if phase in ("heldout","all"):
        heldout()
    if phase in ("shadow","all"):
        shadow()
