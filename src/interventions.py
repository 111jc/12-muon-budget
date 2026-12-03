import random

from data import ROOT, dump, read, sha
from experiment import CFG, LOG, check_lock, now, record, setup, warmup
from polynomial import ROLES
from training import C


def plan(group):
    names = [(f"{b}.{r}", r in ROLES[:4] and "256x256" or ("1024x256" if r=="up" else "256x1024"),
              group==r or group==f"B{b}") for b in range(C["blocks"]) for r in ROLES]
    ranked, counts = {}, {}
    for shape in sorted({s for _,s,_ in names}):
        rows = sorted((not active, n) for n,s,active in names if s==shape)
        ranked[shape] = [n for _,n in rows]
        counts[shape] = sum(not off for off,_ in rows)*C["steps"]
    return ranked, counts


def register():
    paths = [CFG/"layer_interventions.json", ROOT/"src/interventions.py"]
    target = CFG/"layer_registration.json"
    hashes = {p.relative_to(ROOT).as_posix():sha(p.read_bytes()) for p in paths}
    if target.exists():
        assert read(target)["sha256"] == hashes
    else:
        if list((LOG/"heldout").glob("*.json")):
            raise ValueError("Initial registration must precede held-out inspection")
        dump(target, dict(utc=now(), sha256=hashes))


def interventions():
    register()
    lock=check_lock()
    groups=read(CFG/"layer_interventions.json")["groups"]
    warmup("interventions")
    for si,seed in enumerate(C["test_seeds"]):
        for di,d in enumerate(C["domains"][::1 if si%2==0 else -1]):
            order=groups+["reference"]
            random.Random(7601+seed+di).shuffle(order)
            for group in order:
                reference=group=="reference"
                p=LOG/"interventions"/f"{d}-{seed}-{group}.json"
                record(p, domain=d, seed=seed, arm="fixed5" if reference else "static",
                       lr=lock["dev_lr"][d]["fixed5"], steps=C["steps"], split="test",
                       static_args=None if reference else plan(group))


if __name__=="__main__":
    import sys
    if "--register" in sys.argv:
        register()
    else:
        setup()
        interventions()
