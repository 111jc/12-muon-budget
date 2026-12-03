"""Timed CPU training and opt-in shadow diagnostics. All returned times are seconds."""
import math
import time
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from data import Corpus, ROOT, read, sha
from model import LM
from polynomial import Amo, CUBIC, JORDAN, PE, ROLES, advance, iterate

C = read(ROOT / "configs/design.json")
clock = time.perf_counter


def shape_key(p):
    return "x".join(map(str, p.shape))


def probe_bank(matrices):
    banks = {}
    for _, cols in sorted({tuple(p.shape) for p in matrices.values()}):
        if cols not in banks:
            gen = torch.Generator().manual_seed(C["probe_seed"] + cols)
            banks[cols] = (2*torch.randint(2, (cols, C["probes"]), generator=gen)-1).float()
    return banks


def ratio(after, before, bank):
    y, z = after @ bank, before @ bank
    denom = float(torch.linalg.vector_norm(y))
    if not math.isfinite(denom) or denom <= C["zero_floor"]:
        return None
    rho = float(torch.linalg.vector_norm(y-z)) / denom
    return rho if math.isfinite(rho) else None


def permit(rho, last, threshold):
    return (rho is not None and math.isfinite(rho) and rho < threshold
            and (last is None or abs(rho-last) <= C["probe_jump_delta"]))


def norm_jump(norm, last):
    if not math.isfinite(norm) or norm <= C["zero_floor"]:
        return True
    return last is not None and (norm > last*C["norm_jump_factor"] or norm*C["norm_jump_factor"] < last)


def static_calendar(rankings, counts, steps):
    """Exact per-shape omissions; a partial row is spread over the fixed horizon."""
    allocation = {}
    for shape, names in rankings.items():
        remaining = counts.get(shape, 0)
        if not 0 <= remaining <= steps*len(names):
            raise ValueError("Infeasible static budget")
        for name in names:
            amount = min(steps, remaining)
            remaining -= amount
            allocation[name] = [s*amount//steps > (s-1)*amount//steps for s in range(1, steps+1)]
    return allocation


def active_errors(momentum, x4, x5):
    u, s, vh = torch.linalg.svd(momentum.double(), full_matrices=False)
    keep = s > s[0]*1e-6
    u, vh = u[:, keep], vh[keep]
    ref = u @ vh
    # Project both sides onto the effective singular subspaces.
    errors = [float(torch.linalg.norm(u.T @ (x.double()-ref) @ vh.T)) / math.sqrt(len(vh)) for x in (x4, x5)]
    return dict(rank=int(keep.sum()), sigma_max=float(s[0]), sigma_cut=float(s[0])*1e-6,
                polar4=errors[0], polar5=errors[1])


class Optim:
    def __init__(self, model, arm, lr, threshold, static, capture):
        self.model, self.arm, self.lr, self.threshold = model, arm, lr, threshold
        self.all_matrices = model.matrices()
        hidden_ids = {id(p) for p in self.all_matrices.values()}
        aux = [p for p in model.parameters() if id(p) not in hidden_ids]
        groups = [{"params": aux, "lr": C["aux_lr"]}]
        if arm == "adam":
            groups.append({"params": list(self.all_matrices.values()), "lr": lr})
        self.adam = torch.optim.AdamW(groups, betas=tuple(C["adam_betas"]), weight_decay=C["weight_decay"], foreach=False)
        self.matrices = {} if arm == "adam" else self.all_matrices
        self.buffers = {n:torch.zeros_like(p) for n, p in self.matrices.items()}
        self.dynamic = arm in ("adaptive", "adaptiveclip")
        self.banks = probe_bank(self.matrices) if self.dynamic or capture else {}
        self.static, self.capture = static, capture
        self.short, self.last_score, self.last_norm = {}, {}, {}
        self.amo = Amo() if arm == "amo" else None
        self.omissions = Counter()
        self.shadow, self.samples = [], {}

    @torch.no_grad()
    def step(self, step):
        audit = (step-1) % C["window"] == 0
        rec = dict(probe_s=0., guard_s=0., ns_flops=0, ns_gemms=0, probe_flops=0, short=[], scores={},
                   guard=[], zero=[], clipped=0)
        if self.amo:
            self.amo.prepare(step)
        for name, p in self.matrices.items():
            block, role = name.split(".")
            buf = self.buffers[name]
            buf.mul_(C["momentum"]).add_(p.grad)
            norm = float(torch.linalg.vector_norm(buf))
            if not math.isfinite(norm):
                self.short[name] = False
                raise FloatingPointError(f"Nonfinite momentum at step {step} matrix {name}")
            if norm <= C["zero_floor"]:
                self.short[name] = False
                self.last_score.pop(name, None)
                self.last_norm.pop(name, None)
                rec["zero"].append(name)
                p.mul_(1-self.lr*C["weight_decay"])
                continue
            coeff, scale = JORDAN, 1.
            if self.dynamic:
                t = clock()
                jump = norm_jump(norm, self.last_norm.get(name))
                self.last_norm[name] = norm
                if jump:
                    self.short[name] = False
                    rec["guard"].append(name)
                take_short = self.short.get(name, False) and not audit
                rec["guard_s"] += clock()-t
                if take_short:
                    coeff = JORDAN[:4]
            elif self.arm == "fixed4" or (self.arm == "static" and self.static[name][step-1]):
                coeff = JORDAN[:4]
            elif self.arm == "a1" and role in ("k", "up", "down"):
                coeff = JORDAN[:4]
            elif self.arm == "pe5":
                coeff, scale = PE, 1.01
            elif self.arm == "cubic5":
                coeff = CUBIC
            elif self.amo:
                self.amo.observe(step, int(block), role, buf, norm)
                coeff, scale = self.amo.schedules[role], 1.01
            rows, cols = p.shape
            r, c = sorted((rows, cols))
            k = len(coeff)
            rec["ns_gemms"] += k*(2 if self.arm == "cubic5" else 3)
            rec["ns_flops"] += k*(4*r*r*c + (0 if self.arm == "cubic5" else 2*r**3))
            need_pair = (audit and self.dynamic) or bool(self.capture)
            direction, prev = iterate(buf, norm, coeff, want_previous=need_pair and k==5, safe_scale=scale)
            if k == 4:
                self.omissions[shape_key(p)] += 1
                rec["short"].append(name)
            if self.dynamic and audit:
                t = clock()
                rho = ratio(direction, prev, self.banks[cols])
                self.short[name] = permit(rho, self.last_score.get(name), self.threshold) and not jump
                self.last_score[name] = rho
                rec["scores"][name] = rho
                rec["probe_flops"] += 4*rows*cols*C["probes"]
                rec["probe_s"] += clock()-t
            if self.capture:
                # Only separate diagnostic runs enter this branch; diagnostics never alter the update.
                if k == 4:
                    x4 = direction
                    x5 = advance(x4.T if rows > cols else x4, JORDAN[-1])
                    x5 = x5.T if rows > cols else x5
                else:
                    x4, x5 = prev, direction
                rho = ratio(x5, x4, self.banks[cols])
                exact = float(torch.linalg.norm(x5-x4) / torch.linalg.norm(x5))
                row = dict(name=name, step=step, shape=shape_key(p), exact=exact, sketch=rho, shortened=k==4)
                if self.capture == "shadow" and step in (1, 16, 32) and block == ("0" if step != 16 else "3"):
                    row.update(active_errors(buf, x4, x5))
                self.shadow.append(row)
                if step in (1, 8, 16) and block == "0" and role in ("q", "up", "down"):
                    self.samples[f"s{step}_{name}"] = buf.detach().numpy().copy()
            p.mul_(1-self.lr*C["weight_decay"]).add_(direction, alpha=-self.lr*0.2*math.sqrt(max(rows,cols)))
        self.adam.step()
        if self.arm in ("clip5", "adaptiveclip"):
            rec["clipped"] = sum(layer.clip_heads(C["clip_tau"]) for layer in self.model.blocks)
        return rec


def loss(model, batch):
    x, y = batch[:, :-1], batch[:, 1:]
    logits = model(x)
    return F.cross_entropy(logits.flatten(0,1), y.reshape(-1))


@torch.no_grad()
def evaluate(model, batches):
    return sum(float(loss(model, b)) for b in batches) / len(batches)


def run(domain, seed, arm, lr, steps, split, threshold=None, static_args=None, capture=None):
    start = clock()
    torch.manual_seed(seed)
    model = LM(C)
    train = torch.from_numpy(Corpus(domain, "train").batches(seed+13000, steps, C["batch"], C["context"]))
    val = torch.from_numpy(Corpus(domain, split).batches(19019 if split=="dev" else 23023,
                           C["val_batches"], C["batch"], C["context"]))
    static = static_calendar(*static_args, steps) if static_args else None
    opt = Optim(model, arm, lr, threshold, static, capture)
    init_s = clock()-start
    rows = []
    for step, b in enumerate(train, start=1):
        begin = clock()
        model.zero_grad(set_to_none=True)
        objective = loss(model, b)
        observed = float(objective.detach())
        if not math.isfinite(observed):
            raise FloatingPointError(f"Nonfinite train loss at step {step}")
        objective.backward()
        peak = max(float(l.peaks.max()) for l in model.blocks)
        t = clock()
        details = opt.step(step)
        opt_s = clock()-t
        step_s = clock()-begin
        t = clock()
        nll = evaluate(model, val) if step % C["eval_every"] == 0 or step == steps else None
        if nll is not None and not math.isfinite(nll):
            raise FloatingPointError(f"Nonfinite evaluation loss at step {step}")
        eval_s = clock()-t
        rows.append(dict(step=step, train_nll=observed, eval_nll=nll, peak=peak, optimizer_s=opt_s,
                         step_s=step_s, eval_s=eval_s, elapsed_s=clock()-start, **details))
    wall = clock()-start
    out = dict(domain=domain, seed=seed, arm=arm, lr=lr, split=split, steps=steps, init_s=init_s, wall_s=wall,
               nparams=sum(p.numel() for p in model.parameters()), matrix_params=sum(p.numel() for p in model.matrices().values()),
               train_sha256=sha(train.numpy().tobytes()), val_sha256=sha(val.numpy().tobytes()),
               omitted=dict(opt.omissions), rows=rows, shadow=opt.shadow)
    if opt.amo:
        out["amo_counts"] = opt.amo.counts
        out["amo_lower"] = opt.amo.targets
    return out, opt.samples
