"""Odd polynomial routines and a six-operator small-model AMO implementation."""
import math
from collections import defaultdict
from functools import lru_cache

import numpy as np
import torch

ROLES = ("q", "k", "v", "o", "up", "down")
JORDAN = ((3.4445, -4.7750, 2.0315),) * 5
CUBIC = tuple((a, b, 0.0) for a, b in [
    (3.3656576, -3.3420992), (2.5744352, -1.4957376), (2.5368962, -1.4312570),
    (2.4418906, -1.2764040), (2.2230472, -0.9630650)])


def scalar(x, abc):
    a, b, c = abc
    return x * (a + x*x * (b + x*x*c))


def compose(lower, count):
    """Compose PE quintics by equioscillation (Amsel et al., author settings)."""
    upper, output = 1.0, []
    for j in range(count):
        left = max(lower, 0.02 * upper)
        if left / upper >= 1 - 5e-6:
            abc = np.array([15/8/upper, -10/8/upper**3, 3/8/upper**5])
        else:
            x = np.linspace(left, upper, 4)
            for _ in range(100):
                a, b, c, _ = np.linalg.solve(
                    np.column_stack((x, x**3, x**5, [1., -1., 1., -1.])), np.ones(4))
                roots = np.sqrt(np.sort(np.roots([5*c, 3*b, a]).real))
                change = np.max(np.abs(x[1:3] - roots))
                x[1:3] = roots
                if change < 1e-14:
                    break
            abc = np.array([a, b, c])
        if lower < left:
            abc *= 2 / (scalar(lower, abc) + scalar(upper, abc))
        if j + 1 < count:
            abc /= 1.01 ** np.array([1, 3, 5])
        output.append(tuple(float(v) for v in abc))
        lower = scalar(lower, abc)
        upper = 2 - lower
    return tuple(output), float(1 - lower)


PE = compose(0.001, 10)[0][:5]


def advance(x, coeff):
    a, b, c = coeff
    gram = x @ x.T
    if c:
        multiplier = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        return torch.addmm(x, multiplier, x, beta=a)
    return torch.addmm(x, gram, x, beta=a, alpha=b)


def iterate(g, norm, coeffs, want_previous=False, safe_scale=1.0):
    tall = g.shape[0] > g.shape[1]
    x = (g.T if tall else g) / (norm * safe_scale + 1e-7)
    previous = None
    for j, coeff in enumerate(coeffs):
        if want_previous and j == len(coeffs) - 1:
            previous = x.T if tall else x
        x = advance(x, coeff)
    return (x.T if tall else x), previous


class Amo:
    """Compressed observation horizon; six types; report as AMO-small, not a scale replication."""
    def __init__(self):
        self.records = defaultdict(list)
        self.targets = {}
        self.counts = {}
        self.schedules = {r: PE for r in ROLES}

    def observe(self, step, block, role, matrix, norm):
        if step in (2, 4) and block == (step // 2 - 1):
            s = torch.linalg.svdvals(matrix)
            self.records[role].append(max(float(s[-1]), 1e-6 * float(s[0])) / (norm * 1.01))

    def prepare(self, step):
        if step == 5:
            self.targets = {r: 0.7 * np.median(self.records[r]) + 0.3e-3 for r in ROLES}
            errors = {r: {k: compose(self.targets[r], k)[1] for k in range(3, 8)} for r in ROLES}
            # Transfer until no improving exchange remains at a fixed sum of 30.
            self.counts = dict.fromkeys(ROLES, 5)
            while True:
                choices = [(errors[i][a]-errors[i][a+1]+errors[j][b]-errors[j][b-1], i, j)
                           for i, a in self.counts.items() for j, b in self.counts.items()
                           if i != j and a < 7 and b > 3]
                gain, receiver, donor = max(choices)
                if gain <= 1e-12:
                    break
                self.counts[receiver] += 1
                self.counts[donor] -= 1
        if step in (5, 6):
            fraction = (step - 4) / 2
            sizes = {r: 5 + fraction * (self.counts[r]-5) for r in ROLES}
            rounded = {r: math.floor(k) for r, k in sizes.items()}
            order = sorted(ROLES, key=lambda r: (rounded[r]-sizes[r], r))
            for r in order[:30-sum(rounded.values())]:
                rounded[r] += 1
            self.schedules = {r: compose(0.001 + fraction*(self.targets[r]-0.001), rounded[r])[0] for r in ROLES}
