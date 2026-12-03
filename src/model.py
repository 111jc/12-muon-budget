import math

import torch
from torch import nn
from torch.nn import functional as F

from data import VOCAB
from polynomial import ROLES


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        w = c["width"]
        self.heads = c["heads"]
        self.ln1, self.ln2 = nn.LayerNorm(w), nn.LayerNorm(w)
        for role in ROLES[:4]:
            setattr(self, role, nn.Linear(w, w, bias=False))
        self.up = nn.Linear(w, c["ff"], bias=False)
        self.down = nn.Linear(c["ff"], w, bias=False)

    def forward(self, x, mask):
        b, t, w = x.shape
        v = self.ln1(x)
        q, k, value = (p(v).reshape(b, t, self.heads, w // self.heads).transpose(1, 2)
                       for p in (self.q, self.k, self.v))
        scores = ((q @ k.transpose(-1, -2)) / math.sqrt(w // self.heads)).masked_fill(mask[:t, :t], -torch.inf)
        self.peaks = scores.detach().amax(dim=(0, 2, 3))
        attn = (scores.softmax(-1) @ value).transpose(1, 2).reshape(b, t, w)
        x = x + self.o(attn)
        return x + self.down(F.gelu(self.up(self.ln2(x))))

    @torch.no_grad()
    def clip_heads(self, tau):
        triggered = self.peaks > tau
        count = int(triggered.sum())
        if count:
            factors = (tau / self.peaks.clamp_min(tau)).sqrt()[:, None, None]
            for p in (self.q, self.k):
                p.weight.view(self.heads, -1, p.in_features).mul_(factors)
        return count


class LM(nn.Module):
    def __init__(self, c):
        super().__init__()
        w = c["width"]
        self.embedding = nn.Embedding(VOCAB, w)
        self.position = nn.Parameter(torch.zeros(c["context"], w))
        self.blocks = nn.ModuleList([Block(c) for _ in range(c["blocks"])])
        self.norm = nn.LayerNorm(w)
        self.head = nn.Linear(w, VOCAB, bias=False)
        self.register_buffer("mask", torch.ones(c["context"], c["context"], dtype=torch.bool).triu(1))
        for m in self.modules():
            if isinstance(m, (nn.Embedding, nn.Linear)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, x):
        h = self.embedding(x) + self.position[:x.shape[1]]
        for layer in self.blocks:
            h = layer(h, self.mask)
        return self.head(self.norm(h))

    def matrices(self):
        return {f"{i}.{role}": getattr(layer, role).weight for i, layer in enumerate(self.blocks) for role in ROLES}
