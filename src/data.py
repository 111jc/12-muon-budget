"""Build deterministic, file-disjoint language domains from a pinned CPython release."""
import collections
import hashlib
import json
import re
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARCHIVE = "Python-3.13.2.tgz"
URL = "https://www.python.org/ftp/python/3.13.2/" + ARCHIVE
ARCHIVE_SHA = "b8d79530e3b7c96a5cb2d40d431ddb512af4a563e863728d8713039aa50203f9"
VOCAB = 16384
LEX = re.compile(rb"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[ \t]+|.", re.DOTALL)
DOMAINS = ("docs", "code")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def domain_of(name):
    if name.endswith(".rst") and name.startswith(("Doc/tutorial/", "Doc/library/", "Doc/reference/", "Doc/howto/")):
        return "docs"
    parts = name.split("/")
    if name.startswith("Lib/") and name.endswith(".py") and not any(
        part in {"test", "tests", "idlelib", "ensurepip", "turtledemo"} for part in parts
    ):
        return "code"
    return None


def prepare():
    DATA.mkdir(exist_ok=True)
    archive = DATA / ARCHIVE
    if not archive.exists():
        with urllib.request.urlopen(URL, timeout=120) as source:
            archive.write_bytes(source.read())
    if sha(archive.read_bytes()) != ARCHIVE_SHA:
        raise ValueError("Source archive checksum mismatch")
    files = []
    seen = set()
    counts = collections.Counter()
    with tarfile.open(archive) as tar:
        (DATA / "CPython-LICENSE.txt").write_bytes(tar.extractfile("Python-3.13.2/LICENSE").read())
        for member in sorted(tar.getmembers(), key=lambda m: m.name):
            name = member.name.partition("/")[2]
            domain = domain_of(name)
            if not member.isfile() or not domain or member.size < 2048:
                continue
            body = tar.extractfile(member).read()
            digest = sha(body)
            if digest in seen:
                continue
            seen.add(digest)
            bucket = int(sha(("muon12-v1/" + name).encode())[:8], 16) % 10
            split = "train" if bucket < 8 else ("dev" if bucket == 8 else "test")
            if split == "train":
                counts.update(w for w in LEX.findall(body) if len(w) > 1)
            files.append((domain, split, name, digest, body))
    frequent = sorted(counts, key=lambda w: (-counts[w], w))[:VOCAB - 256]
    assert len(frequent) == VOCAB - 256
    lookup = {w: n + 256 for n, w in enumerate(frequent)}
    dump(DATA / "lexemes.json", [w.hex() for w in frequent])
    manifest = {"url": URL, "archive_sha256": ARCHIVE_SHA, "lexeme_sha256": sha((DATA / "lexemes.json").read_bytes()), "splits": {}}
    for domain in DOMAINS:
        for split in ("train", "dev", "test"):
            doc_rows, chunks, offset = [], [], 0
            for d, s, name, digest, body in files:
                if (d, s) != (domain, split):
                    continue
                ids = []
                for w in LEX.findall(body):
                    if w in lookup:
                        ids.append(lookup[w])
                    else:
                        ids.extend(w)
                if len(ids) < 65:
                    continue
                arr = np.array(ids, dtype="<u2")
                chunks.append(arr)
                doc_rows.append(dict(path=name, sha256=digest, start=offset, tokens=len(ids), bytes=len(body)))
                offset += len(ids)
            key = f"{domain}-{split}"
            packed = np.concatenate(chunks)
            packed.tofile(DATA / (key + ".bin"))
            manifest["splits"][key] = dict(sha256=sha(packed.tobytes()), tokens=offset, files=doc_rows)
    dump(DATA / "manifest.json", manifest)
    print({k: (len(v["files"]), v["tokens"]) for k, v in manifest["splits"].items()}, flush=True)


class Corpus:
    def __init__(self, domain, split):
        key = f"{domain}-{split}"
        part = read(DATA / "manifest.json")["splits"][key]
        self.tokens = np.memmap(DATA / (key + ".bin"), dtype="<u2", mode="r")
        self.starts = np.array([d["start"] for d in part["files"]])
        self.lengths = np.array([d["tokens"] for d in part["files"]])

    def batches(self, seed, count, batch, length):
        rng = np.random.default_rng(seed)
        valid = self.lengths - length
        cumulative = np.cumsum(np.maximum(valid, 0))
        draws = rng.integers(cumulative[-1], size=(count, batch))
        idx = np.searchsorted(cumulative, draws, side="right")
        starts = self.starts[idx] + draws - (cumulative[idx] - np.maximum(valid[idx], 0))
        # Adjacent tokens never cross a document boundary.
        return self.tokens[starts[:, :, None] + np.arange(length + 1)].astype(np.int64)


if __name__ == "__main__":
    prepare()
