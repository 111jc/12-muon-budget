"""Build or check the release file manifest and check the public ZIP byte-for-byte."""
import argparse
import hashlib
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "SHA256SUMS.txt"
REQUIRED = {
    ".zenodo.json", "AUDIT.md", "CITATION.cff", "LICENSE", "LICENSE-NOTES.md", "README.md",
    "paper/en.pdf", "paper/zh.pdf", "paper/en.tex", "paper/zh.tex", "paper/exhibits.tex",
    "paper/references.bib", "reproduce.ps1", "requirements-win-py313.lock", "data/manifest.json",
    "src/training.py", "results/paired.csv", "audit/independent.json",
}


def digest(handle):
    return hashlib.file_digest(handle, "sha256").hexdigest()


def tracked_names():
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    return set(raw.decode("utf-8").rstrip("\0").split("\0")) - {"", MANIFEST}


def write_manifest():
    names = tracked_names()
    assert REQUIRED <= names, REQUIRED - names
    lines = []
    for name in sorted(names):
        with (ROOT / name).open("rb") as source:
            lines.append(f"{digest(source)}  {name}\n")
    (ROOT / MANIFEST).write_bytes("".join(lines).encode("utf-8"))


def read_manifest(data):
    pairs = {}
    for line in data.decode("utf-8").splitlines():
        value, name = line.split("  ", 1)
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name or name in pairs or name == MANIFEST:
            raise ValueError("Unexpected manifest path: " + name)
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Invalid SHA-256 for " + name)
        pairs[name] = value
    assert REQUIRED <= pairs.keys(), REQUIRED - pairs.keys()
    return pairs


def verify_files(expected):
    for name, value in expected.items():
        with (ROOT / name).open("rb") as source:
            assert digest(source) == value, name


def verify_zip(file, expected_text, expected):
    with zipfile.ZipFile(file) as bundle:
        names = [i.filename for i in bundle.infolist() if not i.is_dir()]
        controls = [n for n in names if n==MANIFEST or (n.endswith("/"+MANIFEST) and n.count("/")==1)]
        assert len(controls)==1, controls
        prefix = controls[0][:-len(MANIFEST)]
        assert len(names)==len(set(names)) and all(n.startswith(prefix) for n in names)
        relative = {n[len(prefix):] for n in names}
        listed = expected.keys() | {MANIFEST}
        assert relative == listed, (relative-listed, listed-relative)
        assert bundle.read(controls[0])==expected_text
        for name, value in expected.items():
            with bundle.open(prefix+name) as source:
                assert digest(source)==value, name


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write-manifest", action="store_true")
    mode.add_argument("--archive", type=Path)
    mode.add_argument("--pack", type=Path)
    args = parser.parse_args()
    if args.write_manifest:
        write_manifest()
    expected_text = (ROOT / MANIFEST).read_bytes()
    expected = read_manifest(expected_text)
    if args.archive:
        verify_zip(args.archive, expected_text, expected)
    else:
        verify_files(expected)
    if args.pack:
        args.pack.parent.mkdir(parents=True, exist_ok=True)
        temp = args.pack.with_suffix(".zip.tmp")
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
            for name in sorted(expected.keys() | {MANIFEST}):
                bundle.write(ROOT / name, name)
        verify_zip(temp, expected_text, expected)
        temp.replace(args.pack)
        with args.pack.open("rb") as source:
            print(f"Archive SHA-256: {digest(source)}")
    print(f"Verified {len(expected)} files plus the manifest.")


if __name__ == "__main__":
    main()
