"""Measure shared, one-off dataset preparation in a separate folder."""
import shutil
import tempfile
import time
from pathlib import Path

import data


def main():
    out=data.ROOT/"tmp"
    out.mkdir(exist_ok=True)
    expected=(data.DATA/"manifest.json").read_bytes()
    with tempfile.TemporaryDirectory(dir=out,prefix="corpus-") as tmp:
        original=data.DATA
        shutil.copy2(original/data.ARCHIVE,Path(tmp)/data.ARCHIVE)
        try:
            data.DATA=Path(tmp)
            start=time.perf_counter()
            data.prepare()
            elapsed=time.perf_counter()-start
            assert (data.DATA/"manifest.json").read_bytes()==expected
        finally:
            data.DATA=original
    data.dump(data.ROOT/"logs/shared_preparation.json",dict(seconds=elapsed,verified_manifest=data.sha(expected),
        scope="Local cached source archive: checksum, file selection, training-only vocabulary, tokenization and output. Network acquisition excluded."))


if __name__=="__main__":
    main()
