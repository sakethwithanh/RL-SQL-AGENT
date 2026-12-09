"""Download the Spider dataset (questions + SQLite databases) and verify its checksum.

Usage:
    uv run python -m sqlagent.download            # into data/raw/
    uv run python -m sqlagent.download --dest /kaggle/working/data/raw

Safe to re-run: skips the download if a verified zip is already present.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

# Official Yale distribution (linked from https://yale-lily.github.io/spider), hosted on Google Drive.
SPIDER_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J&export=download&confirm=t"
)
# Matches the checksum published by an independent mirror of the same file.
SPIDER_SHA256 = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"

DEFAULT_DEST = Path("data/raw")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_spider(dest: Path = DEFAULT_DEST) -> Path:
    """Download + verify + extract Spider. Returns the path to the `spider_data/` folder."""
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / "spider_data.zip"
    out_dir = dest / "spider_data"

    if not (zip_path.exists() and sha256_of(zip_path) == SPIDER_SHA256):
        print(f"Downloading Spider (~206 MB) to {zip_path} ...")
        tmp = zip_path.with_suffix(".part")
        with urllib.request.urlopen(SPIDER_URL) as resp, tmp.open("wb") as f:
            shutil.copyfileobj(resp, f)
        got = sha256_of(tmp)
        if got != SPIDER_SHA256:
            tmp.unlink()
            raise RuntimeError(f"Checksum mismatch: expected {SPIDER_SHA256}, got {got}")
        tmp.rename(zip_path)
    else:
        print("Verified zip already present, skipping download.")

    if not (out_dir / "dev.json").exists():
        print(f"Extracting to {out_dir} ...")
        with zipfile.ZipFile(zip_path) as zf:
            members = [m for m in zf.namelist() if not m.startswith("__MACOSX/")]
            zf.extractall(dest, members=members)

    print(f"Spider ready at {out_dir}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    download_spider(parser.parse_args().dest)


if __name__ == "__main__":
    main()
