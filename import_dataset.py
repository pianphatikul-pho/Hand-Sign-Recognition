"""Convert the ASLNow! fingerspelling dataset into data/asl_now.csv.

Dataset (MIT license): https://huggingface.co/datasets/sid220/asl-now-fingerspelling
Download it first (about 10 MB):
  git clone --depth 1 https://huggingface.co/datasets/sid220/asl-now-fingerspelling datasets/asl-now

Each JSON file there holds 21 MediaPipe hand landmarks for one letter (A-Z).
The dataset doesn't record which hand or camera shape was used, so those are
left blank and train.py adds mirrored / differently-shaped copies to cover both.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from common import DATA_DIR, ROOT

DEFAULT_SRC = ROOT / "datasets" / "asl-now"
OUT_PATH = DATA_DIR / "asl_now.csv"


def read_sample(path: Path) -> list[float] | None:
    try:
        points = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(points, list) or len(points) != 21:
        return None
    try:
        return [float(p[k]) for p in points for k in ("x", "y", "z")]
    except (TypeError, KeyError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="?", type=Path, default=DEFAULT_SRC, help="dataset folder (default: datasets/asl-now)")
    args = ap.parse_args()

    if not args.src.is_dir():
        raise SystemExit(f"Dataset folder not found: {args.src}\nSee the download command at the top of this file.")

    counts, skipped = Counter(), 0
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", newline="") as f:
        writer = csv.writer(f)
        for letter_dir in sorted(p for p in args.src.iterdir() if p.is_dir() and len(p.name) == 1 and p.name.isalpha()):
            label = letter_dir.name.lower()
            for path in sorted(letter_dir.glob("*.json")):
                values = read_sample(path)
                if values is None:
                    skipped += 1
                    continue
                writer.writerow([label, "", "0", *(f"{v:.6f}" for v in values)])
                counts[label] += 1

    print(f"Wrote {sum(counts.values())} samples ({len(counts)} letters) to {OUT_PATH}")
    if skipped:
        print(f"Skipped {skipped} unreadable files")
    print("Next: python train.py")


if __name__ == "__main__":
    main()
