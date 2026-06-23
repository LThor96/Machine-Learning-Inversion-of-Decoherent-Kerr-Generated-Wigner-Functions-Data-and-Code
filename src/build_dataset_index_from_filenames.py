from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import pandas as pd


FILENAME_RE = re.compile(
    r"^N(?P<N>\d+)_chi(?P<chi>[mp\d]+p\d+)_k(?P<k>[mp\d]+p\d+)_g(?P<g>[mp\d]+p\d+)_i(?P<i>\d+)\.npz$"
)


def token_to_float(token: str) -> float:
    return float(token.replace("m", "-", 1).replace("p", ".", 1))


def parse_sample(path: Path, samples_dir: Path) -> dict:
    match = FILENAME_RE.match(path.name)
    if not match:
        raise ValueError(f"Unexpected sample filename: {path.name}")

    polar_path = path.with_suffix(".polar.npz")
    return {
        "file": path.relative_to(samples_dir.parent).as_posix(),
        "polar_file": polar_path.relative_to(samples_dir.parent).as_posix(),
        "chi": token_to_float(match.group("chi")),
        "n_photons": int(match.group("N")),
        "kappa": token_to_float(match.group("k")),
        "gamma_phi": token_to_float(match.group("g")),
        "sample_index": int(match.group("i")),
        "has_polar": polar_path.exists(),
        "cart_size_bytes": path.stat().st_size,
        "polar_size_bytes": polar_path.stat().st_size if polar_path.exists() else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples_dir", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--counts_csv", required=True)
    args = parser.parse_args()

    samples_dir = Path(args.samples_dir)
    if not samples_dir.is_dir():
        raise FileNotFoundError(f"samples_dir not found: {samples_dir}")

    rows = []
    for path in sorted(samples_dir.glob("*.npz")):
        if path.name.endswith(".polar.npz"):
            continue
        rows.append(parse_sample(path, samples_dir))

    if not rows:
        raise RuntimeError(f"No Cartesian .npz samples found in {samples_dir}")

    out_csv = Path(args.out_csv)
    counts_csv = Path(args.counts_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    counts_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    df = pd.DataFrame(rows)
    counts = (
        df.groupby("n_photons")
        .agg(
            count=("file", "size"),
            polar_count=("has_polar", "sum"),
            cart_bytes=("cart_size_bytes", "sum"),
            polar_bytes=("polar_size_bytes", "sum"),
        )
        .reset_index()
        .sort_values("n_photons")
    )
    counts.to_csv(counts_csv, index=False)

    print(f"Wrote {len(df)} rows -> {out_csv}")
    print(f"Wrote counts -> {counts_csv}")
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
