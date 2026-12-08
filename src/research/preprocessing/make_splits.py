#!/usr/bin/env python3
"""
Generates patient-level grouped k-fold train/val/test splits.

- Each patient is assigned entirely to a single split (never split across WSI files).
- Patients WITH known B2R: distributed in a stratified manner across test folds (round-robin
  on sorted B2R values) so that each fold has a similar B2R distribution.
- Patients WITHOUT known B2R (including those absent from metadata.csv):
  distributed via round-robin simply to balance training volumes.
- From the remaining pool, a small validation set is carved out for early stopping.
- The specified corrupted/misaligned pair is excluded upstream.

Output per fold (fold_i.yaml), ONLY lists of WSI files:
  train: [...]
  val:   [...]
  test:  [...]
"""

import argparse
import csv
import re
import random
from pathlib import Path

try:
    import yaml
except ImportError:
    raise SystemExit("pyyaml is required: pip install pyyaml --break-system-packages")

PATIENT_RE = re.compile(r'^([^_]+)_')

EXCLUDED_PAIRS = {
    # Add any slide IDs to exclude here, e.g. "CASE_001.__1"
}


def patient_key(pair_line: str) -> str:
    m = PATIENT_RE.match(pair_line)
    if not m:
        raise ValueError(f"Unable to extract patient ID from: {pair_line!r}")
    return m.group(1)


def load_pairs(pairs_path: Path):
    lines = [l.strip() for l in pairs_path.read_text().splitlines() if l.strip()]
    # The first line of the file is a header/filename, not an actual pair
    lines = [l for l in lines if l != pairs_path.name]

    excluded = []
    kept = []
    for l in lines:
        if l in EXCLUDED_PAIRS:
            excluded.append(l)
            continue
        kept.append(l)

    patients = {}
    for l in kept:
        pid = patient_key(l)
        patients.setdefault(pid, []).append(l)

    return patients, excluded


def load_metadata(meta_path: Path):
    """Returns a dict mapping patient_id -> dict(b2r: float|None, diagnosis, n_nodules, ...)."""
    info = {}
    with meta_path.open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = patient_key(row["STRINGA"].strip())
            b2r_raw = (row.get("B2R") or "").strip()
            try:
                b2r = float(b2r_raw) if b2r_raw else None
            except ValueError:
                b2r = None
            info[pid] = {
                "b2r": b2r,
                "diagnosis": (row.get("HISTALDO") or "").strip(),
                "classic_vs_non_classic": (row.get("Classic vs Non classic") or "").strip(),
                "n_nodules": (row.get("NODULI (adenoma/nodules)") or "").strip(),
                "sex": (row.get("SESSO") or "").strip(),
            }
    return info


def stratified_round_robin_folds(patient_ids, sort_key, k, rng):
    """Assigns patient_ids to k folds: sorts by sort_key, then distributes
    in blocks of k in alternating (serpentine) order so that extreme values
    do not all end up grouped in the same folds."""
    ids = sorted(patient_ids, key=sort_key)
    folds = [[] for _ in range(k)]
    block = 0
    i = 0
    while i < len(ids):
        block_ids = ids[i:i + k]
        if block % 2 == 1:
            block_ids = list(reversed(block_ids))
        for j, pid in enumerate(block_ids):
            folds[j].append(pid)
        i += k
        block += 1
    return folds


def round_robin_folds(patient_ids, k, rng):
    ids = list(patient_ids)
    rng.shuffle(ids)
    folds = [[] for _ in range(k)]
    for i, pid in enumerate(ids):
        folds[i % k].append(pid)
    return folds


def build_test_folds(patients, metadata, k, seed):
    rng = random.Random(seed)

    with_b2r = [pid for pid in patients if metadata.get(pid, {}).get("b2r") is not None]
    without_b2r = [pid for pid in patients if pid not in with_b2r]

    b2r_folds = stratified_round_robin_folds(
        with_b2r, sort_key=lambda pid: metadata[pid]["b2r"], k=k, rng=rng
    )
    no_b2r_folds = round_robin_folds(without_b2r, k=k, rng=rng)

    folds = [sorted(b + n) for b, n in zip(b2r_folds, no_b2r_folds)]
    return folds, with_b2r, without_b2r


def carve_val_split(pool_patients, metadata, n_val, seed):
    """From a pool of patients (the non-test patients of a fold), selects n_val patients
    for the validation set, stratifying on B2R when possible and
    distributing the rest across others using round-robin."""
    rng = random.Random(seed)

    with_b2r = sorted(
        [pid for pid in pool_patients if metadata.get(pid, {}).get("b2r") is not None],
        key=lambda pid: metadata[pid]["b2r"],
    )
    without_b2r = [pid for pid in pool_patients if pid not in with_b2r]
    rng.shuffle(without_b2r)

    # Proportion of validation patients to select from each group, based on its share in the pool
    n_pool = len(pool_patients)
    n_val_b2r = round(n_val * len(with_b2r) / n_pool) if n_pool else 0
    n_val_b2r = min(n_val_b2r, len(with_b2r))
    n_val_no_b2r = n_val - n_val_b2r
    n_val_no_b2r = min(max(n_val_no_b2r, 0), len(without_b2r))

    # Pick evenly spaced samples along the B2R range so the validation set covers the distribution well
    if n_val_b2r > 0 and len(with_b2r) > 0:
        idxs = [round(i * (len(with_b2r) - 1) / max(n_val_b2r - 1, 1)) for i in range(n_val_b2r)] \
            if n_val_b2r > 1 else [len(with_b2r) // 2]
        idxs = sorted(set(idxs))
        val_b2r = [with_b2r[i] for i in idxs]
    else:
        val_b2r = []

    val_no_b2r = without_b2r[:n_val_no_b2r]

    val_patients = set(val_b2r + val_no_b2r)
    train_patients = [pid for pid in pool_patients if pid not in val_patients]
    return sorted(train_patients), sorted(val_patients)


def wsi_files(pids, patients):
    files = []
    for pid in pids:
        files.extend(patients[pid])
    return sorted(files)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--pairs",
        type=str,
        default="additional_data/pairs.txt",
        help="Path to pairs.txt file (default: additional_data/pairs.txt)",
    )
    ap.add_argument(
        "--metadata",
        type=str,
        default="additional_data/metadata.csv",
        help="Path to metadata.csv file (default: additional_data/metadata.csv)",
    )
    ap.add_argument(
        "--out",
        type=str,
        default="yaml_configs/splits",
        help="Output directory for generated fold YAML files (default: yaml_configs/splits)",
    )
    ap.add_argument("--k", type=int, default=4, help="Number of folds")
    ap.add_argument(
        "--n_val",
        type=int,
        default=2,
        help="Number of validation patients per fold",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    args = ap.parse_args()

    pairs_path = Path(args.pairs)
    meta_path = Path(args.metadata)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    patients, excluded = load_pairs(pairs_path)
    metadata = load_metadata(meta_path)

    test_folds, with_b2r, without_b2r = build_test_folds(patients, metadata, args.k, args.seed)

    print(f"Total patients: {len(patients)} | with B2R: {len(with_b2r)} | without B2R: {len(without_b2r)}")
    print(f"Excluded pairs: {excluded}")
    print()

    for i, test_patients in enumerate(test_folds):
        pool = sorted(set(patients) - set(test_patients))
        train_patients, val_patients = carve_val_split(pool, metadata, args.n_val, seed=args.seed + i)

        fold_dict = {
            "train": wsi_files(train_patients, patients),
            "val": wsi_files(val_patients, patients),
            "test": wsi_files(sorted(test_patients), patients),
        }

        out_path = out_dir / f"fold_{i}.yaml"
        with out_path.open("w") as f:
            yaml.dump(fold_dict, f, sort_keys=False, allow_unicode=True)
        print(
            f"Fold {i}: train={len(train_patients)} pat / "
            f"val={len(val_patients)} pat / "
            f"test={len(test_patients)} pat -> {out_path}"
        )


if __name__ == "__main__":
    main()
