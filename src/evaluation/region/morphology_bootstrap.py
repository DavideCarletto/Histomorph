"""Patient-clustered confidence intervals for matched-component morphology."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


FEATURES = ("area", "perimeter", "eccentricity", "solidity", "circularity")


def patient_id_from_case_id(case_id: str) -> str:
    name = str(case_id)
    if "__" in name:
        return name.split("__", 1)[0].rstrip(".")
    parts = name.split("_")
    return "_".join(parts[:3]) if len(parts) >= 3 else name


def _pearson_from_sums(n, sx, sy, sxx, syy, sxy):
    with np.errstate(divide="ignore", invalid="ignore"):
        covariance = sxy - sx * sy / n
        variance_x = sxx - sx * sx / n
        variance_y = syy - sy * sy / n
        denominator = np.sqrt(np.maximum(variance_x, 0) * np.maximum(variance_y, 0))
        result = covariance / denominator
    return np.where((n > 1) & (denominator > 0), result, np.nan)


def _feature_statistics(rows: list[dict], feature: str, iterations: int, seed: int):
    parsed = []
    for row in rows:
        try:
            gt = float(row[f"{feature}_gt"])
            pred = float(row[f"{feature}_pred"])
        except (KeyError, TypeError, ValueError):
            continue
        if np.isfinite(gt) and np.isfinite(pred):
            parsed.append((patient_id_from_case_id(row.get("case_id", "")), gt, pred))

    if not parsed:
        return None

    patients = sorted({patient for patient, _gt, _pred in parsed})
    patient_index = {patient: index for index, patient in enumerate(patients)}
    count = np.zeros(len(patients), dtype=np.float64)
    abs_error = np.zeros(len(patients), dtype=np.float64)
    sx = np.zeros(len(patients), dtype=np.float64)
    sy = np.zeros(len(patients), dtype=np.float64)
    sxx = np.zeros(len(patients), dtype=np.float64)
    syy = np.zeros(len(patients), dtype=np.float64)
    sxy = np.zeros(len(patients), dtype=np.float64)

    for patient, gt, pred in parsed:
        index = patient_index[patient]
        count[index] += 1
        abs_error[index] += abs(pred - gt)
        sx[index] += gt
        sy[index] += pred
        sxx[index] += gt * gt
        syy[index] += pred * pred
        sxy[index] += gt * pred

    total_n = count.sum()
    point_mae = abs_error.sum() / total_n
    point_pearson = _pearson_from_sums(
        np.asarray([total_n]),
        np.asarray([sx.sum()]),
        np.asarray([sy.sum()]),
        np.asarray([sxx.sum()]),
        np.asarray([syy.sum()]),
        np.asarray([sxy.sum()]),
    )[0]

    if len(patients) < 2:
        boot_mae = np.asarray([], dtype=np.float64)
        boot_pearson = np.asarray([], dtype=np.float64)
    else:
        rng = np.random.default_rng(seed)
        weights = rng.multinomial(
            len(patients),
            np.full(len(patients), 1.0 / len(patients)),
            size=iterations,
        ).astype(np.float64)
        boot_n = weights @ count
        boot_mae = (weights @ abs_error) / boot_n
        boot_pearson = _pearson_from_sums(
            boot_n,
            weights @ sx,
            weights @ sy,
            weights @ sxx,
            weights @ syy,
            weights @ sxy,
        )

    return point_mae, point_pearson, boot_mae, boot_pearson, len(parsed), len(patients)


def _summary_row(metric, estimate, bootstrap, n_components, n_patients, iterations, seed):
    bootstrap = bootstrap[np.isfinite(bootstrap)]
    if bootstrap.size:
        low, high = np.percentile(bootstrap, [2.5, 97.5])
        std = np.std(bootstrap, ddof=1) if bootstrap.size > 1 else np.nan
    else:
        low = high = std = np.nan
    return {
        "metric": metric,
        "mean": float(estimate),
        "bootstrap_std": float(std),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n_components": int(n_components),
        "n_patients": int(n_patients),
        "bootstrap_unit": "patient",
        "bootstrap_iterations": int(iterations),
        "bootstrap_seed": int(seed),
    }


def summarize(rows: list[dict], iterations: int = 10000, seed: int = 42) -> list[dict]:
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    summary = []
    for feature in FEATURES:
        stats = _feature_statistics(rows, feature, iterations, seed)
        if stats is None:
            continue
        mae, pearson, boot_mae, boot_pearson, n_components, n_patients = stats
        summary.append(_summary_row(
            f"{feature}_mae", mae, boot_mae, n_components, n_patients, iterations, seed
        ))
        summary.append(_summary_row(
            f"{feature}_pearson", pearson, boot_pearson,
            n_components, n_patients, iterations, seed
        ))
    return summary


def read_rows(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_summary(path: str | Path, rows: list[dict]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else ["metric"]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_csv",
        required=True,
        action="append",
        help="Input morphology CSV; repeat to produce one pooled OOF summary",
    )
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = []
    for input_csv in args.input_csv:
        rows.extend(read_rows(input_csv))
    summary = summarize(rows, args.iterations, args.seed)
    write_summary(args.output_csv, summary)
    print(
        f"Wrote {args.output_csv}: {len(rows)} matched components from "
        f"{len(args.input_csv)} file(s), "
        f"patient-cluster bootstrap={args.iterations}"
    )


if __name__ == "__main__":
    main()
