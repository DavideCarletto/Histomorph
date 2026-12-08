from __future__ import annotations

import csv
import math
from typing import Iterable

import numpy as np


def summarize_rows(rows: Iterable[dict], keys: list[str] | None = None) -> dict:
    rows = list(rows)
    if not rows:
        return {}

    if keys is None:
        keys = sorted({k for row in rows for k in row.keys()})

    summary = {}
    for key in keys:
        values = []
        for row in rows:
            val = row.get(key)
            if val is None:
                continue
            try:
                val = float(val)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(val):
                continue
            values.append(val)

        if not values:
            continue

        arr = np.asarray(values, dtype=np.float64)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        n = int(len(arr))
        ci95 = float(1.96 * std / math.sqrt(n)) if n > 1 else 0.0
        summary[key] = {
            "mean": mean,
            "std": std,
            "ci95": ci95,
            "n": n,
        }

    return summary


def write_summary_csv(output_csv: str, summary: dict) -> None:
    if not summary:
        return

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "mean", "std", "ci95", "n"])
        writer.writeheader()
        for key, stats in summary.items():
            writer.writerow({
                "metric": key,
                "mean": stats.get("mean", ""),
                "std": stats.get("std", ""),
                "ci95": stats.get("ci95", ""),
                "n": stats.get("n", ""),
            })
