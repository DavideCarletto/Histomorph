"""Audit the MPP that the WSI/nodule pipeline will use for every slide."""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.research.estimate.wsi_tile_processor import _get_mpp_with_source, _open_slide


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", help="WSI file or directory searched recursively")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--filename_contains", default="_pred_IHC")
    args = parser.parse_args()

    if os.path.isdir(args.input_path):
        paths = []
        for extension in ("*.tif", "*.tiff", "*.ndpi", "*.svs"):
            paths.extend(glob.glob(os.path.join(args.input_path, "**", extension), recursive=True))
        paths = sorted(set(paths))
    else:
        paths = [args.input_path]
    if args.filename_contains:
        paths = [path for path in paths if args.filename_contains in os.path.basename(path)]
    if not paths:
        raise FileNotFoundError("No matching WSI files found")

    rows = []
    failures = 0
    for path in paths:
        slide = None
        try:
            slide = _open_slide(path, backend="auto")
            mpp, source = _get_mpp_with_source(slide)
            status = "ok"
            error = ""
        except Exception as exc:
            mpp, source, status, error = "", "", "error", str(exc)
            failures += 1
        finally:
            if slide is not None:
                slide.close()
        rows.append({
            "path": os.path.abspath(path),
            "mpp_level0_um": mpp,
            "mpp_source": source,
            "status": status,
            "error": error,
        })

    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Audited {len(rows)} WSI(s): {len(rows) - failures} OK, {failures} errors")
    print(output)
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
