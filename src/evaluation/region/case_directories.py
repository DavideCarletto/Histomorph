from __future__ import annotations

import os
from typing import Dict, List


def _list_cases(root: str) -> List[str]:
    return sorted(
        [name for name in os.listdir(root) if os.path.isdir(os.path.join(root, name))]
    )


def collect_case_dirs(
    gt_root: str,
    pred_root: str,
    gt_subdirs: List[str] | None,
    pred_subdirs: List[str] | None,
    case_ids: List[str] | None,
) -> List[Dict[str, object]]:
    if gt_subdirs and pred_subdirs and len(gt_subdirs) != len(pred_subdirs):
        raise ValueError(
            "GT and prediction subdir lists must have the same length so "
            "empty strata can be matched safely"
        )

    gt_cases = set(_list_cases(gt_root))
    pred_cases = set(_list_cases(pred_root))
    shared = sorted(gt_cases.intersection(pred_cases))

    if case_ids:
        shared = [case_id for case_id in shared if case_id in case_ids]

    case_dirs = []
    for case_id in shared:
        gt_case_root = os.path.join(gt_root, case_id)
        pred_case_root = os.path.join(pred_root, case_id)

        if gt_subdirs and pred_subdirs:
            gt_dirs = []
            pred_dirs = []
            for gt_subdir, pred_subdir in zip(gt_subdirs, pred_subdirs):
                gt_dir = os.path.join(gt_case_root, gt_subdir)
                pred_dir = os.path.join(pred_case_root, pred_subdir)
                gt_exists = os.path.isdir(gt_dir)
                pred_exists = os.path.isdir(pred_dir)

                # An absent directory on both sides is a legitimate empty
                # evaluation stratum. It contributes no reconstruction tiles.
                if not gt_exists and not pred_exists:
                    continue
                if gt_exists != pred_exists:
                    raise FileNotFoundError(
                        "GT/prediction stratum directory mismatch for "
                        f"case {case_id!r}: GT={gt_dir!r} ({gt_exists}), "
                        f"prediction={pred_dir!r} ({pred_exists})"
                    )
                gt_dirs.append(gt_dir)
                pred_dirs.append(pred_dir)

            if not gt_dirs:
                # Output roots may also contain non-case directories such as
                # ``metrics``. Ignore those during automatic discovery, but
                # keep an explicit requested case strict.
                if case_ids and case_id in case_ids:
                    raise FileNotFoundError(
                        "No paired evaluation-stratum directories found for "
                        f"requested case {case_id!r}"
                    )
                continue
        else:
            gt_dirs = (
                [os.path.join(gt_case_root, subdir) for subdir in gt_subdirs]
                if gt_subdirs
                else [gt_case_root]
            )
            pred_dirs = (
                [os.path.join(pred_case_root, subdir) for subdir in pred_subdirs]
                if pred_subdirs
                else [pred_case_root]
            )
        case_dirs.append(
            {"case_id": case_id, "gt_dirs": gt_dirs, "pred_dirs": pred_dirs}
        )

    return case_dirs
