"""Model-independent matching of GT and predicted patch files."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, List


def list_images(
    root: str,
    exts: Iterable[str],
    subdir_filter: str | None = None,
) -> Dict[str, str]:
    """Map canonical patch keys to paths relative to ``root``.

    Centralized inference writes ``<case>/<kind>/<filename>`` where ``kind`` is
    typically ``ihc`` or ``pred``. Removing that selected component produces
    the same key on both sides: ``<case>/<filename>``. Recursive discovery also
    supports deeper model-independent output layouts.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"Image root not found: {root}")

    normalized_exts = tuple(str(ext).lower() for ext in exts)
    images: Dict[str, str] = {}
    for path in sorted(root_path.rglob("*")):
        if not path.is_file() or not path.name.lower().endswith(normalized_exts):
            continue

        relative = path.relative_to(root_path)
        parts = list(relative.parts)
        if subdir_filter is not None:
            matching_indices = [
                index
                for index, part in enumerate(parts[:-1])
                if part == subdir_filter
            ]
            if not matching_indices:
                continue
            parts.pop(matching_indices[-1])

        canonical_key = os.path.join(*parts)
        relative_path = str(relative)
        if canonical_key in images:
            raise ValueError(
                "Duplicate canonical patch key "
                f"{canonical_key!r}: {images[canonical_key]!r} and {relative_path!r}"
            )
        images[canonical_key] = relative_path
    return images


def shared_filenames(
    gt_dir: str,
    pred_dir: str,
    exts: Iterable[str],
    gt_filter: str | None = None,
    pred_filter: str | None = None,
) -> List[tuple[str, str]]:
    """Return matched ``(gt_relative_path, pred_relative_path)`` pairs."""
    gt_dict = list_images(gt_dir, exts, gt_filter)
    pred_dict = list_images(pred_dir, exts, pred_filter)

    gt_names = set(gt_dict)
    pred_names = set(pred_dict)
    shared_names = sorted(gt_names.intersection(pred_names))

    only_gt = gt_names - pred_names
    only_pred = pred_names - gt_names
    if only_gt:
        preview = sorted(only_gt)[:5]
        suffix = "..." if len(only_gt) > 5 else ""
        print(
            f"Warning: {len(only_gt)} file(s) in GT but not in pred "
            f"(will be skipped): {preview}{suffix}"
        )
    if only_pred:
        preview = sorted(only_pred)[:5]
        suffix = "..." if len(only_pred) > 5 else ""
        print(
            f"Warning: {len(only_pred)} file(s) in pred but not in GT "
            f"(will be skipped): {preview}{suffix}"
        )

    return [(gt_dict[name], pred_dict[name]) for name in shared_names]


# Backward-compatible private aliases used by existing callers.
_list_images = list_images
_shared_filenames = shared_filenames
