from pathlib import Path
import importlib.util
import sys


def main() -> int:
    print("Applying patches to valis to fix known bugs...")

    spec = importlib.util.find_spec("valis")
    if spec is None or spec.origin is None:
        print(
            "Error: valis module is not installed. Make sure to activate your virtual environment first."
        )
        return 1

    valis_dir = Path(spec.origin).resolve().parent

    # --- Patch 1: registration.py (SimilarityTransform -> AffineTransform) ---
    reg_file = valis_dir / "registration.py"
    if not reg_file.exists():
        print(f"Error: {reg_file} not found.")
        return 1

    reg_content = reg_file.read_text(encoding="utf-8")

    old_reg = "transform.SimilarityTransform(scale=sxy)"
    new_reg = "transform.AffineTransform(scale=sxy)"

    if old_reg in reg_content:
        reg_content = reg_content.replace(old_reg, new_reg)
        reg_file.write_text(reg_content, encoding="utf-8")
        print(f"Successfully patched SimilarityTransform in: {reg_file}")
    elif new_reg in reg_content:
        print(f"SimilarityTransform patch was already applied in: {reg_file}")
    else:
        print(f"Warning: Target string not found in {reg_file}.")

    # --- Patch 2: feature_detectors.py (CUDA detach().numpy() issue) ---
    fd_file = valis_dir / "feature_detectors.py"
    if not fd_file.exists():
        print(f"Error: {fd_file} not found.")
        return 1

    fd_content = fd_file.read_text(encoding="utf-8")

    modified = False
    if ".detach().numpy()" in fd_content:
        fd_content = fd_content.replace(".detach().numpy()", ".detach().cpu().numpy()")
        modified = True

    if ".detach().squeeze(0).numpy()" in fd_content:
        fd_content = fd_content.replace(
            ".detach().squeeze(0).numpy()", ".detach().cpu().squeeze(0).numpy()"
        )
        modified = True

    if modified:
        fd_file.write_text(fd_content, encoding="utf-8")
        print(f"Successfully patched CUDA detach() issues in: {fd_file}")
    elif ".detach().cpu().numpy()" in fd_content or ".detach().cpu().squeeze(0).numpy()" in fd_content:
        print(f"CUDA detach() patch was already applied in: {fd_file}")
    else:
        print(f"Warning: Target detach() strings not found in {fd_file}.")

    # --- Patch 3: feature_matcher.py (CUDA detach().numpy() issue) ---
    fm_file = valis_dir / "feature_matcher.py"
    if not fm_file.exists():
        print(f"Error: {fm_file} not found.")
        return 1

    fm_content = fm_file.read_text(encoding="utf-8")

    modified_fm = False
    if ".detach().numpy()" in fm_content:
        fm_content = fm_content.replace(".detach().numpy()", ".detach().cpu().numpy()")
        modified_fm = True

    if modified_fm:
        fm_file.write_text(fm_content, encoding="utf-8")
        print(f"Successfully patched CUDA detach() issues in: {fm_file}")
    elif ".detach().cpu().numpy()" in fm_content:
        print(f"CUDA detach() patch was already applied in: {fm_file}")
    else:
        print(f"Warning: Target detach() strings not found in {fm_file}.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
