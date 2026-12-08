import os
import glob
import re
import argparse
import tempfile
import multiprocessing
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["LIBTIFF_MAX_SINGLE_ALLOC"] = "0"
os.environ["VIPS_DISC_THRESHOLD"] = "100m"
os.environ["VIPS_MAX_MEM"] = "0"

import pyvips
from valis import registration, slide_io
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
pyvips_logger = logging.getLogger("pyvips")
pyvips_logger.setLevel(logging.ERROR)

pyvips.cache_set_max(0)  # Disable pyvips caching to reduce memory usage
pyvips.cache_set_max_mem(0)  # Disable pyvips caching to reduce memory usage


def process_pair(pair_id, file_a, file_b, args):
    """
    Applies non-rigid registration to an already rigidly-registered pair of WSIs using Valis.
    Returns:
        tuple: (pair_id, status, message) where status is one of
               'ALREADY_PROCESSED', 'SUCCESS', 'SKIPPED', 'FAILED'
    """
    pair_out_dir = os.path.join(args.out_dir, "registered", pair_id)
    
    # Check if already processed.
    # Guard against abrupt SLURM kills that leave truncated OME-TIFFs on disk:
    if os.path.exists(pair_out_dir):
        existing_tiffs = glob.glob(os.path.join(pair_out_dir, "*.ome.tiff"))
        if len(existing_tiffs) >= 2:
            min_size = min(os.path.getsize(f) for f in existing_tiffs)
            if min_size > 1 * 1024 * 1024:  # 1 MB
                msg = f"Already processed (found {len(existing_tiffs)} .ome.tiff files)."
                print(f"[{pair_id}] {msg}")
                return (pair_id, "ALREADY_PROCESSED", msg)
            else:
                # Truncated files from a previous abrupt kill — remove and reprocess
                print(f"[{pair_id}] Found {len(existing_tiffs)} .ome.tiff but smallest is "
                      f"{min_size/1024:.0f} KB — likely truncated. Removing and reprocessing.")
                for f in existing_tiffs:
                    try:
                        os.remove(f)
                    except OSError:
                        pass
            
    os.makedirs(pair_out_dir, exist_ok=True)
    
    # Create temporary symlinks for Valis input
    with tempfile.TemporaryDirectory() as temp_dir:
        symlink_a = os.path.join(temp_dir, os.path.basename(file_a))
        symlink_b = os.path.join(temp_dir, os.path.basename(file_b))
        os.symlink(file_a, symlink_a)
        os.symlink(file_b, symlink_b)
        
        registrar = None
        try:
            # Use H&E (file_a) as the reference slide
            reference_slide = os.path.basename(file_a)
            valis_kwargs = {
                "src_dir": temp_dir,
                "dst_dir": pair_out_dir,
                "reference_img_f": reference_slide,
                "align_to_reference": True,
            }
            registrar = registration.Valis(**valis_kwargs)
            rigid_registrar, non_rigid_registrar, error_df = registrar.register()
            
            if not rigid_registrar or len(registrar.slide_dict) < 2:
                msg = "Registration failed or insufficient slides registered."
                print(f"[{pair_id}] [SKIP] {msg}")
                for partial_file in glob.glob(os.path.join(pair_out_dir, "*.ome.tiff")):
                    try:
                        os.remove(partial_file)
                    except OSError:
                        pass
                return (pair_id, "SKIPPED", msg)

            bad_slides = [s.name for s in registrar.slide_dict.values() if getattr(s, "stack_idx", None) is None]
            if bad_slides:
                msg = f"Corrupted or unreadable slide(s) detected (stack_idx is None): {', '.join(bad_slides)}"
                print(f"[{pair_id}] [SKIP] {msg}")
                for partial_file in glob.glob(os.path.join(pair_out_dir, "*.ome.tiff")):
                    try:
                        os.remove(partial_file)
                    except OSError:
                        pass
                return (pair_id, "SKIPPED", msg)

            # Save registered images to OME-TIFF with non_rigid=True
            registrar.warp_and_save_slides(
                pair_out_dir, 
                crop=args.crop, 
                level=args.level, 
                non_rigid=True,
                pyramid=True, 
                compression="jpeg", 
                Q=95, 
                tile_wh=256
            )
            saved_tiffs = glob.glob(os.path.join(pair_out_dir, "*.ome.tiff"))
            if len(saved_tiffs) < 2:
                msg = f"Expected 2 registered slides, but found {len(saved_tiffs)}"
                print(f"[{pair_id}] [SKIP] {msg}")
                for partial_file in glob.glob(os.path.join(pair_out_dir, "*.ome.tiff")):
                    try:
                        os.remove(partial_file)
                    except OSError:
                        pass
                return (pair_id, "SKIPPED", msg)

            msg = f"Successfully refined with non-rigid registration and saved (Level {args.level})."
            print(f"[{pair_id}] {msg}")
            return (pair_id, "SUCCESS", msg)
        except TypeError as te:
            msg = f"Corrupted slide data or sorting error during registration: {te}"
            print(f"[{pair_id}] [SKIP] {msg}")
            for partial_file in glob.glob(os.path.join(pair_out_dir, "*.ome.tiff")):
                try:
                    os.remove(partial_file)
                except OSError:
                    pass
            return (pair_id, "SKIPPED", msg)
        except pyvips.Error as ve:
            msg = f"PyVIPS Error during registration/warping: {ve}"
            print(f"[{pair_id}] [SKIP] {msg}")
            pyvips_logger.error(f"[{pair_id}] PyVIPS detailed error: {ve}", exc_info=True)
            for partial_file in glob.glob(os.path.join(pair_out_dir, "*.ome.tiff")):
                try:
                    os.remove(partial_file)
                except OSError:
                    pass
            return (pair_id, "SKIPPED", msg)
        except Exception as e:
            msg = f"General error during registration: {e}"
            print(f"[{pair_id}] [FAILED] {msg}")
            logging.error(f"[{pair_id}] General error during registration: {e}", exc_info=True)
            for partial_file in glob.glob(os.path.join(pair_out_dir, "*.ome.tiff")):
                try:
                    os.remove(partial_file)
                except OSError:
                    pass
            return (pair_id, "FAILED", msg)
        finally:
            if registrar is not None and hasattr(registrar, "kill_keep_alive"):
                try:
                    registrar.kill_keep_alive()
                except Exception:
                    pass


def find_valid_pairs(src_dir):
    """
    Scans src_dir (or src_dir/registered) for pair subdirectories containing
    rigidly registered .ome.tiff files.
    Returns:
        dict: {pair_id: {'A': path_to_A, 'B': path_to_B}}
    """
    search_dir = os.path.join(src_dir, "registered") if os.path.exists(os.path.join(src_dir, "registered")) else src_dir
    
    valid_pairs = {}
    pair_dirs = sorted(glob.glob(os.path.join(search_dir, "*")))
    for pdir in pair_dirs:
        if not os.path.isdir(pdir):
            continue
        pair_id = os.path.basename(pdir)
        tiffs = sorted(glob.glob(os.path.join(pdir, "*.ome.tiff")))
        if len(tiffs) != 2:
            print(f"[{pair_id}] [SKIP] Expected 2 .ome.tiff files in {pdir}, found {len(tiffs)}.")
            continue
            
        file_a = None
        file_b = None
        for f in tiffs:
            basename = os.path.basename(f)
            if 'A.' in basename or '__1A' in basename or 'A' in basename.split('_')[-1] or re.search(r'\d+A\.', basename):
                file_a = f
            elif 'B.' in basename or '__1B' in basename or 'B' in basename.split('_')[-1] or re.search(r'\d+B\.', basename):
                file_b = f
                
        if not file_a or not file_b or file_a == file_b:
            file_a, file_b = tiffs[0], tiffs[1]
            
        valid_pairs[pair_id] = {'A': file_a, 'B': file_b}
        
    return valid_pairs


def main():
    parser = argparse.ArgumentParser(description="WSI Non-Rigid Alignment Refinement with Valis")
    parser.add_argument("--src_dir", type=str, required=True,
                        help="Directory containing the rigidly aligned pairs (either the root aligned directory or aligned/registered)")
    parser.add_argument("--out_dir", type=str, required=True,
                        help="Output directory for non-rigidly refined slides")
    parser.add_argument("--level", type=int, default=0,
                        help="Pyramid level of the input .ome.tiff to save (default: 0 = original resolution of the input rigid .ome.tiff)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of parallel processes for registering pairs")
    parser.add_argument("--crop", type=str, default="reference", choices=["reference", "bbox", "overlap"],
                        help="How to crop the registered images (default: reference)")
    args = parser.parse_args()

    valid_pairs = find_valid_pairs(args.src_dir)
    print(f"Found {len(valid_pairs)} valid rigidly-registered pairs to refine in {args.src_dir}.")
    
    outcomes = []
    try:
        if args.workers > 1:
            ctx = multiprocessing.get_context('spawn')
            with ctx.Pool(args.workers, maxtasksperchild=1) as pool:
                results = []
                for pair_id, paths in valid_pairs.items():
                    results.append(pool.apply_async(process_pair, (pair_id, paths['A'], paths['B'], args)))
                for r in results:
                    try:
                        outcomes.append(r.get())
                    except Exception as e:
                        outcomes.append(("UNKNOWN_PAIR", "FAILED", str(e)))
        else:
            for pair_id, paths in valid_pairs.items():
                outcomes.append(process_pair(pair_id, paths['A'], paths['B'], args))
    finally:
        try:
            registration.kill_jvm()
        except Exception:
            pass

    # Save summary report
    summary_log_path = os.path.join(args.out_dir, "non_rigid_alignment_summary.log")
    already_processed = [o for o in outcomes if o[1] == "ALREADY_PROCESSED"]
    successes = [o for o in outcomes if o[1] == "SUCCESS"]
    skipped = [o for o in outcomes if o[1] == "SKIPPED"]
    failed = [o for o in outcomes if o[1] == "FAILED"]

    print("\n" + "="*60)
    print("NON-RIGID ALIGNMENT REFINEMENT SUMMARY")
    print("="*60)
    print(f"Total valid pairs: {len(valid_pairs)}")
    print(f"Successfully processed: {len(successes)}")
    print(f"Already processed (skipped): {len(already_processed)}")
    print(f"Skipped (corrupted/unalignable): {len(skipped)}")
    print(f"Failed (unexpected errors): {len(failed)}")

    os.makedirs(args.out_dir, exist_ok=True)
    with open(summary_log_path, "w", encoding="utf-8") as f:
        f.write("=== NON-RIGID ALIGNMENT JOB SUMMARY ===\n")
        f.write(f"Total valid pairs: {len(valid_pairs)}\n")
        f.write(f"Successfully processed: {len(successes)}\n")
        f.write(f"Already processed: {len(already_processed)}\n")
        f.write(f"Skipped (corrupted/unalignable): {len(skipped)}\n")
        f.write(f"Failed (unexpected errors): {len(failed)}\n\n")

        if skipped:
            f.write("--- SKIPPED PAIRS ---\n")
            for pair_id, status, msg in skipped:
                f.write(f"[{pair_id}] {msg}\n")
            f.write("\n")

        if failed:
            f.write("--- FAILED PAIRS ---\n")
            for pair_id, status, msg in failed:
                f.write(f"[{pair_id}] {msg}\n")
            f.write("\n")

    print(f"\nDetailed summary saved to: {summary_log_path}")

if __name__ == "__main__":
    main()
