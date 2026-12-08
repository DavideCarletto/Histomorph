import os
import glob
import argparse
import numpy as np
import pandas as pd
import tifffile
import zarr
import cv2
from skimage.color import rgb2hed
import concurrent.futures

def get_global_otsu_threshold(image_thumb, otsu_factor=1.0):
    """
    Computes a global tissue threshold using Otsu on a low-resolution thumbnail.
    """
    gray = cv2.cvtColor(image_thumb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return thresh_val * otsu_factor

def get_dab_positivity(image, tissue_mask=None, **kwargs):
    """
    Extracts DAB (brown) positivity using robust HSV color space thresholds.
    Returns both whole-patch and tissue-normalized ratios.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    
    # Brown in OpenCV HSV space (H: 0-179, S: 0-255, V: 0-255)
    # Hue: 0-30 covers red/orange/yellow (brown is dark orange).
    # We also include 170-179 because red wraps around in OpenCV.
    # Saturation: >40 to avoid grays/blacks/whites.
    # Value: <220 to avoid bright whites, >20 to avoid pure black artifacts.
    mask1 = cv2.inRange(hsv, np.array([0, 40, 20]), np.array([30, 255, 220]))
    mask2 = cv2.inRange(hsv, np.array([170, 40, 20]), np.array([179, 255, 220]))
    
    stained_pixels = (mask1 | mask2) > 0
    total_pixels = image.shape[0] * image.shape[1]
    
    dab_pixels_whole = np.sum(stained_pixels)
    dab_ratio_whole = dab_pixels_whole / total_pixels
    
    dab_ratio_tissue = float("nan")
    if tissue_mask is not None:
        tissue_pixels = np.sum(tissue_mask)
        if tissue_pixels > 0:
            dab_pixels_tissue = np.sum(stained_pixels & tissue_mask)
            dab_ratio_tissue = dab_pixels_tissue / tissue_pixels
            
    return {
        "dab_ratio_whole": dab_ratio_whole,
        "dab_ratio_tissue": dab_ratio_tissue
    }

def process_patch(y, x, img_a, img_b, read_patch_size, level_ds, args, pair_id, patch_out_dir_a, patch_out_dir_b):
    # Only load the patch from the lazy array
    patch_a = img_a[y:y+read_patch_size, x:x+read_patch_size]
    
    # Import the exact same logic used for inference
    import sys
    from pathlib import Path
    processor_path = Path(__file__).resolve().parent.parent.parent.parent
    if str(processor_path) not in sys.path:
        sys.path.insert(0, str(processor_path))
    from src.research.estimate.wsi_tile_processor import _is_background
    
    # 1 & 2. Variance & Saturation & White-space (Fat) filters
    # We pass threshold=0.70 (max 70% white pixels), which means it requires at least 30% tissue!
    is_bg = _is_background(
        patch_a, 
        threshold=0.70, 
        min_variance=args.min_variance, 
        min_sat=args.min_sat, 
        tissue_threshold=0.20 # 20% saturation required
    )
    if is_bg:
        return None

    # 2.5 Black/Ink Filter on HE
    # Ink and shadows are typically very dark. We use grayscale < 60.
    # If more than 2% of the patch is ink, discard it.
    gray_a = cv2.cvtColor(patch_a, cv2.COLOR_RGB2GRAY)
    if np.mean(gray_a < 60) > 0.02:
        return None

    # 3. Robust Tissue Mask (from wsi_tile_processor)
    # A pixel is considered background if it is very bright in all channels (R>215, G>215, B>215)
    # Therefore, tissue is everything else.
    is_bg_pixel = np.all(patch_a > 215, axis=-1)
    patch_mask = ~is_bg_pixel
    tissue_ratio = np.sum(patch_mask) / (read_patch_size * read_patch_size)
    
    if tissue_ratio > args.tissue_threshold:
        # Load second patch
        patch_b = img_b[y:y+read_patch_size, x:x+read_patch_size]
        
        # 4. Black/Ink Filter on IHC
        # Check if the IHC slide has ink that the HE didn't have
        gray_b = cv2.cvtColor(patch_b, cv2.COLOR_RGB2GRAY)
        if np.mean(gray_b < 60) > 0.02:
            return None
            
        # Calculate tissue mask for patch_b to ensure they overlap/match
        is_bg_pixel_b = np.all(patch_b > 215, axis=-1)
        patch_mask_b = ~is_bg_pixel_b

        # 4.5. Minimum tissue ratio filter on IHC (symmetric with HE filter).
        # An IHC patch that is mostly white/background is uninformative even if
        # the corresponding HE patch passes the tissue threshold — this is the
        # main cause of "all-white IHC" patches slipping through the IoU filter
        # when JPEG/compression artefacts prevent pixels from being exactly >215.
        ihc_tissue_ratio = np.sum(patch_mask_b) / (read_patch_size * read_patch_size)
        if ihc_tissue_ratio < args.tissue_threshold:
            return None
        
        # Compute Intersection over Union (IoU) of the tissues
        intersection = np.logical_and(patch_mask, patch_mask_b).sum()
        union = np.logical_or(patch_mask, patch_mask_b).sum()
        iou = intersection / union if union > 0 else 0
        
        # If the tissue is completely misaligned or folded, drop it
        if iou < 0.5:
            return None
        
        # Compute DAB positivity on the IHC image, using the shared intersection tissue mask
        dab_stats = get_dab_positivity(patch_b, tissue_mask=patch_mask)
        
        # Resize patches to the target output size only if needed
        out_size = args.out_size
        if read_patch_size != out_size:
            patch_a_out = cv2.resize(patch_a, (out_size, out_size))
            patch_b_out = cv2.resize(patch_b, (out_size, out_size))
        else:
            patch_a_out = patch_a
            patch_b_out = patch_b
            
        # Coordinates scaled back to level 0 context
        y0 = int(y * level_ds)
        x0 = int(x * level_ds)
        
        # Save patches (OpenCV expects BGR format)
        patch_name = f"{pair_id}_y{y0}_x{x0}.png"
        cv2.imwrite(os.path.join(patch_out_dir_a, patch_name), cv2.cvtColor(patch_a_out, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(patch_out_dir_b, patch_name), cv2.cvtColor(patch_b_out, cv2.COLOR_RGB2BGR))
        
        return {
            "pair_id": pair_id,
            "patch_name": patch_name,
            "x": x0,
            "y": y0,
            "tissue_ratio": tissue_ratio,
            "dab_ratio_512_whole": dab_stats["dab_ratio_whole"],
            "dab_ratio_512_tissue": dab_stats["dab_ratio_tissue"],
            "dab_positivity_ratio": dab_stats["dab_ratio_whole"] # Keep for retrocompatibility
        }
    return None

def process_registered_pair(pair_dir, args):
    pair_id = os.path.basename(pair_dir)
    print(f"[{pair_id}] Extracting patches...")
    
    files = glob.glob(os.path.join(pair_dir, "*.ome.tiff"))
    if len(files) != 2:
        print(f"[{pair_id}] Expected 2 ome.tiff files, found {len(files)}. Skipping.")
        return

    file_a = None
    file_b = None
    for f in files:
        if 'A.' in os.path.basename(f) or '__1A' in os.path.basename(f) or 'A' in os.path.basename(f).split('_')[-1]: 
            file_a = f
        elif 'B.' in os.path.basename(f) or '__1B' in os.path.basename(f) or 'B' in os.path.basename(f).split('_')[-1]:
            file_b = f
            
    # Fallback to generic sorting if naming conventions fail
    if not file_a or not file_b:
        files.sort()
        file_a, file_b = files[0], files[1]
        
    try:
        # Load registered OME-TIFF images lazily into memory via zarr
        with tifffile.TiffFile(file_a) as tif_a, tifffile.TiffFile(file_b) as tif_b:
            store_a = tif_a.aszarr()
            store_b = tif_b.aszarr()
            
            z_a = zarr.open(store_a, mode='r')
            z_b = zarr.open(store_b, mode='r')
            
            # Determine the appropriate pyramid level to read from based on patch_size and out_size
            ratio = args.patch_size / args.out_size
            read_level = '0'
            level_ds = 1.0
            
            if hasattr(z_a, 'keys') and ratio > 1.1:
                levels = sorted([k for k in z_a.keys() if k.isdigit()], key=int)
                for k in levels:
                    ds = z_a['0'].shape[0] / z_a[k].shape[0]
                    if abs(ds - ratio) < 0.2:
                        read_level = k
                        level_ds = ds
                        break
                        
            print(f"[{pair_id}] Reading from level {read_level} (downsample ~{level_ds:.2f}x)")
            
            img_a = z_a[read_level] if hasattr(z_a, 'keys') else z_a
            img_b = z_b[read_level] if hasattr(z_b, 'keys') else z_b
            
            # Extract a thumbnail to compute the global tissue mask
            downsample = 16.0 / level_ds # Relative to the read_level
            if hasattr(z_a, 'keys'):
                levels = sorted([k for k in z_a.keys() if k.isdigit()], key=int)
                if levels:
                    target_level = '0'
                    for k in levels:
                        if z_a[k].shape[0] * 16 <= z_a['0'].shape[0]:
                            target_level = k
                            break
                    thumb_a = z_a[target_level][:]
                    downsample = img_a.shape[0] / thumb_a.shape[0]
                else:
                    thumb_a = img_a[::int(downsample), ::int(downsample)]
            else:
                thumb_a = img_a[::int(downsample), ::int(downsample)]
                
            # Compute global mask using the robust >215 heuristic
            thumb_gray = np.dot(thumb_a[..., :3], [0.299, 0.587, 0.114])
            global_tissue_mask = thumb_gray < 215
            
            # Morphological closing to fill small gaps in the global mask
            from skimage import morphology
            global_tissue_mask = morphology.closing(global_tissue_mask, morphology.disk(3))
            
            # Aligned images should typically have identical dimensions,
            # but take the minimum dimensions to handle minor discrepancies
            min_h = min(img_a.shape[0], img_b.shape[0])
            min_w = min(img_a.shape[1], img_b.shape[1])
            
            read_patch_size = int(args.patch_size / level_ds)
            stride = read_patch_size # Stride equals patch_size for non-overlapping patches
            
            patch_out_dir_a = os.path.join(args.out_dir, "HE", pair_id)
            patch_out_dir_b = os.path.join(args.out_dir, "IHC", pair_id)
            os.makedirs(patch_out_dir_a, exist_ok=True)
            os.makedirs(patch_out_dir_b, exist_ok=True)
            
            records = []
            tasks = []
            
            for y in range(0, min_h - read_patch_size + 1, stride):
                for x in range(0, min_w - read_patch_size + 1, stride):
                    # Check global tissue mask to skip empty regions instantly
                    ty = int(y / downsample)
                    tx = int(x / downsample)
                    th = int(read_patch_size / downsample)
                    tw = int(read_patch_size / downsample)
                    
                    mask_crop = global_tissue_mask[ty:ty+th, tx:tx+tw]
                    if mask_crop.size > 0 and np.mean(mask_crop) > 0.05:
                        tasks.append((y, x))
                    
            # Process patches of the same image in parallel using multiple threads
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [
                    executor.submit(
                        process_patch, y, x, img_a, img_b, read_patch_size, level_ds, args, pair_id, patch_out_dir_a, patch_out_dir_b
                    ) for y, x in tasks
                ]
                
                for future in concurrent.futures.as_completed(futures):
                    res = future.result()
                    if res is not None:
                        records.append(res)
                        
            if records:
                df = pd.DataFrame(records)
                df.to_csv(os.path.join(args.out_dir, f"{pair_id}_stats.csv"), index=False)
                print(f"[{pair_id}] Extracted {len(records)} tissue patches.")
            else:
                print(f"[{pair_id}] No tissue patches found (threshold={args.tissue_threshold}).")
            
    except Exception as e:
        print(f"[{pair_id}] Extraction error: {e}")

def main():
    # Disable OpenCV internal multithreading to avoid conflicts with ThreadPoolExecutor
    cv2.setNumThreads(0)
    
    parser = argparse.ArgumentParser(description="Extract patches from Valis registered OME-TIFFs")
    parser.add_argument("--registered_dir", type=str, required=True, help="Directory containing Valis registered outputs")
    parser.add_argument("--out_dir", type=str, required=True, help="Destination directory for patches and CSVs")
    parser.add_argument("--patch_size", type=int, default=1024, help="Patch size and stride")
    parser.add_argument("--out_size", type=int, default=512, help="Output patch size saved to disk")
    parser.add_argument("--tissue_threshold", type=float, default=0.70, help="Minimum tissue percentage required to save a patch (0-1)")
    parser.add_argument("--min_variance", type=float, default=50.0, help="Minimum variance of the patch to filter out flat regions/fat/blur")
    parser.add_argument("--min_sat", type=float, default=20.0, help="Minimum saturation (0-255) to filter out gray artifacts")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel thread workers per image")
    args = parser.parse_args()

    pair_dirs = [os.path.join(args.registered_dir, d) for d in os.listdir(args.registered_dir) 
                 if os.path.isdir(os.path.join(args.registered_dir, d))]
                 
    os.makedirs(args.out_dir, exist_ok=True)
                 
    # Process the pairs sequentially, but extract patches for each pair in parallel using threads
    for d in pair_dirs:
        process_registered_pair(d, args)

if __name__ == "__main__":
    main()
