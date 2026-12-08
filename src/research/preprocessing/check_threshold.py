import os
import glob
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import cv2

def load_image(base_dir, stain, pair_id, patch_name):
    # Try direct path
    path = os.path.join(base_dir, stain, str(pair_id), str(patch_name))
    if not os.path.exists(path):
        # Fallback to searching the pair_id in a subfolder if flat structure isn't used
        return None
    img = cv2.imread(path)
    if img is not None:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return None

def main():
    parser = argparse.ArgumentParser(description="Visualize patches near the DAB threshold boundary.")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Root directory containing HE/, IHC/, and *_stats.csv")
    parser.add_argument("--threshold", type=float, default=0.05, help="The threshold to visually check (default 0.05)")
    parser.add_argument("--ratio_col", type=str, default="dab_positivity_ratio", help="Column to use for thresholding (e.g. dab_ratio_512_tissue)")
    parser.add_argument("--n_samples", type=int, default=10, help="Number of samples to show for each side of the boundary")
    parser.add_argument("--out_image", type=str, default="threshold_boundary.png", help="Output image path")
    args = parser.parse_args()
    
    print(f"Scanning {args.dataset_dir} for stats CSVs...")
    csv_files = glob.glob(os.path.join(args.dataset_dir, "**", "*_stats.csv"), recursive=True)
    if not csv_files:
        # Fallback to current dir or simple glob
        csv_files = glob.glob(os.path.join(args.dataset_dir, "*_stats.csv"))
        
    if not csv_files:
        print(f"No *_stats.csv found in {args.dataset_dir}")
        return
        
    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            # Ensure pair_id exists if missing
            if 'pair_id' not in df.columns:
                df['pair_id'] = os.path.basename(f).replace("_stats.csv", "")
            dfs.append(df)
        except Exception as e:
            print(f"Error reading {f}: {e}")
            
    if not dfs:
        return
        
    data = pd.concat(dfs, ignore_index=True)
    if args.ratio_col not in data.columns:
        print(f"Column '{args.ratio_col}' not found in the CSVs.")
        print(f"Available columns: {list(data.columns)}")
        return
        
    # Drop NaNs
    data = data.dropna(subset=[args.ratio_col]).copy()
    
    # Calculate distance to threshold
    data['distance'] = data[args.ratio_col] - args.threshold
    
    # Just below (distance <= 0, closest to 0) -> Ascending distance means larger negative, so we sort by distance DESCENDING
    below = data[data['distance'] <= 0].sort_values('distance', ascending=False).head(args.n_samples)
    
    # Just above (distance > 0, closest to 0) -> We sort by distance ASCENDING
    above = data[data['distance'] > 0].sort_values('distance', ascending=True).head(args.n_samples)
    
    print(f"Found {len(below)} patches below and {len(above)} patches above threshold {args.threshold}.")
    print("Generating contact sheet...")
    
    # Plotting
    fig, axes = plt.subplots(nrows=args.n_samples, ncols=4, figsize=(16, 4 * args.n_samples))
    # If n_samples is 1, axes is 1D, so make it 2D
    if args.n_samples == 1:
        axes = np.expand_dims(axes, 0)
        
    # Col 0: Below H&E, Col 1: Below IHC, Col 2: Above H&E, Col 3: Above IHC
    for i in range(args.n_samples):
        # --- BELOW ---
        if i < len(below):
            row = below.iloc[i]
            he_img = load_image(args.dataset_dir, "HE", row['pair_id'], row['patch_name'])
            ihc_img = load_image(args.dataset_dir, "IHC", row['pair_id'], row['patch_name'])
            
            if he_img is not None:
                axes[i, 0].imshow(he_img)
            axes[i, 0].set_title(f"Unstained (Below)\n{args.ratio_col}: {row[args.ratio_col]:.4f}\n{row['pair_id']} {row['patch_name']}")
            axes[i, 0].axis('off')
            
            if ihc_img is not None:
                axes[i, 1].imshow(ihc_img)
            axes[i, 1].set_title(f"IHC (Below)")
            axes[i, 1].axis('off')
        else:
            axes[i, 0].axis('off')
            axes[i, 1].axis('off')
            
        # --- ABOVE ---
        if i < len(above):
            row = above.iloc[i]
            he_img = load_image(args.dataset_dir, "HE", row['pair_id'], row['patch_name'])
            ihc_img = load_image(args.dataset_dir, "IHC", row['pair_id'], row['patch_name'])
            
            if he_img is not None:
                axes[i, 2].imshow(he_img)
            axes[i, 2].set_title(f"Stained (Above)\n{args.ratio_col}: {row[args.ratio_col]:.4f}\n{row['pair_id']} {row['patch_name']}")
            axes[i, 2].axis('off')
            
            if ihc_img is not None:
                axes[i, 3].imshow(ihc_img)
            axes[i, 3].set_title(f"IHC (Above)")
            axes[i, 3].axis('off')
        else:
            axes[i, 2].axis('off')
            axes[i, 3].axis('off')
            
    plt.tight_layout()
    plt.savefig(args.out_image, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Done! Saved boundary visualization to {args.out_image}")

if __name__ == "__main__":
    main()
