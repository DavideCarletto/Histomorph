## Patch-level metrics (paired patches)

### SSIM (Structural Similarity Index)
- What it measures: Perceptual similarity of local structure, luminance, and contrast between GT and prediction.
- How used: Computed on RGB patches (and can be extended to other channels).
- Interpretation: Range is roughly 0 to 1. Higher is better. Values closer to 1 indicate the prediction preserves local structure and contrast.

### MAE / RMSE
- What it measures: Average absolute (MAE) or squared (RMSE) pixel error.
- How used: Computed on RGB patches. RMSE penalizes larger errors more than MAE.
- Interpretation: Lower is better. Use RMSE when you want large mistakes to weigh more; use MAE for more robust average error.

### PSNR (Peak Signal-to-Noise Ratio)
- What it measures: Signal fidelity in dB relative to pixel error.
- How used: Computed on RGB patches.
- Interpretation: Higher is better. Useful for comparing global pixel fidelity, but less aligned to perceptual quality than SSIM.

### Pearson correlation (RGB)
- What it measures: Linear correlation between GT and prediction intensities (flattened RGB).
- How used: Computed on full RGB values.
- Interpretation: Range is -1 to 1. Higher is better. Values near 1 indicate strong linear agreement in intensity patterns.

### Pearson correlation (DAB)
- What it measures: Linear correlation between GT and prediction on the DAB channel derived from HED.
- How used: Convert RGB to HED, then compute Pearson on the DAB channel.
- Interpretation: Higher is better. Indicates how well the predicted protein expression signal aligns with GT, which is critical for IHC validity.

### DAB mean intensity and positive area ratio
- What it measures: Global DAB intensity and fraction of pixels classified as DAB-positive.
- How used: Use HED conversion, threshold DAB via Otsu (or fixed) and compute mean and positive ratio.
- Interpretation: Agreement between GT and prediction suggests consistent overall staining intensity and positive area extent.


## Region-level metrics (reconstructed WSIs)

### Dice and IoU (mask overlap)
- What they measure: Overlap between predicted and GT DAB masks.
- How used: Compute binary masks from HED-DAB and a fixed validation-calibrated threshold. Primary Dice/IoU use exact masks on shared observed tissue; boundary F1 separately handles localization tolerance.
- Interpretation: Range is 0 to 1. Higher is better. Dice is more sensitive to small structures; IoU is more conservative.

### Boundary F1
- What it measures: Boundary alignment between predicted and GT masks within a tolerance distance.
- How used: Extract boundaries and compute precision/recall on boundary pixels.
- Interpretation: Range is 0 to 1. Higher is better. Captures contour accuracy, less sensitive to small interior errors.


### Nodule detection precision, recall, F1
- What it measures: Instance-level detection quality for DAB-positive nodules.
- How used: Connected components on DAB masks, then match by centroid distance and IoU threshold.
- Interpretation: Higher is better. F1 balances precision and recall. Low precision means many false nodules; low recall means missed nodules.

### Centroid error
- What it measures: Mean distance between matched nodule centroids.
- How used: Computed after matching predicted and GT nodules.
- Interpretation: Lower is better. Indicates localization accuracy when nodules are matched.

## Morphology metrics (per-nodule)

### Area
- What it measures: Size of each nodule.
- Interpretation: Agreement indicates correct extent of positive regions.

### Perimeter
- What it measures: Boundary length of a nodule.
- Interpretation: Agreement suggests accurate contour complexity.

### Eccentricity
- What it measures: Elongation of the region.
- Interpretation: Agreement indicates correct shape anisotropy.

### Solidity
- What it measures: Area relative to convex hull area.
- Interpretation: Lower solidity implies more irregular shape; agreement indicates shape fidelity.

### Circularity
- What it measures: Compactness using area and perimeter.
- Interpretation: Higher means more circular. Agreement indicates preserved shape compactness.

## Distribution-level metrics (image sets)

### FID / PathFID
- What they measure: Distance between real and generated image feature distributions.
- How used: FID uses ImageNet Inception features; PathFID uses a pathology encoder from `timm` such as UNI, GigaPath, or another histology foundation model.
- Implementation: FID-Inception runs by default unless `--no_fid` is set. PathFID is enabled only when `--pathfid_model` is provided, so the final pathology encoder is selected from the CLI rather than hardcoded.
- Interpretation: Lower is better. These are dataset-level metrics, not per-patch scores.

### Diversity ratio and effective rank
- What they measure: Whether generated images cover similar feature-space diversity as real images.
- How used: Compare average pairwise feature distance, covariance trace, and entropy-based effective rank between real and generated feature sets.
- Interpretation: Ratios close to 1 indicate similar diversity. Low generated diversity or low effective-rank ratio can indicate mode collapse.

### DAB coverage
- What it measures: Agreement between real and generated DAB statistic distributions.
- How used: Compare DAB mean, DAB standard deviation, DAB-positive mean, positive area ratio, and positive-region IOD using Wasserstein distance, Jensen-Shannon distance, mean absolute distribution error, and overlap between generated and GT 5-95% quantile ranges.
- Interpretation: Lower distances and high coverage indicate better coverage of clinically relevant staining intensity and extent.

## Summary guidance
- Use SSIM and MAE/RMSE for core pixel fidelity.
- Use DAB correlation and DAB area statistics to validate protein expression consistency.
- Use Dice/IoU and nodule F1 for region-level agreement and detection quality.
- Use boundary and centroid metrics to assess alignment sensitivity.
- Use FID/PathFID, diversity ratio, effective rank, and DAB coverage for distribution-level realism and mode-collapse checks.

## MCCL model-selection protocol

- Run selection evaluations on `SPLIT=val` and `best_checkpoint` only.
- Match training validation geometry: center-crop 1024 pixels, resize to 512, and transform GT identically.
- Calibrate one global fixed HED-DAB threshold from validation GT only. Reuse the same frozen threshold for every validation run and the final test evaluation.
- Aggregate patch metrics per case before averaging across cases, and use equal-case sampling/averaging for PathFID and DAB coverage, so cases with more patches do not dominate selection.
- Use the strict comparison script to rank runs across:
  - stained Pearson-DAB, higher is better
  - stained DAB-positive-area JS distance, lower is better
  - unstained DAB false-positive rate, lower is better
  - reconstructed-region Dice, higher is better
  - nodule F1, higher is better
  - stained PathFID, lower is better
- Inspect Pareto-optimal runs and guardrails before freezing a model. Use the held-out test split once after selection.



python src/evaluation/patch/patch_evaluate.py `
  --gt_dir "src/data/patched_CASI_CYP/CASE_001.__1/IHC" `
  --pred_dir "src/data/patched_CASI_CYP/CASE_001.__1/IHC" `
  --output_csv "outputs/patch_metrics.csv" `
  --summary_csv "outputs/patch_summary.csv" `
  --limit 20



  python src/evaluation/region/region_evaluate.py `
  --gt_root "src/data/patched_CASI_CYP" `
  --pred_root "src/data/patched_CASI_CYP" `
  --gt_subdir "IHC" `
  --pred_subdir "IHC" `
  --output_dir "outputs/region_eval" `
  --downsample 4 `
  --dilate_radius 1 `
  --boundary_tol 2 --max_distance 25 --iou_threshold 0.1  --case_ids "CASE_001.__1"


  python src/evaluation/plots/plot_results.py `
  --output_dir "outputs/plots" `
  --patch_csvs "outputs/patch_metrics.csv" `
  --region_csvs "outputs/region_eval/region_metrics.csv" `
  --morph_csv "outputs/region_eval/morphology_metrics.csv"


  python src/evaluation/distribution/distribution_evaluate.py `
  --gt_dir "src/data/patched_CASI_CYP/CASE_001.__1/IHC" `
  --pred_dir "outputs/model_predictions/CASE_001.__1/IHC" `
  --output_dir "outputs/distribution_eval" `
  --batch_size 16 `
  --pathfid_model "hf-hub:MahmoodLab/uni"

  # Alternative PathFID encoder if GigaPath access is available:
  # --pathfid_model "hf-hub:prov-gigapath/prov-gigapath"


  python src/evaluation/report/report.py `
  --output_path "outputs/eval_report.md" `
  --patch_summary "outputs/patch_summary.csv" `
  --region_summary "outputs/region_eval/region_summary.csv" `
  --morph_summary "outputs/region_eval/morphology_summary.csv"
