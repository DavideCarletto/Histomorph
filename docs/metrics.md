# Evaluation Metrics

A central finding of HistoMorph is that a model can top almost every standard image-quality leaderboard and still produce virtual stains that fail in clinical practice. To make that gap concrete, the paper evaluates every architecture at two completely different scales: first on isolated `512x512` patches (matching standard computational pathology benchmarks), and then on reconstructed gigapixel Whole Slide Images against actual patient diagnoses.

This guide explains what each metric reported in [histomorph.pdf](histomorph.pdf) actually measures, how to read the numbers, and where the blind spots are.

## 1. Patch-Level Reconstruction Metrics

These six metrics appear in the first benchmark table of the paper (averaged across the four patient-level folds). They compare generated virtual IHC patches against real aligned CYP11B2 IHC patches.

### Pixel-Level Error: MAE, RMSE, and PSNR

The most direct way to compare two images is pixel by pixel.

- **MAE (Mean Absolute Error)** takes the average absolute difference between predicted and real RGB pixel values. Lower is better. Every error counts linearly, so MAE gives an intuitive sense of average color drift across a patch.
- **RMSE (Root Mean Square Error)** squares each pixel error before averaging and taking the square root. Lower is better. Because of the square, a few badly wrong pixels (such as a missed patch of dark brown DAB) hurt RMSE much more than MAE.
- **PSNR (Peak Signal-to-Noise Ratio)** expresses mean squared pixel error on a logarithmic decibel (dB) scale relative to the maximum pixel intensity. Higher is better.

These three scores are fast and universal, which makes them useful for comparing with prior literature. In histology, though, they have an obvious blind spot. Real H&E and IHC slides come from consecutive tissue sections, so even after non-rigid registration, individual cells are never aligned down to the exact pixel. On top of that, because most of an adrenal slide is unstained, a model can earn strong MAE, RMSE, and PSNR scores simply by predicting smooth, pale background tissue accurately while missing small functional zones.

### Local Structure: SSIM and SCM

Rather than comparing isolated pixels, structural metrics inspect small local neighborhoods across the image.

- **SSIM (Structural Similarity Index)** compares luminance, contrast, and local pattern correlation inside sliding windows, returning a score up to 1 (higher is better). Two patches with sharp, well-aligned tissue architecture score high even if slight pixel shifts occur.
- **SCM (Structural Correlation Metric)** goes one step further by isolating only the structural correlation term of SSIM on grayscale neighborhoods, completely ignoring shifts in overall brightness. That makes SCM handy for verifying that cell boundaries and gland architecture survived translation even if the virtual stain came out slightly darker or lighter than the real slide.

### Distributional Realism: FID

Unlike the five paired metrics above, **FID (Fréchet Inception Distance)** never compares a single predicted tile against its specific ground-truth partner. Instead, it passes the entire set of real IHC patches and the entire set of generated IHC patches through a pretrained Inception network, summarizes each collection as a feature distribution, and measures the distance between the two. Lower is better.

A low FID tells you that generated tiles look statistically believable as histology images. It does not guarantee that brown CYP11B2 staining was placed in the right biological location on a given patch.

### Why Patch Scores Alone Mislead

In our 4-fold evaluation, SwinStainNet outperformed the other models on almost every patch-level metric (PSNR, SSIM, SCM, MAE, RMSE). Yet once its tiles were stitched into full slides, diffuse brown hallucinations across non-functional cortex ruined lesion boundaries (see the full-slide visual comparison in [Benchmarked Architectures](models.md#what-happens-when-tiles-meet-the-whole-slide)). Patch metrics reward local texture and average color fidelity; they cannot see whether sparse diagnostic structures hold together across thousands of tiles.

## 2. Whole-Slide Clinical Evaluation

To test true diagnostic utility, we reconstruct the entire virtual IHC slide, isolate brown DAB-positive nodules through HED color deconvolution and morphological filtering (see [Clinical Context and End-to-End Pipeline](pipeline.md)), and compare the resulting measurements directly against ground-truth clinical pathology records across the 20 patients with clinical metadata.

Because the four models paint DAB at very different color intensities, extraction thresholds were tuned per architecture to maximize Pearson correlation, giving each model its best shot at the slide level.

### Clinical Targets

The clinical table evaluates three endpoints per patient:

1. **Primary Nodule Diameter (mm)**: the maximum Feret diameter (longest straight-line span across the lesion boundary) of the largest detected functional nodule.
2. **Secondary Nodule Diameter (mm)**: the maximum Feret diameter of the second largest functional nodule.
3. **Diagnostic B2Ratio (dimensionless)**: the ratio between primary and secondary diameters (`d_nodule1 / d_nodule2`), which clinicians use to tell a single dominant aldosterone-producing nodule apart from multi-nodular disease. Only 10 of the 20 patients have a reference B2Ratio, because the remaining 10 had no second functional nodule in their clinical diagnosis.

### Reading the Statistical Columns

Each target is summarized by six numbers that should be read together rather than in isolation.

- **Detected Patients (`N`)**: how many patients (out of 20 for primary nodules, or out of the subset with secondary nodules) actually yielded a detectable lesion from the model's virtual stain. This number is an important sanity check. When a model loses sub-centimeter secondary nodules to under-staining or background haze, `N` drops sharply, and any correlation computed on the few surviving cases quickly turns into statistical noise.
- **Pearson `r` (with p-value)**: measures linear correlation between predicted and real measurements, from -1 to +1. Values close to +1 with a low p-value (typically `< 0.05`) mean that larger real nodules tend to correspond to larger predicted nodules.
- **Spearman `ρ` (with p-value)**: measures monotonic rank correlation. Instead of checking exact proportionality, it asks a softer question: if you sort patients from smallest to largest nodule, does the model put them in roughly the same order? It is less sensitive to single extreme outliers than Pearson `r`.
- **Lin's CCC (Concordance Correlation Coefficient)**: the strictest agreement metric in the table (higher is better, up to +1). Both Pearson and Spearman can look respectable even if a model systematically overestimates every nodule by 50% or shifts all values by a constant offset. Lin's CCC penalizes both bias and scaling error, measuring how tightly predictions sit on the 45-degree identity line (`predicted = ground truth`).
- **Clinical MAE and RMSE**: the same error formulas used on patches, now expressed in meaningful physical units (millimeters for nodule diameters, dimensionless ratio units for B2Ratio). Lower is better.

### Putting the Numbers in Context

Reading all six columns together clarifies why virtual staining fell short clinically in our cohort. On primary nodule diameter, UNIStainNet was the only architecture to detect candidate nodules across all 20 patients and reach nominal statistical significance (`r = 0.48`, `p = 0.03`; `ρ = 0.53`, `p = 0.02`), pointing to some real spatial signal. Look one column further, however, and Lin's CCC sits at just `0.27`, with an MAE above `6.5 mm` on lesions that rarely exceed a few centimeters across.

On secondary nodules and the resulting B2Ratio, detection rates drop and correlations collapse into non-significant noise across all four models (`p > 0.19`, `CCC` around zero). Because clinical decision-making in Primary Aldosteronism hinges on distinguishing single dominant nodules from multi-nodular disease via the B2Ratio, losing secondary foci invalidates slide-level diagnostic use regardless of how clean the individual tiles look.

All full 4-fold tables, standard deviations, and qualitative WSI comparisons are available in [histomorph.pdf](histomorph.pdf).
