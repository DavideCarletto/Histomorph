# Clinical Context and End-to-End Pipeline

Most virtual staining papers stop at small image crops. HistoMorph was built around a different question: if you take a generative model that looks good on isolated tiles and actually run it across an entire gigapixel biopsy, is the resulting slide usable for a real clinical measurement?

To answer that, it helps to understand both the medical problem behind the project and the steps required to go from raw scanner files to a single diagnostic ratio.

## Why CYP11B2 Staining Matters

Primary Aldosteronism (PA) is the most common cause of secondary hypertension. In patients with PA, part of the adrenal gland produces too much aldosterone. Deciding how to treat a patient, whether through surgery or lifelong medication, depends on finding where that excess hormone is coming from: a single dominant functional nodule behaves very differently from multiple smaller active foci scattered through the cortex.

In pathology labs, routine tissue inspection starts with **H&E** (Hematoxylin and Eosin). H&E is fast, inexpensive, and available everywhere, staining cell nuclei purple and cytoplasm pink so pathologists can read tissue architecture. What H&E cannot directly show is molecular activity. To locate aldosterone-producing tissue, clinicians rely on **CYP11B2 immunohistochemistry (IHC)**, which binds specifically to the enzyme responsible for aldosterone synthesis and marks active regions with a brown **DAB** (Diaminobenzidine) stain.

The catch is practical. CYP11B2 IHC is expensive, technically finicky, slower to run, and consumes additional slices of biopsy tissue. Virtual staining tries to shortcut this step by training deep learning models to infer the brown DAB signal directly from morphological cues already present in routine H&E slides.

## Cohort and Patient-Level Splits

The study uses a private clinical cohort of **22 adrenalectomy patients** totaling **98 Whole Slide Images (WSIs)**, paired with ground-truth clinical diagnoses.

Because each patient contributes a different number of slides, splitting data by patch or by slide would leak patient-specific tissue appearance into the test set. Instead, we used **4-fold cross-validation strictly at the patient level**: every slide belonging to a given patient stays in the same fold, with a small validation subset carved out of each training fold for early stopping.

## End-to-End Workflow

![HistoMorph End-to-End Pipeline](../assets/examples/pipeline_overview.svg)

Moving from raw clinical slides to macroscopic biomarkers happens in four stages.

### 1. Consecutive-Slide Registration and Patching

H&E and CYP11B2 IHC stains cannot be applied to the exact same physical slice of tissue. They are cut from consecutive sections a few microns apart, which means the two scanned slides are shifted, rotated, and slightly warped relative to one another.

To establish pixel-level correspondence, paired slides go through a two-stage registration pipeline built on **VALIS**: rigid alignment first to fix bulk translation and rotation, followed by non-rigid warping to compensate for local tissue deformation. Two individual slides (from two different patients who kept their other slides in the cohort) had almost no overlapping tissue and diverged during non-rigid alignment. Both were excluded upstream after an automated check confirmed negligible DAB signal (below 0.02% of tissue pixels).

![H&E and IHC registration before and after VALIS](../assets/examples/wsi_alignment_comparison.png)

*Color overlay of a consecutive H&E and IHC slide pair before registration (left) and after VALIS rigid plus non-rigid alignment (right), where overlapping tissue contours converge before tiling.*

Once aligned, slides are tiled into non-overlapping **512x512 patches** at Level 1 magnification (`0.44 µm/px`). Because CYP11B2 positivity is very sparse across an entire adrenal slide, naive random sampling would feed models almost exclusively unstained tissue. During training data preparation, each IHC patch is labeled as DAB-positive or negative using HSV thresholding on the brown signal (`H` in `[0, 30] U [170, 179]`, `S > 40`, `V` in `[20, 220]`). Patches where DAB-positive pixels exceed **2% of the tissue area** (a cutoff chosen by visual inspection around candidate margins) are marked as stained, allowing all architectures to train on balanced 50/50 stained and unstained batches.

Each preprocessing stage writes a predictable directory layout consumed by the next step (using generic `CASE001` placeholders):

```text
data/
├── raw_wsi/
│   ├── CASE001__1A.ADR.H&E.ndpi
│   └── CASE001__1B.ADR.CYP11B2.ndpi
├── aligned/registered/CASE001__1/
│   ├── CASE001__1A.ADR.H&E.ome.tiff
│   └── CASE001__1B.ADR.CYP11B2.ome.tiff
└── patched/
    ├── HE/CASE001__1/CASE001__1_y0_x0.png
    ├── IHC/CASE001__1/CASE001__1_y0_x0.png
    └── CASE001__1_stats.csv
```

The `*_stats.csv` files store per-patch tissue coverage and DAB positivity ratios, while fold definitions (`yaml_configs/splits/fold_<i>.yaml`) list `pair_id` entries (`CASE001__1`, `CASE002__1`, and so on) under `train`, `val`, and `test`.

### 2. Model Training

Four generative architectures representing distinct paradigms (GANs with foundation-model supervision, deterministic dual-branch networks, and latent diffusion) are trained independently on each of the four folds to map H&E tiles into virtual CYP11B2 IHC tiles. See [Benchmarked Architectures](models.md) for how they compare conceptually, and [histomorph.pdf](histomorph.pdf) for training equations and schedules.

### 3. Streaming Whole-Slide Synthesis

A single adrenal WSI at `0.44 µm/px` can reach gigapixel dimensions and cannot fit into GPU or system RAM as an uncompressed tensor. Our inference framework processes slides sequentially in a streaming pass:

1. **Tissue filtering**: blank background regions are skipped before reaching the model.
2. **Tile inference**: valid tissue regions are cropped into `512x512` tiles and translated in batches on GPU.
3. **Disk-backed assembly**: predicted tiles are written straight to a memory-mapped array on disk (`tifffile` and `memmap`) rather than held in RAM.
4. **Pyramid reconstruction**: `pyvips` (`libvips`) builds the upper multi-resolution pyramid levels and exports a standard `.ome.tiff` virtual IHC slide.

To make this streaming pattern reusable outside HistoMorph, the standalone engine was generalized and released as [`wsi-tile-processor`](https://github.com/FedeCarollo/wsi-tile-processor).

### 4. DAB Isolation, Nodule Extraction, and B2Ratio

With a full virtual IHC slide assembled, the final stage turns brown pixels into clinical measurements:

- **Color deconvolution**: RGB values are converted into HED space (Hematoxylin, Eosin, DAB) so the brown DAB channel can be isolated independently of purple nuclear staining.
- **Mask cleanup**: the DAB channel is binarized using a threshold calibrated per architecture (necessary because models differ sharply in staining intensity), then cleaned with morphological opening and closing using a disk of radius 2 to remove isolated specks and bridge tiny internal holes.
- **Nodule filtering**: connected components are extracted and filtered against two criteria to discard noise. A candidate functional nodule must have an area of at least **50,000 µm²** and pass an architecture-specific mean DAB intensity cutoff.
- **Clinical endpoints**: for every validated nodule, the pipeline computes its **maximum Feret diameter** (the longest straight-line span across the lesion). Ordering nodules by size yields the primary nodule diameter, the secondary nodule diameter, and the diagnostic **B2Ratio**:

  `B2Ratio = d_nodule1 / d_nodule2`

How these slide-level measurements are compared against clinical ground truth, and why they tell a very different story from standard tile metrics, is covered in [Evaluation Metrics](metrics.md).
