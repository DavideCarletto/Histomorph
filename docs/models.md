# Benchmarked Architectures

Rather than optimizing a single network family, HistoMorph benchmarks four distinct generative paradigms under the exact same 4-fold patient-level split. All four draw on pathology foundation models pretrained with self-supervised learning on large histology datasets, so each generator gets a strong morphological prior before ever seeing our adrenal cohort.

Full mathematical formulations, loss weights, and training schedules are documented in the Appendix of [histomorph.pdf](histomorph.pdf). This page focuses on how the four approaches differ in spirit and what happened when their predictions were stitched back into full Whole Slide Images.

## At a Glance

| Model | Paradigm | Pathology Backbone | Main Design Idea | Dominant WSI Failure Mode |
| :--- | :--- | :--- | :--- | :--- |
| **MCCL** | Adversarial (GAN) | Prov-GigaPath | Differentiable stain separation with channel-level teacher supervision | Under-staining (faint or missed nodules) |
| **UNIStainNet** | Adversarial (GAN) | UNI (ViT-L/16) | SPADE-UNet modulated by dense spatial tokens and classifier-free guidance | Under-staining (weak colorimetric activation) |
| **SwinStainNet** | Deterministic dual-branch | CTransPath (Swin-Tiny) | Semantic transformer branch fused with a full-resolution U-Net | Diffuse DAB hallucinations across background cortex |
| **HistDiST** | Latent Diffusion | Phikon | Stable Diffusion v1.5 conditioned on pathology embeddings (DDIM sampling) | Diffuse DAB hallucinations across background cortex |

## The Four Models

### MCCL (Multi-Channel Correlation Learning)

![MCCL Architecture](../assets/architectures/mccl.svg)

MCCL builds on a CUT-style residual generator paired with a PatchGAN discriminator. What makes it specific to histology is how it handles stains during training: instead of treating IHC output as a generic RGB image, a differentiable color deconvolution layer separates Hematoxylin and DAB channels inside the training loop.

A frozen **Prov-GigaPath** tile encoder supervises those separated channels (channel-level knowledge distillation) while also aligning how output Hematoxylin and DAB relate back to the input Eosin channel. PatchNCE preserves spatial correspondence across encoder scales, and we added paired SSIM plus positive-weighted DAB reconstruction losses to discourage the generator from playing it safe with pale, unstained outputs. At inference time, the foundation encoder is dropped completely, leaving a single fast forward pass through the generator.

### UNIStainNet

![UNIStainNet Architecture](../assets/architectures/unistainnet.svg)

UNIStainNet takes a different approach to conditioning. Rather than summarizing an H&E patch into a single global vector, it runs a frozen **UNI** encoder over sub-crops to produce a dense `32x32x1024` spatial token grid, then injects those features at multiple scales of a U-Net decoder via SPADE normalization layers.

Because our task targets a single marker (CYP11B2) rather than a multi-stain panel, we simplified the conditioning to a 3-class token (unstained, stained, and a null class for dropout). During training, we paired the generator with a conditional multi-scale PatchGAN discriminator, DAB intensity supervision, and LPIPS. At inference time, enabling classifier-free guidance (`guidance_scale = 2.0`) nudges generation toward the DAB-positive class to counteract signal fade.

### SwinStainNet (SwinNet)

![SwinStainNet Architecture](../assets/architectures/swinstainnet.svg)

SwinStainNet is the only purely deterministic architecture in our benchmark: no discriminator, no adversarial game, and no iterative diffusion sampling. It splits translation across two parallel paths. One branch feeds a `224x224` view of the H&E tile into a pretrained **CTransPath** (Swin-Tiny) encoder to capture broader semantic patterns. The other branch runs a full-resolution `512x512` U-Net directly on the input pixels so fine nuclear and membrane edges stay sharp.

The two paths merge through multi-scale feature fusion and a gated residual output that produces both the RGB virtual IHC image and an auxiliary pixel-level DAB map, backed by a patch-level presence head. Training happens in two phases: Phase A locks in pure morphological reconstruction (Hematoxylin structure, edges, SSIM, and LPIPS) with no DAB loss at all, and Phase B unfreezes the deeper CTransPath stages to fine-tune brown DAB colorization while penalizing false positives.

### HistDiST

![HistDiST Architecture](../assets/architectures/histdist.svg)

HistDiST brings latent diffusion to virtual staining, adapting **Stable Diffusion v1.5** and conditioning it on **Phikon** pathology embeddings. Diffusion models avoid adversarial mode collapse and tend to generate crisp histology textures, though inference requires multiple denoising steps. To cut generation time in half, we bypassed full DDIM inversion and initialized inference with direct noise addition under a standard DDIM scheduler.

Training diffusion on heavily imbalanced CYP11B2 patches proved delicate. A single-stage schedule collapsed into faint or absent staining, so we moved to a composite velocity loss (`0.7 MSE + 0.3 MAE`) and a three-phase curriculum: base multi-task training first, then heavy translation fine-tuning with a strong penalty for missing stained tissue, followed by a gentler refinement stage to stabilize DAB coloration.

## What Happens When Tiles Meet the Whole Slide

Looking at isolated `512x512` patches, all four architectures produce convincing histological textures. Nuclei look crisp, stroma looks plausible, and the slides rarely show obvious generative artifacts at high zoom.

Once thousands of predicted tiles are assembled into a full adrenal WSI, however, the four models split neatly into **two distinct macroscopic failure modes**:

![Qualitative WSI comparison across all four models and folds](../assets/examples/wsi_qualitative_comparison.png)

*Qualitative whole-slide comparison across the four cross-validation folds. The left two columns show input H&E and real CYP11B2 IHC (focal brown DAB nodules), followed by full-slide reconstructions from each model.*

1. **Diffuse DAB hallucinations (SwinStainNet and HistDiST).** Both architectures tend to spray faint or patchy brown signal across large stretches of non-functional adrenal cortex. Locally, small pixel errors stay low (SwinStainNet actually wins nearly every patch-level score), yet at the whole-slide scale that background haze blurs real lesion borders and triggers spurious nodules.
2. **Under-staining and missed activation (MCCL and UNIStainNet).** Both adversarial models keep background tissue cleaner, but often struggle to reach strong enough DAB intensity inside genuine aldosterone-producing zones. Real nodules end up washed out or fragmented. UNIStainNet was the only model to achieve a statistically significant correlation on primary nodule diameter across all 20 patients, yet its absolute errors still remained far too large for clinical decisions.

Across every paradigm, the common bottleneck is structural. Translating one `512x512` tile in isolation strips away the macro-scale anatomy of the adrenal gland. Without wider spatial context, a model has a hard time telling a focal functional nodule apart from locally similar cortex cells.

For details on how these outcomes were quantified, see [Evaluation Metrics](metrics.md). For the preprocessing and WSI reconstruction workflow, see [Clinical Context and End-to-End Pipeline](pipeline.md).
