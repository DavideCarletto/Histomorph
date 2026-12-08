# Centralized model-generation adapters

The inference entry points in `scripts/eval/` exchange images with every
model through one contract:

- input: RGB NumPy `uint8`, shape `(B, H, W, 3)`;
- output: RGB NumPy `uint8`, same shape;
- model-specific normalization, device placement, precision, and checkpoint
  loading stay inside the adapter.

To integrate another model:

1. Add `src/research/estimate/generate/<model>_generate.py` with a loader and a
   batch generation function.
2. Register the model name in `setup_generator()` in this package's
   `__init__.py`.
3. Point a model-specific Slurm launcher at the shared `01_run_inference.py`,
   `02_full_eval.py`, and (when needed) the WSI entry points.

The common inference and metric scripts must not contain architecture-specific
tensor transformations. See `mccl_generate.py` and `histdist_generate.py` for
the two current adapter implementations.
