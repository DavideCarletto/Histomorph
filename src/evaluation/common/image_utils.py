import numpy as np


def ensure_float_rgb(image: np.ndarray) -> np.ndarray:
    """Convert an RGB array to float32 in [0, 1], clipping to valid range."""
    if image.dtype != np.float32 and image.dtype != np.float64:
        image = image.astype(np.float32)
    if image.max() > 1.0:
        image = image / 255.0
    return np.clip(image, 0.0, 1.0).astype(np.float32)
