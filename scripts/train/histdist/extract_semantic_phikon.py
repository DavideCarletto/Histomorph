"""
extract_semantic_phikon.py

Precomputes Phikon (ViT-Base) embeddings for all H&E patches in the dataset directory.
Scans all images in <dataset_root>/HE/<pair_id>/<patch_name.png> and saves features to:
    <cache_dir>/<pair_id>/<patch_basename>.pt

Usage:
    python scripts/train/histdist/extract_semantic_phikon.py \
        --dataset_root /path/to/dataset \
        --cache_dir /path/to/phikon_cache \
        [--batch_size 128] \
        [--num_workers 8]
"""

import os
import argparse
import glob
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


class _RawHEDataset(torch.utils.data.Dataset):
    """Loads H&E images normalized to [0, 1]."""

    def __init__(self, samples_to_process):
        self.samples = samples_to_process  # list of tuples: (he_path, out_path)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        he_path, out_path = self.samples[i]
        he_img = cv2.imread(he_path)
        if he_img is None:
            raise IOError(f"Failed to read image: {he_path}")
        he_img = cv2.cvtColor(he_img, cv2.COLOR_BGR2RGB)
        he_tensor = torch.from_numpy(he_img.astype(np.float32).transpose(2, 0, 1)) / 255.0
        return he_tensor, out_path


def load_phikon_model(model_id: str, device: torch.device, dtype: torch.dtype):
    print(f"Loading Phikon model: {model_id} ...")
    from transformers import AutoModel, AutoImageProcessor

    hf_model_id = model_id
    if hf_model_id.startswith("hf-hub:"):
        hf_model_id = hf_model_id[len("hf-hub:") :]
    elif hf_model_id.startswith("hf_hub:"):
        hf_model_id = hf_model_id[len("hf_hub:") :]

    model = AutoModel.from_pretrained(hf_model_id)
    model.eval()
    model.requires_grad_(False)
    model = model.to(device=device, dtype=dtype)

    try:
        processor = AutoImageProcessor.from_pretrained(hf_model_id)
        mean_list = processor.image_mean
        std_list = processor.image_std
        input_size = processor.size.get("height", 224)
    except Exception:
        mean_list = [0.485, 0.456, 0.406]
        std_list = [0.229, 0.224, 0.225]
        input_size = 224

    mean = torch.tensor(mean_list, device=device, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor(std_list, device=device, dtype=dtype).view(1, 3, 1, 1)
    print(f"Phikon loaded. Input size: {input_size}")
    return model, mean, std, input_size


@torch.no_grad()
def extract_and_save(
    model,
    mean,
    std,
    input_size,
    dataloader,
    device: torch.device,
    dtype: torch.dtype,
    resume: bool = True,
):
    for he_batch, out_paths in tqdm(dataloader, desc="Phikon Ext"):
        B = he_batch.shape[0]
        he_batch = he_batch.to(device=device, dtype=dtype)  # [B, 3, H, W] in [0, 1]

        he_batch_resized = F.interpolate(
            he_batch,
            size=(input_size, input_size),
            mode="bicubic",
            antialias=True,
        )
        he_batch_norm = (he_batch_resized - mean) / std

        embeds = model(he_batch_norm).last_hidden_state

        for idx, out_path in enumerate(out_paths):
            if resume and os.path.exists(out_path):
                continue
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            torch.save(embeds[idx].cpu(), out_path)


def main():
    parser = argparse.ArgumentParser(
        description="Precompute Phikon features for all H&E patches in the dataset."
    )
    parser.add_argument("--dataset_root", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, default="phikon_cache")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "float16", "bfloat16"],
    )
    parser.add_argument("--phikon_model_id", type=str, default="hf-hub:owkin/phikon")
    parser.add_argument("--no_resume", action="store_true")
    args = parser.parse_args()

    he_root = os.path.join(args.dataset_root, "HE")
    if not os.path.exists(he_root):
        he_root = args.dataset_root

    print(f"Scanning for H&E images in: {he_root}")
    image_extensions = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff")
    all_he_paths = []
    for ext in image_extensions:
        all_he_paths.extend(glob.glob(os.path.join(he_root, "**", ext), recursive=True))

    all_he_paths = sorted(all_he_paths)
    print(f"Found {len(all_he_paths)} total H&E patch images.")

    if len(all_he_paths) == 0:
        print("❌ No images found. Exiting.")
        return

    samples_to_process = []
    for he_path in all_he_paths:
        pair_id = os.path.basename(os.path.dirname(he_path))
        patch_stem = os.path.splitext(os.path.basename(he_path))[0]
        out_dir = os.path.join(args.cache_dir, pair_id)
        out_path = os.path.join(out_dir, f"{patch_stem}.pt")

        if not args.no_resume and os.path.exists(out_path):
            continue

        samples_to_process.append((he_path, out_path))

    if len(samples_to_process) == 0:
        print(f"✅ All {len(all_he_paths)} patches already cached in '{args.cache_dir}'.")
        return

    print(f"Processing {len(samples_to_process)}/{len(all_he_paths)} patches...")

    device = torch.device(args.device)
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[args.dtype]

    model, mean, std, input_size = load_phikon_model(
        args.phikon_model_id, device, dtype
    )
    model = torch.compile(model, mode="reduce-overhead")

    raw_dataset = _RawHEDataset(samples_to_process)
    dataloader = torch.utils.data.DataLoader(
        raw_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(args.device != "cpu"),
    )

    extract_and_save(
        model=model,
        mean=mean,
        std=std,
        input_size=input_size,
        dataloader=dataloader,
        device=device,
        dtype=dtype,
        resume=not args.no_resume,
    )

    print(f"✅ Done! All features saved in '{args.cache_dir}'.")


if __name__ == "__main__":
    main()
