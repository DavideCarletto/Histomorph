from .complete_dataset import HistologyCompletePatchDataset
import torch
import os


class HistDiSTCompleteDataset(HistologyCompletePatchDataset):
    """
    HistDiSTCompleteDataset
    =======================
    Dataset for HistDiST deriving directly from CompleteDataset (HistologyCompletePatchDataset).

    Loads precomputed Phikon semantic embeddings into 'phikon_embeds' if `sem_cache_dir` is provided.
    Precomputed embeddings are expected in `sem_cache_dir` with layout:
        <sem_cache_dir>/<pair_id>/<patch_basename>.pt
    """

    def __init__(
        self,
        root_dir: str,
        splits_config: str,
        split: str = "train",
        max_samples: int = None,
        sem_cache_dir: str = None,
        **kwargs,
    ):
        """
        Args:
            root_dir: Root directory of the dataset.
            splits_config: Path to a YAML split configuration file (e.g. 'yaml_configs/splits/fold_0.yaml').
            split: Dataset split ('train', 'val', 'test', etc.).
            max_samples: Maximum number of samples to load (for debugging).
            sem_cache_dir: Optional directory containing precomputed Phikon embeddings
                           organized as <sem_cache_dir>/<pair_id>/<patch_basename>.pt.
        """
        super().__init__(
            root_dir=root_dir,
            splits_config=splits_config,
            split=split,
            max_samples=max_samples,
            **kwargs,
        )
        self.sem_cache_dir = sem_cache_dir

    def __getitem__(self, idx: int) -> dict:
        item = super().__getitem__(idx)

        # Normalize HE and IHC from [0, 1] to [-1, 1] for Stable Diffusion VAE
        item["HE"] = item["HE"] * 2.0 - 1.0
        item["IHC"] = item["IHC"] * 2.0 - 1.0

        if self.sem_cache_dir is not None:
            he_path = item["he_path"]
            pair_id = item["pair_id"]
            patch_filename = os.path.basename(he_path)
            patch_stem = os.path.splitext(patch_filename)[0]

            cache_path = os.path.join(self.sem_cache_dir, pair_id, f"{patch_stem}.pt")
            if not os.path.exists(cache_path):
                alt1 = os.path.join(self.sem_cache_dir, pair_id, f"{patch_filename}.pt")
                alt2 = os.path.join(self.sem_cache_dir, f"{patch_stem}.pt")
                if os.path.exists(alt1):
                    cache_path = alt1
                elif os.path.exists(alt2):
                    cache_path = alt2
                else:
                    raise FileNotFoundError(
                        f"Precomputed Phikon embedding not found for {pair_id}/{patch_filename} in {self.sem_cache_dir}"
                    )

            phikon_embeds = torch.load(cache_path, weights_only=True)
            
            # Data Augmentation (Train only)
            if self.split == "train":
                import random
                
                # Random Horizontal Flip
                if random.random() > 0.5:
                    item["HE"] = torch.flip(item["HE"], dims=[2])
                    item["IHC"] = torch.flip(item["IHC"], dims=[2])
                    
                    # Phikon embeds: [197, 768] -> CLS + 14x14 grid
                    cls_token = phikon_embeds[0:1]
                    grid = phikon_embeds[1:].view(14, 14, -1)
                    grid = torch.flip(grid, dims=[1])
                    phikon_embeds = torch.cat([cls_token, grid.view(196, -1)], dim=0)

                # Random Vertical Flip
                if random.random() > 0.5:
                    item["HE"] = torch.flip(item["HE"], dims=[1])
                    item["IHC"] = torch.flip(item["IHC"], dims=[1])
                    
                    cls_token = phikon_embeds[0:1]
                    grid = phikon_embeds[1:].view(14, 14, -1)
                    grid = torch.flip(grid, dims=[0])
                    phikon_embeds = torch.cat([cls_token, grid.view(196, -1)], dim=0)
            
            item["phikon_embeds"] = phikon_embeds

        return item
