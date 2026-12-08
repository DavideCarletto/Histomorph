from .complete_dataset import HistologyCompletePatchDataset
import cv2
import torch
import os


class MCCLCompleteDataset(HistologyCompletePatchDataset):
    """
    MCCLCompleteDataset
    ===================
    Extends HistologyCompletePatchDataset for MCCL (Multi-Channel Contrastive Learning) pipelines
    deriving directly from CompleteDataset (HistologyCompletePatchDataset).

    In addition to HE and IHC, it loads the offline stain-deconvolved channels:
      - HE_E: Eosin channel of H&E (from proc_e_dir)
      - IHC_H: Hematoxylin channel of IHC (from proc_h_dir)
      - IHC_D: DAB channel of IHC (from proc_d_dir)

    MCCL uses the GigaPath tile encoder online and consumes its global feature
    vector. Training-time D4 augmentation is therefore applied synchronously to
    the paired images (and optional channel images) before GigaPath extraction;
    there is no precomputed spatial token grid to transform separately.
    """

    def __init__(
        self,
        root_dir: str,
        splits_config: str,
        proc_e_dir: str = None,
        proc_h_dir: str = None,
        proc_d_dir: str = None,
        split: str = "train",
        max_samples: int = None,
        augmentation: bool = False,
        **kwargs,
    ):
        """
        Args:
            root_dir: Root directory of the dataset.
            splits_config: Path to a YAML split configuration file (e.g. 'yaml_configs/splits/fold_0.yaml').
            proc_e_dir: Directory containing preprocessed Eosin channel images of H&E.
            proc_h_dir: Directory containing preprocessed Hematoxylin channel images of IHC.
            proc_d_dir: Directory containing preprocessed DAB channel images of IHC.
            split: Dataset split ('train', 'val', 'test', etc.).
            max_samples: Maximum number of samples to load (for debugging).
            augmentation: Enable synchronized D4 augmentation for training only.
        """
        super().__init__(
            root_dir=root_dir,
            splits_config=splits_config,
            split=split,
            max_samples=max_samples,
            **kwargs,
        )
        self.proc_e_dir = proc_e_dir
        self.proc_h_dir = proc_h_dir
        self.proc_d_dir = proc_d_dir
        self.augmentation = bool(augmentation) and split == "train"

        configured_dirs = [proc_e_dir, proc_h_dir, proc_d_dir]
        if any(path is not None for path in configured_dirs) and not all(
            path is not None for path in configured_dirs
        ):
            raise ValueError(
                "proc_e_dir, proc_h_dir, and proc_d_dir must either all be set "
                "or all be omitted."
            )
        self.use_precomputed_channels = all(path is not None for path in configured_dirs)

    @staticmethod
    def _apply_d4(tensor: torch.Tensor, transform_index: int) -> torch.Tensor:
        """Apply one of the eight square symmetries to a CHW tensor.

        Indices 0..3 are rotations by 0/90/180/270 degrees. Indices 4..7
        apply the same rotations followed by a horizontal reflection.
        """
        transform_index = int(transform_index)
        if not 0 <= transform_index < 8:
            raise ValueError("D4 transform index must be between 0 and 7")
        transformed = torch.rot90(
            tensor, k=transform_index % 4, dims=(-2, -1)
        )
        if transform_index >= 4:
            transformed = torch.flip(transformed, dims=(-1,))
        return transformed.contiguous()

    def _sample_d4_index(self) -> int:
        return int(torch.randint(0, 8, size=(1,)).item())

    def _resolve_proc_path(
        self, base_proc_dir: str, pair_id: str, filename: str, class_label: int
    ) -> str:
        """
        Resolves the offline pre-processed image file path across multiple possible
        directory layouts (new pair_id subfolder, old patient_category subfolder, or flat).
        """
        if base_proc_dir is None:
            return None

        # 1. New dataset style: proc_dir/pair_id/filename
        path1 = os.path.join(base_proc_dir, pair_id, filename)
        if os.path.exists(path1):
            return path1

        # 2. Old subfolder style: proc_dir/pair_id_stained/filename
        category = "stained" if class_label == 1 else "unstained"
        path2 = os.path.join(base_proc_dir, f"{pair_id}_{category}", filename)
        if os.path.exists(path2):
            return path2

        # 3. Flat style: proc_dir/filename
        path3 = os.path.join(base_proc_dir, filename)
        if os.path.exists(path3):
            return path3

        # Default fallback to primary path1
        return path1

    def __getitem__(self, idx: int) -> dict:
        item = super().__getitem__(idx)

        # MCCL's generator and differentiable HED transform expect GAN-normalized
        # tensors. CompleteDataset deliberately returns [0, 1], so normalize here.
        item["HE"] = item["HE"] * 2.0 - 1.0
        item["IHC"] = item["IHC"] * 2.0 - 1.0

        # Offline stain-channel caches are an optimization, not a requirement.
        # When absent, MCCLTrainer extracts H/E/D channels from the augmented
        # HE/IHC tensors on the fly.
        if self.use_precomputed_channels:
            he_path = item["he_path"]
            class_label = item["label"]
            pair_id = item["pair_id"]
            filename = os.path.basename(he_path)

            he_e_path = self._resolve_proc_path(self.proc_e_dir, pair_id, filename, class_label)
            ihc_h_path = self._resolve_proc_path(self.proc_h_dir, pair_id, filename, class_label)
            ihc_d_path = self._resolve_proc_path(self.proc_d_dir, pair_id, filename, class_label)

            he_e_img = cv2.imread(he_e_path)
            ihc_h_img = cv2.imread(ihc_h_path)
            ihc_d_img = cv2.imread(ihc_d_path)

            if any(img is None for img in [he_e_img, ihc_h_img, ihc_d_img]):
                raise IOError(
                    f"Failed to read one or more MCCL channels for patch {filename} in pair {pair_id}."
                )

            he_e_img = cv2.cvtColor(he_e_img, cv2.COLOR_BGR2RGB)
            ihc_h_img = cv2.cvtColor(ihc_h_img, cv2.COLOR_BGR2RGB)
            ihc_d_img = cv2.cvtColor(ihc_d_img, cv2.COLOR_BGR2RGB)

            item["HE_E"] = torch.from_numpy(he_e_img.transpose(2, 0, 1)).float() / 127.5 - 1.0
            item["IHC_H"] = torch.from_numpy(ihc_h_img.transpose(2, 0, 1)).float() / 127.5 - 1.0
            item["IHC_D"] = torch.from_numpy(ihc_d_img.transpose(2, 0, 1)).float() / 127.5 - 1.0
            item["he_e_path"] = he_e_path
            item["ihc_h_path"] = ihc_h_path
            item["ihc_d_path"] = ihc_d_path

        d4_index = self._sample_d4_index() if self.augmentation else 0
        if d4_index:
            for key in ("HE", "IHC", "HE_E", "IHC_H", "IHC_D"):
                if key in item:
                    item[key] = self._apply_d4(item[key], d4_index)
        item["augmentation_d4_index"] = d4_index

        return item
