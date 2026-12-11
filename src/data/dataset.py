"""Dual-stream PyTorch Dataset (Full Stain-Normalized Smear + HSV Nuclear Mask)."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image, ImageDraw, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data.hsv_mask import extract_nuclear_rgb
from src.data.stain_norm import ReinhardNormalizer

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def pad_to_square(img: Image.Image) -> Image.Image:
    """Zero-pad the shorter side symmetrically to preserve aspect ratio."""
    w, h = img.size
    if w == h:
        return img
    max_side = max(w, h)
    pad_left = (max_side - w) // 2
    pad_top = (max_side - h) // 2
    pad_right = max_side - w - pad_left
    pad_bottom = max_side - h - pad_top
    return ImageOps.expand(img, border=(pad_left, pad_top, pad_right, pad_bottom), fill=(0, 0, 0))


def fit_default_normalizer(df: pd.DataFrame, repo_root: Path, image_size: int) -> ReinhardNormalizer:
    """Fit Reinhard normalizer on the first Normal & Reactive slide (before padding)."""
    normal_rows = df[df["class_name"] == "Normal & Reactive"]
    ref_rel = normal_rows.iloc[0]["filepath"] if not normal_rows.empty else df.iloc[0]["filepath"]
    with Image.open(repo_root / ref_rel) as im:
        im_rgb = im.convert("RGB").resize((image_size, int(image_size * 0.75)), Image.BILINEAR)
        return ReinhardNormalizer().fit(np.asarray(im_rgb, dtype=np.uint8))


class LeukemiaDualStreamDataset(Dataset):
    """Loads 448x448 stain-normalized full smear and HSV-isolated nuclear RGB tensors."""

    def __init__(
        self,
        df: pd.DataFrame,
        repo_root: Path,
        normalizer: ReinhardNormalizer,
        image_size: int = 448,
        is_train: bool = True,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.repo_root = repo_root
        self.normalizer = normalizer
        self.image_size = image_size
        self.is_train = is_train
        self.to_tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.df)

    def _preprocess_pair(self, img_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        # Normalize stain on the unpadded image so black borders don't skew LAB stats
        norm_raw = self.normalizer.transform(np.asarray(rgb, dtype=np.uint8))
        norm_pil = pad_to_square(Image.fromarray(norm_raw)).resize(
            (self.image_size, self.image_size), Image.BILINEAR
        )
        orig_pil = pad_to_square(rgb).resize((self.image_size, self.image_size), Image.BILINEAR)
        orig_np = np.asarray(orig_pil, dtype=np.uint8)
        norm_np = np.asarray(norm_pil, dtype=np.uint8)
        nuc_np = extract_nuclear_rgb(orig_np)
        return orig_np, norm_np, nuc_np

    def _sync_augment(self, smear: np.ndarray, nuclear: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if random.random() < 0.5:
            smear = np.ascontiguousarray(np.fliplr(smear))
            nuclear = np.ascontiguousarray(np.fliplr(nuclear))
        if random.random() < 0.5:
            smear = np.ascontiguousarray(np.flipud(smear))
            nuclear = np.ascontiguousarray(np.flipud(nuclear))
        k = random.randint(0, 3)
        if k:
            smear = np.ascontiguousarray(np.rot90(smear, k))
            nuclear = np.ascontiguousarray(np.rot90(nuclear, k))
        return smear, nuclear

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        _, norm_np, nuc_np = self._preprocess_pair(self.repo_root / row["filepath"])
        if self.is_train:
            norm_np, nuc_np = self._sync_augment(norm_np, nuc_np)
        smear_t = self.to_tensor(Image.fromarray(norm_np))
        nuc_t = self.to_tensor(Image.fromarray(nuc_np))
        label = torch.tensor(int(row["label"]), dtype=torch.long)
        return smear_t, nuc_t, label


def save_hsv_smoke_grid(
    df: pd.DataFrame,
    repo_root: Path,
    normalizer: ReinhardNormalizer,
    out_path: Path,
    image_size: int = 448,
    samples_per_class: int = 2,
) -> None:
    """Export Original | Stain-Normalized | HSV Nuclear Mask grid across all 5 classes."""
    thumb = 256
    rows_imgs: list[Image.Image] = []
    for cls_name in sorted(df["class_name"].unique()):
        cls_df = df[df["class_name"] == cls_name].head(samples_per_class)
        for _, row in cls_df.iterrows():
            with Image.open(repo_root / row["filepath"]) as im:
                rgb = im.convert("RGB")
            norm_raw = normalizer.transform(np.asarray(rgb, dtype=np.uint8))
            orig_np = np.asarray(
                pad_to_square(rgb).resize((image_size, image_size), Image.BILINEAR), dtype=np.uint8
            )
            norm_np = np.asarray(
                pad_to_square(Image.fromarray(norm_raw)).resize((image_size, image_size), Image.BILINEAR),
                dtype=np.uint8,
            )
            nuc_np = extract_nuclear_rgb(orig_np)

            strip = Image.new("RGB", (thumb * 3, thumb + 24), (20, 20, 20))
            draw = ImageDraw.Draw(strip)
            draw.text((8, 4), f"{cls_name} | Original | Reinhard | HSV Mask", fill=(235, 235, 235))
            for col_idx, arr in enumerate((orig_np, norm_np, nuc_np)):
                tile = Image.fromarray(arr).resize((thumb, thumb), Image.BILINEAR)
                strip.paste(tile, (col_idx * thumb, 24))
            rows_imgs.append(strip)

    grid = Image.new("RGB", (thumb * 3, len(rows_imgs) * (thumb + 24)), (15, 15, 15))
    for i, r_img in enumerate(rows_imgs):
        grid.paste(r_img, (0, i * (thumb + 24)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path)


def run_smoke_test(config_path: Path) -> None:
    """Verify DataLoader tensor shapes on CPU and export 5-class HSV visual grid."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    repo_root = config_path.resolve().parent.parent
    df = pd.read_csv(repo_root / cfg["paths"]["splits_csv"])
    image_size = int(cfg["data"]["image_size"])
    normalizer = fit_default_normalizer(df, repo_root, image_size)

    train_df = df[df["fold"] != 0]
    val_df = df[df["fold"] == 0]
    train_ds = LeukemiaDualStreamDataset(train_df, repo_root, normalizer, image_size=image_size, is_train=True)
    val_ds = LeukemiaDualStreamDataset(val_df, repo_root, normalizer, image_size=image_size, is_train=False)

    loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=0)
    smear_b, nuc_b, labels_b = next(iter(loader))
    print(f"Train samples: {len(train_ds)} | Val samples (Fold 0): {len(val_ds)}")
    print(f"Smear batch shape: {tuple(smear_b.shape)}, dtype={smear_b.dtype}")
    print(f"Nuclear batch shape: {tuple(nuc_b.shape)}, dtype={nuc_b.dtype}")
    print(f"Labels batch shape: {tuple(labels_b.shape)}, values={labels_b.tolist()}")

    grid_path = repo_root / "outputs" / "smoke_test_hsv_grid.png"
    save_hsv_smoke_grid(df, repo_root, normalizer, grid_path, image_size=image_size)
    print(f"Saved 5-class visual check grid to: {grid_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run local CPU smoke test for LeukemiaDualStreamDataset.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()
    run_smoke_test(args.config)
