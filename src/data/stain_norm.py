"""Fast vectorized Reinhard stain normalization in CIE LAB color space."""

from __future__ import annotations

import cv2
import numpy as np


class ReinhardNormalizer:
    """Standardizes blood smear color distributions to a reference slide."""

    def __init__(
        self,
        target_mean: tuple[float, float, float] = (205.0, 134.0, 127.0),
        target_std: tuple[float, float, float] = (32.0, 10.0, 8.0),
    ) -> None:
        self.target_mean = np.asarray(target_mean, dtype=np.float32)
        self.target_std = np.asarray(target_std, dtype=np.float32)

    def fit(self, ref_rgb: np.ndarray) -> "ReinhardNormalizer":
        """Fit target LAB mean and std from a clean reference RGB uint8 image."""
        lab = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        self.target_mean = lab.mean(axis=(0, 1))
        self.target_std = np.maximum(lab.std(axis=(0, 1)), 1e-5)
        return self

    def transform(self, img_rgb: np.ndarray) -> np.ndarray:
        """Normalize an RGB uint8 image to match the fitted reference LAB stats."""
        lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        src_mean = lab.mean(axis=(0, 1))
        src_std = np.maximum(lab.std(axis=(0, 1)), 1e-5)

        norm_lab = (lab - src_mean) * (self.target_std / src_std) + self.target_mean
        norm_lab = np.clip(norm_lab, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(norm_lab, cv2.COLOR_LAB2RGB)
