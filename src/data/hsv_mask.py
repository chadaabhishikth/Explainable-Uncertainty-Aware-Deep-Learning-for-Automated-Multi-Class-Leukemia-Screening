"""RGB-to-HSV leukocyte nuclear isolation for dual-stream leukemia screening."""

from __future__ import annotations

import cv2
import numpy as np


def extract_nuclear_mask(
    img_rgb: np.ndarray,
    hsv_lower: tuple[int, int, int] = (105, 45, 15),
    hsv_upper: tuple[int, int, int] = (160, 255, 225),
    blue_dom_margin: int = 8,
    kernel_size: int = 3,
) -> np.ndarray:
    """Return a binary uint8 mask (0 or 255) isolating blue-purple leukocyte nuclei."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array(hsv_lower, dtype=np.uint8), np.array(hsv_upper, dtype=np.uint8))

    # Enforce blue dominance over red to reject pink/reddish RBCs cleanly
    r_ch = img_rgb[:, :, 0].astype(np.int16)
    b_ch = img_rgb[:, :, 2].astype(np.int16)
    blue_dom = ((b_ch - r_ch) >= blue_dom_margin).astype(np.uint8) * 255
    mask = cv2.bitwise_and(mask, blue_dom)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def extract_nuclear_rgb(
    img_rgb: np.ndarray,
    hsv_lower: tuple[int, int, int] = (105, 45, 15),
    hsv_upper: tuple[int, int, int] = (160, 255, 225),
    blue_dom_margin: int = 8,
    kernel_size: int = 3,
) -> np.ndarray:
    """Return an RGB uint8 image keeping only isolated nuclei on a black background."""
    mask = extract_nuclear_mask(
        img_rgb,
        hsv_lower=hsv_lower,
        hsv_upper=hsv_upper,
        blue_dom_margin=blue_dom_margin,
        kernel_size=kernel_size,
    )
    return cv2.bitwise_and(img_rgb, img_rgb, mask=mask)
