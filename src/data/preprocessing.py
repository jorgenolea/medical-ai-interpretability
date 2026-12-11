"""Image and mask preprocessing following PROTOCOL.md Section 4 and Section 8."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


@dataclass(frozen=True)
class PreprocessingConfig:
    """Parameters for MRI image and Figshare mask preprocessing."""

    image_size: int = 224
    resize_policy: str = "pad"
    bilateral_d: int = 2
    bilateral_sigma_color: float = 50.0
    bilateral_sigma_space: float = 50.0
    colormap: str = "BONE"
    divide_by: float = 255.0
    mean: float = 0.5
    std: float = 0.5

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> PreprocessingConfig:
        """Build a PreprocessingConfig from the `preprocessing` section of `configs/data.yaml`."""
        bf = cfg["bilateral_filter"]
        norm = cfg["normalization"]
        return cls(
            image_size=int(cfg["image_size"]),
            resize_policy=str(cfg["resize_policy"]),
            bilateral_d=int(bf["d"]),
            bilateral_sigma_color=float(bf["sigma_color"]),
            bilateral_sigma_space=float(bf["sigma_space"]),
            colormap=str(cfg["colormap"]),
            divide_by=float(norm["divide_by"]),
            mean=float(norm["mean"]),
            std=float(norm["std"]),
        )


def load_preprocessing_config(config_path: Path | str) -> PreprocessingConfig:
    """Load preprocessing configuration from a YAML file."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return PreprocessingConfig.from_dict(raw["preprocessing"])


def pad_to_square(array: np.ndarray, pad_value: int | float = 0) -> np.ndarray:
    """Pad a 2D (H, W) or 3D (H, W, C) array to a square with centered padding.

    Args:
        array: Input array of shape `(H, W)` or `(H, W, C)`.
        pad_value: Constant value used for padding (0 for black RGB or zero mask).

    Returns:
        Square array of shape `(S, S)` or `(S, S, C)` where `S = max(H, W)`.
    """
    if array.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D array, got shape {array.shape}")

    h, w = array.shape[:2]
    if h == w:
        return array.copy()

    side = max(h, w)
    pad_top = (side - h) // 2
    pad_bottom = side - h - pad_top
    pad_left = (side - w) // 2
    pad_right = side - w - pad_left

    pad_width = ((pad_top, pad_bottom), (pad_left, pad_right))
    if array.ndim == 3:
        pad_width = (*pad_width, (0, 0))

    return np.pad(array, pad_width, mode="constant", constant_values=pad_value)


def preprocess_gray_image(gray: np.ndarray, config: PreprocessingConfig) -> np.ndarray:
    """Apply PROTOCOL.md Section 4 preprocessing to a 2D uint8 grayscale image.

    Steps:
    1. Bilateral filter (`d`, `sigmaColor`, `sigmaSpace`).
    2. Apply `COLORMAP_BONE` and convert BGR to RGB.
    3. Pad non-square images to square with centered zero RGB (black) padding.
    4. Resize to `(image_size, image_size)` using bilinear interpolation.
    5. Divide by 255 to get `[0, 1]`, then normalise with `mean` and `std`.

    Args:
        gray: 2D `uint8` grayscale image of shape `(H, W)`.
        config: Preprocessing configuration.

    Returns:
        Normalised `float32` RGB image of shape `(image_size, image_size, 3)`.
    """
    if gray.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {gray.shape}")
    if gray.dtype != np.uint8:
        raise ValueError(f"Expected uint8 grayscale image, got dtype {gray.dtype}")
    if config.colormap.upper() != "BONE":
        raise ValueError(f"Unsupported colormap: {config.colormap}")

    filtered = cv2.bilateralFilter(
        gray,
        d=config.bilateral_d,
        sigmaColor=config.bilateral_sigma_color,
        sigmaSpace=config.bilateral_sigma_space,
    )
    colored_bgr = cv2.applyColorMap(filtered, cv2.COLORMAP_BONE)
    rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    if config.resize_policy == "pad":
        rgb = pad_to_square(rgb, pad_value=0)
    elif config.resize_policy != "stretch":
        raise ValueError(f"Unsupported resize_policy: {config.resize_policy}")

    resized = cv2.resize(
        rgb,
        (config.image_size, config.image_size),
        interpolation=cv2.INTER_LINEAR,
    )
    scaled = resized.astype(np.float32) / np.float32(config.divide_by)
    normalised = (scaled - np.float32(config.mean)) / np.float32(config.std)
    return normalised


def load_and_preprocess_image(path: Path | str, config: PreprocessingConfig) -> np.ndarray:
    """Read an image file as grayscale and apply PROTOCOL.md Section 4 preprocessing."""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read image at {path}")
    return preprocess_gray_image(gray, config)


def preprocess_figshare_mask(
    mask: np.ndarray,
    config: PreprocessingConfig,
    *,
    transpose: bool = True,
    target_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    """Preprocess a binary Figshare tumor mask to align with the model's 224x224 frame.

    Steps:
    1. Optionally transpose (`mask.T`) to match Kaggle orientation (MATLAB/HDF5 axis order).
    2. If `target_hw` (the matched Kaggle image's `(H, W)`) is provided and differs from
       the mask shape, resize the mask to `target_hw` with nearest-neighbour interpolation
       so padding matches the Kaggle image's exact aspect ratio.
    3. Pad to square with centered zero padding (if `resize_policy == "pad"`).
    4. Resize to `(image_size, image_size)` with nearest-neighbour interpolation.

    Args:
        mask: 2D binary/numeric tumor mask.
        config: Preprocessing configuration.
        transpose: Whether to transpose the raw MATLAB/HDF5 mask.
        target_hw: Optional `(H, W)` of the matched Kaggle image.

    Returns:
        Binary `uint8` mask of shape `(image_size, image_size)` with values in `{0, 1}`.
    """
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask.shape}")

    binary = (mask > 0).astype(np.uint8)
    if transpose:
        binary = binary.T

    if target_hw is not None and binary.shape != target_hw:
        target_h, target_w = target_hw
        binary = cv2.resize(binary, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

    if config.resize_policy == "pad":
        binary = pad_to_square(binary, pad_value=0)
    elif config.resize_policy != "stretch":
        raise ValueError(f"Unsupported resize_policy: {config.resize_policy}")

    resized = cv2.resize(
        binary,
        (config.image_size, config.image_size),
        interpolation=cv2.INTER_NEAREST,
    )
    return (resized > 0).astype(np.uint8)
