"""Unit tests for PROTOCOL.md Section 4 image and Figshare mask preprocessing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.data.preprocessing import (
    PreprocessingConfig,
    load_and_preprocess_image,
    load_preprocessing_config,
    pad_to_square,
    preprocess_figshare_mask,
    preprocess_gray_image,
)

ROOT = Path(__file__).resolve().parents[1]


def test_load_preprocessing_config_matches_protocol() -> None:
    cfg = load_preprocessing_config(ROOT / "configs" / "data.yaml")
    assert cfg.image_size == 224
    assert cfg.resize_policy == "pad"
    assert cfg.bilateral_d == 2
    assert cfg.bilateral_sigma_color == 50.0
    assert cfg.bilateral_sigma_space == 50.0
    assert cfg.colormap == "BONE"
    assert cfg.divide_by == 255.0
    assert cfg.mean == 0.5
    assert cfg.std == 0.5


def test_pad_to_square_centers_non_square_rgb_with_zero_padding() -> None:
    img = np.full((10, 20, 3), 128, dtype=np.uint8)
    padded = pad_to_square(img, pad_value=0)
    assert padded.shape == (20, 20, 3)
    # Top 5 rows and bottom 5 rows should be zero RGB (black).
    assert np.all(padded[:5, :, :] == 0)
    assert np.all(padded[15:, :, :] == 0)
    assert np.all(padded[5:15, :, :] == 128)


def test_pad_to_square_preserves_square_array() -> None:
    arr = np.ones((16, 16), dtype=np.uint8)
    padded = pad_to_square(arr, pad_value=0)
    assert padded.shape == (16, 16)
    assert np.array_equal(padded, arr)


def test_preprocess_gray_image_output_shape_dtype_and_range() -> None:
    cfg = PreprocessingConfig()
    # Non-square synthetic grayscale image (tall).
    gray = np.full((250, 200), 255, dtype=np.uint8)
    out = preprocess_gray_image(gray, cfg)

    assert out.shape == (224, 224, 3)
    assert out.dtype == np.float32
    assert out.min() >= -1.0 - 1e-6
    assert out.max() <= 1.0 + 1e-6
    # Left and right padded borders should be black -> 0/255 -> (0 - 0.5) / 0.5 = -1.0.
    assert np.allclose(out[:, 0, :], -1.0)
    assert np.allclose(out[:, -1, :], -1.0)
    # Center (white -> 255 -> 1.0 -> +1.0) should be +1.0.
    assert np.allclose(out[112, 112, :], 1.0)


def test_load_and_preprocess_image_from_disk(tmp_path: Path) -> None:
    cfg = PreprocessingConfig()
    img_path = tmp_path / "sample.jpg"
    sample = np.full((120, 180, 3), 100, dtype=np.uint8)
    cv2.imwrite(str(img_path), sample)

    out = load_and_preprocess_image(img_path, cfg)
    assert out.shape == (224, 224, 3)
    assert out.dtype == np.float32
    # Top and bottom padded regions should be -1.0 (zero RGB after colormap).
    assert np.allclose(out[0, :, :], -1.0)
    assert np.allclose(out[-1, :, :], -1.0)


def test_preprocess_figshare_mask_transposes_aligns_and_stays_binary() -> None:
    cfg = PreprocessingConfig()
    # Create an asymmetric mask so transpose is detectable: mark top-left quadrant in raw space.
    raw_mask = np.zeros((100, 200), dtype=np.uint8)
    raw_mask[:20, :10] = 1

    # After transpose, shape is (200, 100) and non-zero region is [:10, :20].
    # Align to a Kaggle frame of (200, 100) -> padded to (200, 200) with 50px left/right zero pad.
    aligned = preprocess_figshare_mask(raw_mask, cfg, transpose=True, target_hw=(200, 100))

    assert aligned.shape == (224, 224)
    assert aligned.dtype == np.uint8
    assert set(np.unique(aligned)).issubset({0, 1})
    # Left 50/200 = 56 cols should be zero-padded.
    assert np.all(aligned[:, :55] == 0)
    # Mask should be present near top, just right of left padding.
    assert aligned[:15, 56:80].sum() > 0


def test_preprocess_gray_image_rejects_invalid_input() -> None:
    cfg = PreprocessingConfig()
    with pytest.raises(ValueError):
        preprocess_gray_image(np.zeros((10, 10, 3), dtype=np.uint8), cfg)
    with pytest.raises(ValueError):
        preprocess_gray_image(np.zeros((10, 10), dtype=np.float32), cfg)
