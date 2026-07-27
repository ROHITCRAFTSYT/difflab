"""Image preprocessing.

preprocess_image is the deterministic PIL+numpy transform that feeds every image
training run: resize the short side, optional center-crop to a square, normalize
to a CHW float tensor in [-1, 1]. Its output shape and range are contracts the
UNet and schedulers rely on. Pure and CPU-only.
"""

from __future__ import annotations

import torch
from PIL import Image

from difflab.data.images import preprocess_image


def test_output_is_chw_square_in_unit_signed_range():
    img = Image.new("RGB", (128, 96), color=(200, 100, 50))
    out = preprocess_image(img, resolution=32, channels=3)
    assert out.shape == (3, 32, 32)
    assert out.dtype == torch.float32
    assert out.min() >= -1.0 - 1e-6 and out.max() <= 1.0 + 1e-6


def test_single_channel_produces_one_plane():
    img = Image.new("RGB", (64, 64), color=(255, 255, 255))
    out = preprocess_image(img, resolution=16, channels=1)
    assert out.shape == (1, 16, 16)
    # pure white -> +1 after [0,1]->[-1,1]
    assert torch.allclose(out, torch.ones_like(out), atol=1e-4)


def test_black_image_maps_to_minus_one():
    img = Image.new("L", (40, 40), color=0)
    out = preprocess_image(img, resolution=8, channels=1)
    assert torch.allclose(out, -torch.ones_like(out), atol=1e-4)


def test_non_square_input_is_cropped_to_square():
    # A wide image must still come out square at the target resolution.
    img = Image.new("RGB", (200, 50), color=(10, 20, 30))
    out = preprocess_image(img, resolution=24, channels=3)
    assert out.shape == (3, 24, 24)


def test_no_center_crop_resizes_whole_frame():
    img = Image.new("RGB", (200, 50), color=(10, 20, 30))
    out = preprocess_image(img, resolution=24, channels=3, center_crop=False)
    assert out.shape == (3, 24, 24)
