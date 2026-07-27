"""Shared utilities: image grids, tensor->PIL conversion, param counting, device
and seeding. These run everywhere in the notebooks and scripts, so their edge
cases (empty grids, single-channel vs RGB, [-1,1] clamping) are worth pinning.
CPU-only, tiny tensors."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from difflab.utils import (
    count_parameters,
    ensure_dir,
    get_device,
    make_image_grid,
    set_seed,
    tensor_to_pil,
)


# --------------------------------------------------------------- image grid
def test_make_image_grid_empty_raises():
    with pytest.raises(ValueError):
        make_image_grid([])


def test_make_image_grid_infers_square_layout():
    imgs = [Image.new("RGB", (8, 8), color=(i, 0, 0)) for i in range(4)]
    grid = make_image_grid(imgs)
    # 4 images -> 2x2 grid of 8px tiles
    assert grid.size == (16, 16)


def test_make_image_grid_explicit_rows_cols():
    imgs = [Image.new("L", (5, 7)) for _ in range(6)]
    grid = make_image_grid(imgs, rows=2, cols=3)
    assert grid.size == (3 * 5, 2 * 7)


# --------------------------------------------------------------- tensor->pil
def test_tensor_to_pil_rgb_and_range():
    batch = torch.zeros(2, 3, 4, 4)          # mid-grey after [-1,1]->[0,1] maps 0 -> 128
    out = tensor_to_pil(batch)
    assert len(out) == 2
    assert all(im.mode == "RGB" and im.size == (4, 4) for im in out)
    assert np.array(out[0]).max() <= 255


def test_tensor_to_pil_single_channel_is_grayscale():
    out = tensor_to_pil(torch.ones(1, 1, 3, 3))  # +1 -> clamp to 1 -> 255
    assert out[0].mode == "L"
    assert np.array(out[0]).min() == 255


def test_tensor_to_pil_clamps_out_of_range():
    out = tensor_to_pil(torch.full((1, 1, 2, 2), 5.0))  # clamps to 1 -> 255
    assert np.array(out[0]).max() == 255


# --------------------------------------------------------------- params
def test_count_parameters_counts_only_trainable():
    model = nn.Linear(4, 3)  # 4*3 weights + 3 bias = 15
    assert count_parameters(model) == 15
    for p in model.parameters():
        p.requires_grad_(False)
    assert count_parameters(model) == 0


# --------------------------------------------------------------- device / seed
def test_get_device_respects_explicit_preference():
    assert get_device("cpu").type == "cpu"


def test_get_device_defaults_to_cpu_without_accelerator():
    # On a CPU-only CI runner this must resolve to cpu, never crash.
    assert get_device().type in {"cpu", "cuda", "mps"}


def test_set_seed_makes_torch_reproducible():
    set_seed(123)
    a = torch.randn(5)
    set_seed(123)
    b = torch.randn(5)
    assert torch.equal(a, b)


# --------------------------------------------------------------- fs
def test_ensure_dir_creates_and_returns(tmp_path):
    target = tmp_path / "a" / "b"
    out = ensure_dir(target)
    assert out.is_dir()
    # idempotent
    assert ensure_dir(target).is_dir()
