"""Classifier-free guidance math and label batching.

Pure tensor ops with no network or diffusers scheduler, so these are exact and
fast on CPU. They lock down the two invariants downstream sampling relies on:
scale=1 must recover the conditional prediction, and the CFG label batch must be
[uncond || cond] in that order to line up with a duplicated latent batch.
"""

from __future__ import annotations

import torch

from difflab.sampling.guidance import classifier_free_guidance, cond_uncond_labels


def test_cfg_scale_one_recovers_conditional():
    uncond = torch.randn(2, 1, 4, 4)
    cond = torch.randn(2, 1, 4, 4)
    out = classifier_free_guidance(uncond, cond, 1.0)
    assert torch.allclose(out, cond, atol=1e-6)


def test_cfg_scale_zero_recovers_unconditional():
    uncond = torch.randn(2, 1, 4, 4)
    cond = torch.randn(2, 1, 4, 4)
    out = classifier_free_guidance(uncond, cond, 0.0)
    assert torch.allclose(out, uncond, atol=1e-6)


def test_cfg_is_linear_extrapolation():
    uncond = torch.zeros(1, 1, 2, 2)
    cond = torch.ones(1, 1, 2, 2)
    # uncond + scale*(cond-uncond) = scale
    out = classifier_free_guidance(uncond, cond, 3.0)
    assert torch.allclose(out, torch.full_like(out, 3.0))


def test_cond_uncond_labels_shape_and_order():
    labels = torch.tensor([1, 2, 0])
    null = 9
    stacked = cond_uncond_labels(labels, null)
    assert stacked.shape[0] == 2 * labels.shape[0]
    first_half, second_half = stacked[:3], stacked[3:]
    assert torch.equal(first_half, torch.full_like(labels, null))
    assert torch.equal(second_half, labels)


def test_cond_uncond_labels_preserves_dtype_and_device():
    labels = torch.tensor([0, 1], dtype=torch.long)
    stacked = cond_uncond_labels(labels, 5)
    assert stacked.dtype == labels.dtype
    assert stacked.device == labels.device
