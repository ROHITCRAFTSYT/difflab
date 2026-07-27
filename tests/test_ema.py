"""EMA weight tracking.

The EMA update is exact linear interpolation of parameters and a verbatim copy
of buffers; both are checkable to floating-point tolerance on a tiny module, no
UNet or GPU needed. Also guards the decay-range validation and that the shadow
is detached (no grad, independent storage).
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from difflab.training.ema import EMA


def _linear_with_weight(value: float) -> nn.Linear:
    m = nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        m.weight.fill_(value)
    return m


def test_decay_must_be_a_valid_fraction():
    m = nn.Linear(2, 2)
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            EMA(m, decay=bad)


def test_shadow_starts_as_a_frozen_copy():
    m = _linear_with_weight(1.0)
    ema = EMA(m, decay=0.9)
    assert torch.allclose(ema.module.weight, m.weight)
    assert all(not p.requires_grad for p in ema.module.parameters())
    # Independent storage: mutating the source must not move the shadow.
    with torch.no_grad():
        m.weight.fill_(5.0)
    assert not torch.allclose(ema.module.weight, m.weight)


def test_update_interpolates_toward_model():
    ema_model = _linear_with_weight(0.0)
    ema = EMA(ema_model, decay=0.75)
    target = _linear_with_weight(4.0)
    ema.update(target)
    # shadow = decay*0 + (1-decay)*4 = 0.25 * 4 = 1.0
    assert torch.allclose(ema.module.weight, torch.full_like(ema.module.weight, 1.0))


def test_repeated_updates_converge_toward_target():
    ema = EMA(_linear_with_weight(0.0), decay=0.5)
    target = _linear_with_weight(1.0)
    prev = 0.0
    for _ in range(10):
        ema.update(target)
        cur = ema.module.weight.mean().item()
        assert cur > prev  # monotonically approaching the target
        prev = cur
    assert ema.module.weight.mean().item() == pytest.approx(1.0, abs=1e-2)


def test_buffers_are_copied_verbatim():
    src = nn.BatchNorm1d(3)
    with torch.no_grad():
        src.running_mean.fill_(2.0)
    ema = EMA(src, decay=0.9)
    with torch.no_grad():
        src.running_mean.fill_(7.0)
    ema.update(src)
    assert torch.allclose(ema.module.running_mean, src.running_mean)
