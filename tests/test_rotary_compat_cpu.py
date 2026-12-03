"""CPU unit tests for build_rotary_emb compatibility across transformers 5.17 and 5.19+ (Issue #21)."""
from __future__ import annotations

import torch
import torch.nn as nn

from hf_int4_g16_xpu.calibration import build_rotary_emb


class _RotaryWithDevice(nn.Module):
    def __init__(self, config, device=None):
        super().__init__()
        self.config = config
        self.init_device = device
        self.register_buffer("inv_freq", torch.ones(4, device=device), persistent=False)


class _RotaryNoDevice(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.register_buffer("inv_freq", torch.ones(4), persistent=False)


def test_build_rotary_emb_accepts_both_transformers_signatures():
    cfg = object()
    r1 = build_rotary_emb(_RotaryWithDevice, cfg, torch.device("cpu"))
    assert r1.config is cfg and r1.init_device == torch.device("cpu") and r1.inv_freq.device.type == "cpu"

    r2 = build_rotary_emb(_RotaryNoDevice, cfg, torch.device("cpu"))
    assert r2.config is cfg and r2.inv_freq.device.type == "cpu"
