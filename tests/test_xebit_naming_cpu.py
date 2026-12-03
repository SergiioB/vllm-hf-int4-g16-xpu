"""CPU unit tests for XeBit format naming, tier mapping, and vLLM aliases (v0.6.0)."""
from __future__ import annotations

import pytest

import hf_int4_g16_xpu as pkg
from hf_int4_g16_xpu.format import (
    FORMAT_VERSION,
    FORMAT_VERSION_V2,
    XEBIT_FAMILY,
    XEBIT_TIER_4,
    xebit_tier_for_version,
)


def test_xebit_tier_mapping_and_exports():
    assert pkg.XEBIT_FAMILY == XEBIT_FAMILY == "XeBit"
    assert pkg.XEBIT_TIER_4 == XEBIT_TIER_4 == "XeBit4"
    assert xebit_tier_for_version(FORMAT_VERSION) == "XeBit4"
    assert xebit_tier_for_version(FORMAT_VERSION_V2) == "XeBit4"
    assert pkg.xebit_tier_for_version("hf_int4_g16/1") == "XeBit4"
    assert pkg.xebit_tier_for_version("hf_int4_g16/2") == "XeBit4"


def test_xebit_tier_for_unknown_version_fails_closed():
    with pytest.raises(ValueError, match="unknown XeBit format_version"):
        xebit_tier_for_version("hf_int4_g16/99")


def test_xebit_vllm_config_aliases_when_vllm_available():
    pytest.importorskip("vllm")
    from hf_int4_g16_xpu.vllm_plugin import HFInt4G16Config, XeBit4Config, XeBitConfig

    base = HFInt4G16Config.from_config({"format_version": FORMAT_VERSION})
    xb = XeBitConfig.from_config({"xebit": {"format_version": FORMAT_VERSION}})
    xb4 = XeBit4Config.from_config({"xebit4": {"format_version": FORMAT_VERSION_V2}})

    assert base.get_name() == "hf_int4_g16" and base.xebit_tier == "XeBit4"
    assert isinstance(xb, HFInt4G16Config) and xb.get_name() == "xebit" and xb.xebit_tier == "XeBit4"
    assert isinstance(xb4, HFInt4G16Config) and xb4.get_name() == "xebit4" and xb4.xebit_tier == "XeBit4"
