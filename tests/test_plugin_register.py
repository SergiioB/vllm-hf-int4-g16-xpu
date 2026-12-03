"""The plugin entry point must leave vLLM's TurboQuant backend alone off XPU."""
import pytest

pytest.importorskip("vllm")

from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from hf_int4_g16_xpu import vllm_plugin


def test_register_off_xpu_keeps_stock_turboquant(monkeypatch):
    AttentionBackendEnum.TURBOQUANT.clear_override()
    monkeypatch.setattr(type(current_platform), "is_xpu", lambda self: False)
    vllm_plugin.register()
    assert not AttentionBackendEnum.TURBOQUANT.is_overridden()


@pytest.mark.skipif(not current_platform.is_xpu(), reason="the Xe2 backend imports vLLM's XPU flash-attention")
def test_register_on_xpu_installs_xe2_backend(monkeypatch):
    AttentionBackendEnum.TURBOQUANT.clear_override()
    monkeypatch.delenv("HF_INT4_G16_XE2_TQ_ATTN", raising=False)
    try:
        vllm_plugin.register()
        assert AttentionBackendEnum.TURBOQUANT.get_path().endswith("attn_xe2.Xe2TurboQuantAttentionBackend")
    finally:
        AttentionBackendEnum.TURBOQUANT.clear_override()
