"""CPU tests of the native/Triton dispatch rules: the K bound and the Triton fallback reporting.

The kernels themselves are covered by the XPU tests.  Here the Triton kernels are replaced by stubs, so
only the decision (which backend, whether a fallback is reported, whether a forced backend fails) is tested.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest
import torch

pytest.importorskip("triton")
from hf_int4_g16_xpu import moe, native_l0, ops
from hf_int4_g16_xpu.format import pack_native_words, signs_for_k

PKG = Path(ops.__file__).resolve().parent


def _case(m: int, k: int, n: int = 16):
    g = torch.Generator().manual_seed(k)
    q = torch.randint(0, 16, (n, k), generator=g, dtype=torch.uint8)
    u = torch.randint(0, 16, (n, k // 16), generator=g, dtype=torch.uint8)
    qp, up = pack_native_words(q, u)
    d = torch.full((n,), 0.001)
    x = torch.randn((m, k), generator=g).bfloat16()
    return x, qp, up, d, signs_for_k(k)


class Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)

    @property
    def messages(self):
        return [r.getMessage() for r in self.records]


@pytest.fixture
def stubs(monkeypatch):
    """Triton and native kernels become stubs that record which one ran; the fallback log is fresh."""
    ran: list[str] = []

    def stub(name):
        def fn(x, *args, **kwargs):
            ran.append(name)
            return torch.zeros((x.shape[0], 16), dtype=x.dtype)
        return fn

    monkeypatch.setattr(ops.tk, "w4a16_linear", stub("triton_w4a16"))
    monkeypatch.setattr(ops.tk, "w4a8_linear", stub("triton_w4a8"))
    monkeypatch.setattr(native_l0, "decode_native", stub("native_w4a16"))
    monkeypatch.setattr(native_l0, "w4a16_tile_native", stub("native_w4a16_tile"))
    monkeypatch.setattr(native_l0, "w4a8_native", stub("native_w4a8"))
    monkeypatch.setattr(native_l0, "_FALLBACKS_LOGGED", set())
    handler = Records()
    native_l0.logger.addHandler(handler)
    yield ran, handler
    native_l0.logger.removeHandler(handler)


def test_native_k_max_is_the_int32_accumulation_bound():
    k_max = native_l0.NATIVE_K_MAX
    assert k_max == 131008
    assert k_max % 64 == 0
    # W4A8 sums an int8 activation in [-128, 127] times |q*u| <= 8*16 per term in INT32.  A caller-owned
    # int8 tensor may hold -128, so the bound uses 128, not the ActQ clamp 127.
    assert k_max * 128 * 128 <= native_l0.INT32_MAX < (k_max + 64) * 128 * 128


def test_cpp_and_python_agree_on_the_k_bound_and_no_old_bound_remains():
    cpp = (PKG / "_l0_native.cpp").read_text()
    assert int(re.search(r"kNativeKMax = (\d+);", cpp).group(1)) == native_l0.NATIVE_K_MAX
    for path in (PKG / "_l0_native.cpp", PKG / "native_l0.py", PKG / "ops.py"):
        assert "17408" not in path.read_text(), f"{path.name} still carries the old K bound"


@pytest.mark.parametrize("k", [17536, 19968, 22016, native_l0.NATIVE_K_MAX])
@pytest.mark.parametrize("mode", ["w4a16", "w4a8"])
def test_widths_up_to_the_bound_are_not_rejected(stubs, k, mode):
    ran, _ = stubs
    x, qp, up, d, signs = _case(4, k)
    ops.hf_int4_g16_linear(x, qp, up, d, signs, backend="triton", mode=mode)
    assert ran == [f"triton_{mode}"]


def test_w4a8_rejects_a_width_above_the_bound(stubs):
    ran, _ = stubs
    x, qp, up, d, signs = _case(4, native_l0.NATIVE_K_MAX + 64)
    with pytest.raises(ValueError, match="131008"):
        ops.hf_int4_g16_linear(x, qp, up, d, signs, backend="triton", mode="w4a8")
    assert ran == []


def test_auto_fallback_is_reported_once_per_cause(stubs):
    ran, log = stubs
    x, qp, up, d, signs = _case(2, 128)
    for _ in range(3):
        ops.hf_int4_g16_linear(x, qp, up, d, signs, backend="auto", mode="w4a16")
    assert ran == ["triton_w4a16"] * 3
    assert len(log.messages) == 1
    assert "Triton fallback" in log.messages[0] and "not an XPU" in log.messages[0]
    assert "mode=w4a16, N=16, K=128" in log.messages[0]
    # A different layer shape is a different cause.
    x2, qp2, up2, d2, signs2 = _case(2, 256)
    ops.hf_int4_g16_linear(x2, qp2, up2, d2, signs2, backend="auto", mode="w4a16")
    assert len(log.messages) == 2 and "K=256" in log.messages[1]


def test_explicit_native_fails_closed_without_running_triton(stubs):
    ran, log = stubs
    x, qp, up, d, signs = _case(2, 128)
    with pytest.raises(RuntimeError, match=r"native HF-INT4-G16 preconditions not met.*not an XPU"):
        ops.hf_int4_g16_linear(x, qp, up, d, signs, backend="native", mode="w4a16")
    assert ran == [] and log.messages == []


def test_explicit_triton_is_not_a_fallback(stubs):
    ran, log = stubs
    x, qp, up, d, signs = _case(2, 128)
    ops.hf_int4_g16_linear(x, qp, up, d, signs, backend="triton", mode="w4a16")
    assert ran == ["triton_w4a16"] and log.messages == []


@pytest.fixture
def native_accepts_everything(monkeypatch):
    monkeypatch.setattr(ops, "_native_unsupported", lambda *a, **k: None)


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 6, 7, 8])
def test_w4a16_decode_is_native_up_to_eight_rows(stubs, native_accepts_everything, m):
    ran, log = stubs
    x, qp, up, d, signs = _case(m, 128)
    ops.hf_int4_g16_linear(x, qp, up, d, signs, backend="auto", mode="w4a16")
    assert ran == ["native_w4a16"] and log.messages == []


def test_w4a16_above_eight_rows_uses_native_tile_without_fallback(stubs, native_accepts_everything):
    ran, log = stubs
    x, qp, up, d, signs = _case(9, 128)
    ops.hf_int4_g16_linear(x, qp, up, d, signs, backend="auto", mode="w4a16")
    ops.hf_int4_g16_linear(x, qp, up, d, signs, backend="native", mode="w4a16")
    assert ran == ["native_w4a16_tile"] * 2
    assert log.messages == []


@pytest.mark.parametrize("m,expected", [
    (1, "native_w4a16"), (4, "native_w4a16"), (5, "native_w4a8"), (8, "native_w4a8"), (9, "native_w4a8")])
def test_auto_mode_defaults_to_the_020_policy_w4a16_up_to_four_rows(
        stubs, native_accepts_everything, monkeypatch, m, expected):
    monkeypatch.delenv("HF_INT4_G16_DECODE_MAX_M", raising=False)
    ran, log = stubs
    x, qp, up, d, signs = _case(m, 128)
    ops.hf_int4_g16_linear(x, qp, up, d, signs, backend="auto", mode="auto")
    assert ran == [expected] and log.messages == []


@pytest.mark.parametrize("m,expected", [
    (4, "native_w4a16"), (5, "native_w4a16"), (8, "native_w4a16"), (9, "native_w4a8")])
def test_auto_mode_opt_in_decode_max_m_8_runs_w4a16_up_to_eight_rows(
        stubs, native_accepts_everything, monkeypatch, m, expected):
    monkeypatch.setenv("HF_INT4_G16_DECODE_MAX_M", "8")
    ran, log = stubs
    x, qp, up, d, signs = _case(m, 128)
    ops.hf_int4_g16_linear(x, qp, up, d, signs, backend="auto", mode="auto")
    assert ran == [expected] and log.messages == []


@pytest.mark.parametrize("raw", ["", "0", "1", "5", "9", "16", "04", "8.0", " 8", "eight", "-4"])
def test_decode_max_m_rejects_every_value_but_4_and_8(stubs, native_accepts_everything, monkeypatch, raw):
    ran, _ = stubs
    monkeypatch.setenv("HF_INT4_G16_DECODE_MAX_M", raw)
    with pytest.raises(ValueError, match="HF_INT4_G16_DECODE_MAX_M"):
        ops.decode_max_m()
    x, qp, up, d, signs = _case(2, 128)
    with pytest.raises(ValueError, match="HF_INT4_G16_DECODE_MAX_M"):
        ops.hf_int4_g16_linear(x, qp, up, d, signs, backend="auto", mode="auto")
    assert ran == []


def test_decode_max_m_follows_the_environment_on_every_call(monkeypatch):
    monkeypatch.delenv("HF_INT4_G16_DECODE_MAX_M", raising=False)
    assert ops.decode_max_m() == 4
    monkeypatch.setenv("HF_INT4_G16_DECODE_MAX_M", "8")
    assert ops.decode_max_m() == 8
    monkeypatch.setenv("HF_INT4_G16_DECODE_MAX_M", "4")
    assert ops.decode_max_m() == 4


def test_forced_w4a16_is_not_limited_by_decode_max_m(stubs, native_accepts_everything, monkeypatch):
    # The flag only moves the ``auto`` switch point; a caller that forces W4A16 gets the native decode up to 8 rows.
    monkeypatch.delenv("HF_INT4_G16_DECODE_MAX_M", raising=False)
    ran, _ = stubs
    x, qp, up, d, signs = _case(8, 128)
    ops.hf_int4_g16_linear(x, qp, up, d, signs, backend="auto", mode="w4a16")
    assert ran == ["native_w4a16"]


def _experts(e=2, n=16, k=128):
    return moe.PackedExperts(
        q_pack=torch.zeros((e, k // 8, n), dtype=torch.int32), u_pack=torch.zeros((e, k // 64, n), dtype=torch.int16),
        d_row=torch.full((e, n), 0.001), signs=signs_for_k(k))


def test_moe_auto_fallback_is_reported_once_and_native_fails_closed(stubs, monkeypatch):
    ran, log = stubs
    monkeypatch.setattr(moe.tk, "moe_pair_gemm", lambda x, ids, *a: ran.append("triton_moe") or a[-1])
    x = torch.randn((2, 128)).bfloat16()
    ids = torch.tensor([0, 1], dtype=torch.int32)
    for _ in range(2):
        moe.moe_pair_gemm(x, ids, _experts(), backend="auto")
    assert ran == ["triton_moe"] * 2
    assert len(log.messages) == 1 and "routed experts N=16, K=128" in log.messages[0]
    with pytest.raises(RuntimeError, match="MoE preconditions not met"):
        moe.moe_pair_gemm(x, ids, _experts(), backend="native")
    moe.moe_pair_gemm(x, ids, _experts(), backend="triton")
    assert len(log.messages) == 1


def test_env_mode_and_backend_are_read_at_call_time(stubs, native_accepts_everything, monkeypatch):
    """The vLLM layer passes ops.FROM_ENV, so a compiled graph that holds the call never
    freezes the boot-time mode. vLLM 0.31 leaves plugin env vars out of its compile-cache
    key, and a warm AOT cache replayed an earlier boot's HF_INT4_G16_MODE before this fix."""
    ran, _ = stubs
    x, qp, up, d, signs = _case(16, 128)
    call = lambda: ops.hf_int4_g16_linear(x, qp, up, d, signs, backend=ops.FROM_ENV, mode=ops.FROM_ENV)
    monkeypatch.setenv("HF_INT4_G16_MODE", "auto")
    monkeypatch.setenv("HF_INT4_G16_BACKEND", "native")
    call()
    monkeypatch.setenv("HF_INT4_G16_MODE", "w4a16")
    call()
    monkeypatch.setenv("HF_INT4_G16_BACKEND", "triton")
    call()
    assert ran == ["native_w4a8", "native_w4a16_tile", "triton_w4a16"]
    monkeypatch.setenv("HF_INT4_G16_MODE", "fp4")
    with pytest.raises(ValueError, match="HF_INT4_G16_MODE"):
        call()


def test_compiled_vllm_apply_follows_env_changes_between_replays(stubs, native_accepts_everything, monkeypatch):
    """The same check through vLLM's apply() inside one torch.compile graph: the env changes
    between replays without a recompile, and the dispatched kernel follows it."""
    from types import SimpleNamespace

    vp = pytest.importorskip("hf_int4_g16_xpu.vllm_plugin")
    ran, _ = stubs
    x, qp, up, d, signs = _case(16, 128)
    monkeypatch.setenv("HF_INT4_G16_MODE", "auto")
    monkeypatch.setenv("HF_INT4_G16_BACKEND", "native")
    layer = torch.nn.Module()
    for name, t in (("q_pack", qp), ("u_pack", up), ("d_row", d), ("hf_signs", signs)):
        layer.register_buffer(name, t, persistent=False)
    # What load stores on the layer, so code that reads these attributes sees the boot values.
    layer.hf_has_bias_corr, layer.hf_backend, layer.hf_linear_mode = False, "native", "auto"
    method = vp.HFInt4G16LinearMethod.__new__(vp.HFInt4G16LinearMethod)
    method.config = SimpleNamespace(require_complete_coverage=lambda: None)
    graphs = []

    def count_graphs(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    compiled = torch.compile(lambda t: method.apply(layer, t), backend=count_graphs, fullgraph=True)
    compiled(x)
    monkeypatch.setenv("HF_INT4_G16_MODE", "w4a16")
    compiled(x)
    monkeypatch.setenv("HF_INT4_G16_BACKEND", "triton")
    compiled(x)
    assert len(graphs) == 1
    assert ran == ["native_w4a8", "native_w4a16_tile", "triton_w4a16"]


def test_env_values_are_validated_even_for_an_empty_batch(stubs, monkeypatch):
    ran, _ = stubs
    x, qp, up, d, signs = _case(16, 128)
    empty = x[:0]
    monkeypatch.setenv("HF_INT4_G16_MODE", "fp4")
    with pytest.raises(ValueError, match="HF_INT4_G16_MODE"):
        ops.hf_int4_g16_linear(empty, qp, up, d, signs, backend=ops.FROM_ENV, mode=ops.FROM_ENV)
    monkeypatch.setenv("HF_INT4_G16_MODE", "auto")
    monkeypatch.setenv("HF_INT4_G16_BACKEND", " NATIVE ")
    assert ops.env_backend() == "native"
    monkeypatch.setenv("HF_INT4_G16_BACKEND", "bogus")
    with pytest.raises(ValueError, match="HF_INT4_G16_BACKEND"):
        ops.hf_int4_g16_linear(empty, qp, up, d, signs, backend=ops.FROM_ENV, mode=ops.FROM_ENV)
    assert ran == []


def test_biascorr_off_is_read_per_call(monkeypatch):
    """HF_INT4_G16_BIASCORR_MODE=off drops bias_corr inside the op, so a compiled graph that holds the
    tensor still follows the env of the current boot."""
    seen = []
    monkeypatch.setattr(ops.tk, "w4a16_linear",
                        lambda x, *a, **k: seen.append(a[5] is not None) or torch.zeros((x.shape[0], 16), dtype=x.dtype))
    x, qp, up, d, signs = _case(2, 128)
    bc = torch.zeros(16)
    for mode in ("default", "off", "neg_zero"):
        monkeypatch.setenv("HF_INT4_G16_BIASCORR_MODE", mode)
        ops.hf_int4_g16_linear(x, qp, up, d, signs, bias_corr=bc, backend="triton", mode="w4a16")
    assert seen == [True, False, True]
