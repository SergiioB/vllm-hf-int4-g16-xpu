"""DFlash2 draft layer numbering: vLLM names the draft's layers after the target's, the checkpoint does not.

vLLM builds ``model.layers.<num_target_layers + i>`` for draft layer ``i`` (DFlash2-27B: ``layers.64..68``) while the
checkpoint holds ``layers.0..4``.  Without the offset the plugin claims none of the draft's packed modules.  Config
level only: no XPU, no kernel.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")
from hf_int4_g16_xpu.vllm_plugin import HFInt4G16Config

TARGET_LAYERS, DRAFT_LAYERS = 64, 5
META = {"shape": [64, 256], "bias_corr": False}
ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")


def _draft_modules(layers=DRAFT_LAYERS):
    return {f"layers.{i}.{block}.{name}": dict(META) for i in range(layers)
            for block, names in (("self_attn", ATTN), ("mlp", MLP)) for name in names}


def _config(modules=None, offset=TARGET_LAYERS, architectures=("DFlash2DraftModel",), moe=None):
    config = HFInt4G16Config(quantized_modules=_draft_modules() if modules is None else modules, moe_modules=moe)
    config.bind_architecture(SimpleNamespace(architectures=list(architectures), num_target_layers=offset))
    return config


def test_runtime_layer_numbers_map_back_to_the_checkpoints_local_numbers():
    config = _config()
    assert config.draft_layer_offset == TARGET_LAYERS
    for i in range(DRAFT_LAYERS):
        runtime = TARGET_LAYERS + i
        assert config._members_for(f"model.layers.{runtime}.self_attn.qkv_proj") == [
            f"layers.{i}.self_attn.{n}" for n in ("q_proj", "k_proj", "v_proj")]
        assert config._members_for(f"model.layers.{runtime}.mlp.gate_up_proj") == [
            f"layers.{i}.mlp.gate_proj", f"layers.{i}.mlp.up_proj"]
        assert config._members_for(f"model.layers.{runtime}.self_attn.o_proj") == [f"layers.{i}.self_attn.o_proj"]
        assert config._members_for(f"model.layers.{runtime}.mlp.down_proj") == [f"layers.{i}.mlp.down_proj"]


def test_modules_outside_the_layer_stack_are_not_shifted():
    config = _config()
    assert config._members_for("model.fc") is None
    assert config._checkpoint_layer_key("fc") == "fc" and config._checkpoint_layer_key("norm") == "norm"
    assert config._checkpoint_layer_key("mtp.fc") == "mtp.fc"


def test_without_a_dflash_architecture_none_of_the_draft_modules_are_claimed():
    stock = HFInt4G16Config(quantized_modules=_draft_modules())
    stock.bind_architecture(SimpleNamespace(architectures=["Qwen3ForCausalLM"], num_target_layers=64))
    assert stock.draft_layer_offset == 0
    assert stock._members_for("model.layers.64.self_attn.qkv_proj") is None  # the failure the offset fixes


def test_the_offset_is_read_from_a_nested_text_config_and_dropped_on_rebind():
    config = HFInt4G16Config(quantized_modules=_draft_modules())
    config.bind_architecture(SimpleNamespace(architectures=["DFlashDraftModel"],
                                             text_config=SimpleNamespace(num_target_layers=40)))
    assert config.draft_layer_offset == 40
    assert config._members_for("model.layers.40.mlp.down_proj") == ["layers.0.mlp.down_proj"]
    config.bind_architecture(SimpleNamespace(architectures=["Qwen3ForCausalLM"]))
    assert config.draft_layer_offset == 0


@pytest.mark.parametrize("bad", [None, 0, -64, True, 64.0, "64"])
def test_a_dflash_config_without_a_positive_integer_num_target_layers_is_refused(bad):
    config = HFInt4G16Config(quantized_modules=_draft_modules())
    with pytest.raises(ValueError, match="positive integer num_target_layers"):
        config.bind_architecture(SimpleNamespace(architectures=["DFlash2DraftModel"], num_target_layers=bad))


def test_a_layer_below_the_offset_is_refused_not_looked_up_by_its_runtime_number():
    # layers.3 of the checkpoint exists; asking for model.layers.3 of the draft must not claim it
    with pytest.raises(ValueError, match="below the draft layer offset 64"):
        _config()._members_for("model.layers.3.self_attn.qkv_proj")


def test_a_checkpoint_that_already_uses_runtime_numbers_is_refused():
    modules = {**_draft_modules(), "layers.64.self_attn.q_proj": dict(META)}
    with pytest.raises(ValueError, match="ambiguous layer numbering.*layers.64"):
        _config(modules)._members_for("model.layers.64.self_attn.qkv_proj")


def test_a_partial_fused_group_still_fails_after_the_shift():
    modules = _draft_modules()
    del modules["layers.2.self_attn.v_proj"]
    with pytest.raises(ValueError, match="partial fused quantization"):
        _config(modules)._members_for("model.layers.66.self_attn.qkv_proj")


def test_expert_namespaces_follow_the_same_shift():
    config = _config(modules={}, moe={"layers.1.mlp.experts": {}})
    assert config._moe_namespace_for("model.layers.65.mlp.experts") == "layers.1.mlp.experts"
    with pytest.raises(ValueError, match="below the draft layer offset"):
        config._moe_namespace_for("model.layers.1.mlp.experts")


def test_a_model_that_is_not_a_dflash_draft_keeps_its_numbering():
    config = _config(offset=64, architectures=("Qwen3ForCausalLM",))
    assert config.draft_layer_offset == 0
    assert config._members_for("model.layers.2.mlp.down_proj") == ["layers.2.mlp.down_proj"]
