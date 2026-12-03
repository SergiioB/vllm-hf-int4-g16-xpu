"""HF-INT4-G16 XPU quantization plugin.

Canonical on-disk format: Had128NoPerm rotation, progressive INT4 x UINT4
group-16 quantization, Xe2-DPAS-native packed little-endian words.
"""

from .format import (
    FORMAT_VERSION,
    FORMAT_VERSION_V2,
    FORMAT_VERSION_XEBIT3,
    FORMAT_VERSION_XEBIT_MIXED,
    GROUP_SIZE,
    HADAMARD_BLOCK,
    HAD_SEED,
    XEBIT_FAMILY,
    XEBIT_TIER_3,
    XEBIT_TIER_4,
    XEBIT_TIER_MIXED,
    make_had128,
    pack_xebit3_words,
    quantize_pack_hf_int4,
    quantize_pack_xebit3,
    signs_for_k,
    unpack_hf_int4_reference,
    unpack_xebit3_reference,
    unpack_xebit3_words,
    xebit_mixed_tier_label,
    xebit_tier_for_version,
)

__all__ = [
    "FORMAT_VERSION",
    "FORMAT_VERSION_V2",
    "FORMAT_VERSION_XEBIT3",
    "FORMAT_VERSION_XEBIT_MIXED",
    "GROUP_SIZE",
    "HADAMARD_BLOCK",
    "HAD_SEED",
    "XEBIT_FAMILY",
    "XEBIT_TIER_3",
    "XEBIT_TIER_4",
    "XEBIT_TIER_MIXED",
    "make_had128",
    "pack_xebit3_words",
    "quantize_pack_hf_int4",
    "quantize_pack_xebit3",
    "signs_for_k",
    "unpack_hf_int4_reference",
    "unpack_xebit3_reference",
    "unpack_xebit3_words",
    "xebit_mixed_tier_label",
    "xebit_tier_for_version",
]
