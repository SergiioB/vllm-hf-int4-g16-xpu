#!/bin/bash
# Reproducible Xe2/BMG-G31 zebin build for hf_int4_kernels.cl.
# Intended to run inside vllm/vllm-openai-xpu:v0.31.0 (ocloc 26.27.39122.11).
# The artifact is validated before atomic publication; a failed build never
# replaces the previous loadable zebin.
set -euo pipefail
cd "$(dirname "$0")"
SRC=hf_int4_kernels.cl
OCLOC_DEVICE="${HF_INT4_G16_OCLOC_DEVICE:-bmg_g31}"
OUTDIR=build
BIN=hf_int4_kernels_bmg.bin
DECODE_BIN=hf_int4_kernels_decode128_bmg.bin
mkdir -p "$OUTDIR"
rm -f "$OUTDIR/hf_int4_kernels_bmg.bin" "$OUTDIR/hf_int4_kernels_bmg.spv" "$OUTDIR/hf_int4_kernels_decode128_bmg.bin" "$OUTDIR/hf_int4_kernels_decode128_bmg.spv" "$OUTDIR/ocloc.log" "$OUTDIR/ocloc_decode128.log"
ocloc compile \
  -file "$SRC" \
  -device "$OCLOC_DEVICE" \
  -64 \
  --format zebin \
  -output hf_int4_kernels_bmg \
  -output_no_suffix \
  -out_dir "$OUTDIR" \
  -options "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread" \
  >"$OUTDIR/ocloc.log" 2>&1
ocloc compile \
  -file "$SRC" \
  -device "$OCLOC_DEVICE" \
  -64 \
  --format zebin \
  -output hf_int4_kernels_decode128_bmg \
  -output_no_suffix \
  -out_dir "$OUTDIR" \
  -options "-cl-std=CL3.0 -cl-mad-enable" \
  >"$OUTDIR/ocloc_decode128.log" 2>&1
if [ ! -s "$OUTDIR/$BIN" ] || [ ! -s "$OUTDIR/$DECODE_BIN" ]; then
  ls -la "$OUTDIR" >&2
  echo "ocloc did not produce both $OUTDIR/$BIN and $OUTDIR/$DECODE_BIN" >&2
  exit 2
fi
python3 - <<'PY'
from pathlib import Path
import hashlib, json, os, re, subprocess
root = Path('.')
build_bin = root / 'build' / 'hf_int4_kernels_bmg.bin'
data = build_bin.read_bytes()
try:
    txt = subprocess.check_output(['readelf', '-p', '.ze_info', str(build_bin)], text=True, stderr=subprocess.DEVNULL)
except Exception as e:
    raise SystemExit(f'readelf .ze_info failed: {e}')
names = set(re.findall(r'- name:\s+([A-Za-z0-9_]+)', txt))
expected = {
    'fused_fwht128_actq', 'fused_fwht64_actq',
    'fused_fwht128_actq16', 'fused_fwht64_actq16', 'hf_digit_combine_bf16',
    'reduce_gsk2_epilogue',
    'hf_decode_fused_had64_m1', 'hf_decode_fused_had64_m2', 'hf_decode_fused_had64_m3',
    'hf_decode_fused_had64_m4', 'hf_decode_fused_had64_m5', 'hf_decode_fused_had64_m6',
    'hf_decode_fused_had64_m7', 'hf_decode_fused_had64_m8',
    'hf_moe_pair_had128_bf16', 'hf_moe_pair_had128_f32',
    'hf_moe_pair_had64_bf16', 'hf_moe_pair_had64_f32',
    'hf_moe_bucket_zero', 'hf_moe_bucket_count', 'hf_moe_bucket_scan', 'hf_moe_bucket_scatter',
    'hf_moe_rotate_had128', 'hf_moe_rotate_had64',
    'hf_moe_tile_had128_bf16', 'hf_moe_tile_had128_f32',
    'hf_moe_tile_had64_bf16', 'hf_moe_tile_had64_f32',
    'hf_moe_actq16_scatter_had128', 'hf_moe_actq16_scatter_had64',
    'hf_moe_dpas_tile_bf16', 'hf_moe_dpas_tile_f32',
    'hf_dpas_m8_sk4', 'hf_dpas_m16_sk4', 'hf_dpas_m32_sk4',
    'hf_dpas_m32_n16', 'hf_dpas_m64_n16', 'hf_dpas_m64_n16_wg16',
    'hf_dpas_m128_n16', 'hf_dpas_m128_n16_wg8', 'hf_dpas_m128_n16_wg8_p1',
    'hf_dpas_m128_n16_p1', 'hf_dpas_m128_n16_p4', 'hf_dpas_m128_n16_gsk2',
    'bf16_m8_sk4', 'bf16_m16_sk4', 'bf16_m32_n16', 'bf16_m128_n16',
    'hf_decode_fused_m1', 'hf_decode_fused_m2', 'hf_decode_fused_m3', 'hf_decode_fused_m4',
    'hf_decode_fused_m5', 'hf_decode_fused_m6', 'hf_decode_fused_m7', 'hf_decode_fused_m8',
    'hf_moe_i8_scatter',
    'hf_tq_decode_k8v4_d128', 'hf_tq_decode_k8v4_d256', 'hf_tq_decode_k8v4_d512',
    'hf_tq_decode_4bit_d128', 'hf_tq_decode_4bit_d256', 'hf_tq_decode_4bit_d512',
    'hf_tq_decode_stage2',
    'hf_tq_dequant_k8v4_bf16', 'hf_tq_dequant_4bit_bf16',
    'hf_tq_row_softmax_bf16', 'hf_tq_lse_merge_bf16',
    'mlx_decode_m1', 'mlx_decode_m2', 'mlx_decode_m4',
}
if names != expected:
    raise SystemExit(f'exported kernel set mismatch: missing={sorted(expected-names)} extra={sorted(names-expected)}')
def ze_info_text(payload: bytes) -> str:
    # Read the raw .ze_info YAML from the ELF section table; `readelf -p` prefixes every line with an offset,
    # which breaks the per-kernel section regex below.
    import struct
    shoff = struct.unpack_from('<Q', payload, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', payload, 0x3A)
    secs = [struct.unpack_from('<IIQQQQIIQQ', payload, shoff + i * shentsize) for i in range(shnum)]
    stro = secs[shstrndx][4]
    for sec in secs:
        name = payload[stro + sec[0]:payload.index(b'\0', stro + sec[0])].decode()
        if name == '.ze_info':
            return payload[sec[4]:sec[4] + sec[5]].decode()
    raise SystemExit('.ze_info section not found')

def parse_kernel_stats(ze_yaml: str) -> dict[str, tuple[int, int]]:
    # Only the `kernels:` block carries execution_env (grf_count, spill_size);
    # ignore later blocks like `kernels_misc_info:` which repeat `- name:`.
    kblock = ze_yaml.split('kernels_misc_info:', 1)[0]
    stats: dict[str, tuple[int, int]] = {}
    for m in re.finditer(r'- name:\s+([A-Za-z0-9_]+)\n(.*?)(?=\n  - name:|\Z)', kblock, re.S):
        kname, sec = m.group(1), m.group(2)
        grf = re.search(r'grf_count:\s+(\d+)', sec)
        spill = re.search(r'spill_size:\s+(\d+)', sec)
        if grf:
            stats[kname] = (int(grf.group(1)), int(spill.group(1)) if spill else 0)
    return stats

main_stats = parse_kernel_stats(ze_info_text(data))
if set(main_stats) != expected:
    raise SystemExit(f'256-GRF kernel stats mismatch: missing={sorted(expected - set(main_stats))}')
spills_256 = {k: sp for k, (g, sp) in main_stats.items() if sp != 0}
if spills_256:
    raise SystemExit(f'HARD 0-SPILL GATE FAILED on 256-GRF zebin: {spills_256}')
grfs = [g for g, _ in main_stats.values()]
meta = {
    'source_sha256': hashlib.sha256((root/'hf_int4_kernels.cl').read_bytes()).hexdigest(),
    'binary_sha256': hashlib.sha256(data).hexdigest(),
    'binary_bytes': len(data),
    'build_options': '-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread',
    'device': os.environ.get('HF_INT4_G16_OCLOC_DEVICE', 'bmg_g31'),
    'kernel_count': len(names),
    'exported_kernels': sorted(names),
    'grf_count_min': min(grfs) if grfs else None,
    'grf_count_max': max(grfs) if grfs else None,
    'spill_metadata_present': bool(spills_256),
    'required_kernels_present': True,
}
if not grfs or min(grfs) != 256 or max(grfs) != 256:
    raise SystemExit(f'zebin is not uniformly 256-GRF: {meta}')

decode_bin = root / 'build' / 'hf_int4_kernels_decode128_bmg.bin'
decode_data = decode_bin.read_bytes()
decode_txt = ze_info_text(decode_data)
decode_stats = parse_kernel_stats(decode_txt)
if set(decode_stats) != expected:
    raise SystemExit('decode128 exported kernel set mismatch')
# Every 128-GRF-dispatched kernel must be clean 128-GRF with 0 spills.
decode128_prefixes = (
    'hf_decode_fused', 'hf_moe_pair', 'fused_fwht',
    'hf_moe_bucket', 'hf_moe_rotate', 'hf_moe_tile',
    'hf_moe_actq16_scatter', 'hf_moe_dpas_tile',
    'hf_dpas_m8', 'hf_dpas_m16', 'hf_dpas_m32', 'hf_dpas_m64',
    'hf_digit_combine', 'hf_moe_i8_scatter', 'hf_moe_weighted_sum', 'hf_moe_act_mul',
    'hf_tq_decode', 'hf_tq_dequant', 'hf_tq_row_softmax', 'hf_tq_lse_merge',
    'mlx_decode',
)
decode_kernel_names = [n for n in sorted(expected) if n.startswith(decode128_prefixes)]
for name in decode_kernel_names:
    g, sp = decode_stats[name]
    if g != 128 or sp != 0:
        raise SystemExit(f'HARD 0-SPILL GATE FAILED on decode128 kernel {name}: grf={g}, spill={sp}')
meta['decode128_binary_sha256'] = hashlib.sha256(decode_data).hexdigest()
meta['decode128_binary_bytes'] = len(decode_data)
meta['decode128_build_options'] = '-cl-std=CL3.0 -cl-mad-enable'
meta['decode128_decode_kernels_spill_free'] = True
(root/'build'/'build_metadata.json').write_text(json.dumps(meta, indent=2) + '\n')

def atomic_write(path: Path, payload: bytes):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_bytes(payload)
    os.replace(tmp, path)

# Validation is complete before either publication target is replaced.
atomic_write(root/'hf_int4_kernels_bmg.bin', data)
atomic_write(root/'hf_int4_kernels_decode128_bmg.bin', decode_data)
mirror = (root / '..' / '..' / 'native').resolve()
if mirror.is_dir():
    atomic_write(mirror/'hf_int4_kernels_bmg.bin', data)
    atomic_write(mirror/'hf_int4_kernels_decode128_bmg.bin', decode_data)
    atomic_write(mirror/'hf_int4_kernels.cl', (root/'hf_int4_kernels.cl').read_bytes())
print(json.dumps(meta, indent=2))
PY

# Compile and 0-spill-verify XeBit3 (xebit3_kernels.cl) into 256-GRF + 128-GRF zebins
X3_SRC=xebit3_kernels.cl
X3_BIN=xebit3_kernels_bmg.bin
X3_DECODE_BIN=xebit3_kernels_decode128_bmg.bin
rm -f "$OUTDIR/$X3_BIN" "$OUTDIR/xebit3_kernels_bmg.spv" "$OUTDIR/$X3_DECODE_BIN" "$OUTDIR/xebit3_kernels_decode128_bmg.spv" "$OUTDIR/ocloc_x3.log" "$OUTDIR/ocloc_x3_decode128.log"
ocloc compile \
  -file "$X3_SRC" \
  -device "$OCLOC_DEVICE" \
  -64 \
  --format zebin \
  -output xebit3_kernels_bmg \
  -output_no_suffix \
  -out_dir "$OUTDIR" \
  -options "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread" \
  >"$OUTDIR/ocloc_x3.log" 2>&1
ocloc compile \
  -file "$X3_SRC" \
  -device "$OCLOC_DEVICE" \
  -64 \
  --format zebin \
  -output xebit3_kernels_decode128_bmg \
  -output_no_suffix \
  -out_dir "$OUTDIR" \
  -options "-cl-std=CL3.0 -cl-mad-enable" \
  >"$OUTDIR/ocloc_x3_decode128.log" 2>&1
if [ ! -s "$OUTDIR/$X3_BIN" ] || [ ! -s "$OUTDIR/$X3_DECODE_BIN" ]; then
  ls -la "$OUTDIR" >&2
  echo "ocloc did not produce both $OUTDIR/$X3_BIN and $OUTDIR/$X3_DECODE_BIN" >&2
  exit 2
fi
python3 - <<'PY'
from pathlib import Path
import hashlib, json, os, re, struct
root = Path('.')
expected_x3 = {
    'xebit3_decode_fused_m1', 'xebit3_decode_fused_had64_m1',
    'xebit3_dpas_m8_sk4', 'xebit3_dpas_m16_sk4', 'xebit3_dpas_m32_sk4',
    'xebit3_dpas_m64_n16_wg16', 'xebit3_dpas_m128_n16_wg8', 'xebit3_dpas_m128_n16',
}
def ze_info_text(payload: bytes) -> str:
    shoff = struct.unpack_from('<Q', payload, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', payload, 0x3A)
    secs = [struct.unpack_from('<IIQQQQIIQQ', payload, shoff + i * shentsize) for i in range(shnum)]
    stro = secs[shstrndx][4]
    for sec in secs:
        name = payload[stro + sec[0]:payload.index(b'\0', stro + sec[0])].decode()
        if name == '.ze_info':
            return payload[sec[4]:sec[4] + sec[5]].decode()
    raise SystemExit('.ze_info section not found')

def parse_kernel_stats(ze_yaml: str) -> dict[str, tuple[int, int]]:
    kblock = ze_yaml.split('kernels_misc_info:', 1)[0]
    stats: dict[str, tuple[int, int]] = {}
    for m in re.finditer(r'- name:\s+([A-Za-z0-9_]+)\n(.*?)(?=\n  - name:|\Z)', kblock, re.S):
        kname, sec = m.group(1), m.group(2)
        grf = re.search(r'grf_count:\s+(\d+)', sec)
        spill = re.search(r'spill_size:\s+(\d+)', sec)
        if grf:
            stats[kname] = (int(grf.group(1)), int(spill.group(1)) if spill else 0)
    return stats

b256 = (root / 'build' / 'xebit3_kernels_bmg.bin').read_bytes()
s256 = parse_kernel_stats(ze_info_text(b256))
if set(s256) != expected_x3:
    raise SystemExit(f'XeBit3 256-GRF kernel mismatch: {sorted(expected_x3 ^ set(s256))}')
sp256 = {k: sp for k, (g, sp) in s256.items() if sp != 0}
if sp256:
    raise SystemExit(f'HARD 0-SPILL GATE FAILED on XeBit3 256-GRF: {sp256}')

b128 = (root / 'build' / 'xebit3_kernels_decode128_bmg.bin').read_bytes()
s128 = parse_kernel_stats(ze_info_text(b128))
if set(s128) != expected_x3:
    raise SystemExit(f'XeBit3 128-GRF kernel mismatch: {sorted(expected_x3 ^ set(s128))}')
for name in ('xebit3_decode_fused_m1', 'xebit3_decode_fused_had64_m1',
             'xebit3_dpas_m8_sk4', 'xebit3_dpas_m16_sk4', 'xebit3_dpas_m32_sk4'):
    g, sp = s128[name]
    if g != 128 or sp != 0:
        raise SystemExit(f'HARD 0-SPILL GATE FAILED on XeBit3 decode128 {name}: grf={g}, spill={sp}')

def atomic_write(path: Path, payload: bytes):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_bytes(payload)
    os.replace(tmp, path)

atomic_write(root / 'xebit3_kernels_bmg.bin', b256)
atomic_write(root / 'xebit3_kernels_decode128_bmg.bin', b128)
meta_x3 = {
    'source_sha256': hashlib.sha256((root / 'xebit3_kernels.cl').read_bytes()).hexdigest(),
    'binary_sha256': hashlib.sha256(b256).hexdigest(),
    'binary_bytes': len(b256),
    'decode128_binary_sha256': hashlib.sha256(b128).hexdigest(),
    'decode128_binary_bytes': len(b128),
    'device': os.environ.get('HF_INT4_G16_OCLOC_DEVICE', 'bmg_g31'),
    'stats_256': s256,
    'stats_128': s128,
}
print(json.dumps(meta_x3, indent=2))
PY
