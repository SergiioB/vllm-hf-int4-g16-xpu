// Zero-copy SYCL/Level-Zero interop launcher for hardened Xe2 HF-INT4-G16 kernels.
//
// The zebin is imported once into the current torch XPU device's SYCL context
// with zeModuleCreate + sycl::make_kernel_bundle/make_kernel.  Every launch is
// submitted through the current in-order SYCL queue (q.submit), so stream
// ordering and torch.xpu graph capture are owned by the runtime rather than by
// a raw command-list append.  Tensor data_ptr() values are torch USM pointers;
// there are no host copies or per-call zero-fill bias allocations.
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <c10/xpu/XPUCachingAllocator.h>
#include <sycl/sycl.hpp>
#include <level_zero/ze_api.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#define ZE_CHECK(x) do { \
  ze_result_t _r = (x); \
  TORCH_CHECK(_r == ZE_RESULT_SUCCESS, "Level-Zero error ", (int)_r, " at ", #x); \
} while (0)

namespace {

constexpr auto L0 = sycl::backend::ext_oneapi_level_zero;
using Own = sycl::ext::oneapi::level_zero::ownership;

struct DevState {
  ze_module_handle_t zmod = nullptr;
  std::shared_ptr<sycl::kernel_bundle<sycl::bundle_state::executable>> bundle;
  std::unordered_map<std::string, sycl::kernel> kernels;
  std::vector<char> module_bytes;
};

std::mutex g_mu;
std::unordered_map<std::string, std::unique_ptr<DevState>> g_states;
std::unordered_map<std::string, torch::Tensor> g_ci32_dummy;

std::vector<char> readfile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  TORCH_CHECK(f.good(), "cannot open Level-Zero kernel binary: ", path);
  return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

sycl::queue& current_queue(int device_index) {
  auto stream = c10::xpu::getCurrentXPUStream(device_index);
  sycl::queue& q = stream.queue();
  TORCH_CHECK(q.get_backend() == L0, "torch XPU stream is not Level-Zero SYCL");
  TORCH_CHECK(q.is_in_order(), "torch XPU stream is not an in-order SYCL queue");
  return q;
}

std::string hex_ptr(const void* p) {
  std::ostringstream oss;
  oss << "0x" << std::hex << reinterpret_cast<uintptr_t>(p);
  return oss.str();
}

// Same bound as native_l0.NATIVE_K_MAX: W4A8 INT32 sums of at most 128 * 128 per term
// (full int8 activation range [-128, 127] times |q*u| <= 128).
constexpr int64_t kNativeKMax = 131008;

inline uint32_t rotr32(uint32_t x, uint32_t n) {
  return (x >> n) | (x << (32 - n));
}

std::string sha256_hex(const std::vector<char>& bytes) {
  static constexpr uint32_t round_k[64] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
      0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
      0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
      0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
      0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
  };
  uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  auto process = [&](const uint8_t* chunk) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
      w[i] = (uint32_t(chunk[4 * i]) << 24) | (uint32_t(chunk[4 * i + 1]) << 16) |
             (uint32_t(chunk[4 * i + 2]) << 8) | uint32_t(chunk[4 * i + 3]);
    }
    for (int i = 16; i < 64; i++) {
      const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; i++) {
      const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = hh + s1 + ch + round_k[i] + w[i];
      const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = s0 + maj;
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  };

  const auto* data = reinterpret_cast<const uint8_t*>(bytes.data());
  const size_t len = bytes.size();
  size_t off = 0;
  while (off + 64 <= len) {
    process(data + off);
    off += 64;
  }
  uint8_t tail[128] = {};
  const size_t rem = len - off;
  if (rem != 0) std::memcpy(tail, data + off, rem);
  tail[rem] = 0x80;
  const size_t blocks = rem >= 56 ? 2 : 1;
  const uint64_t bits = uint64_t(len) * 8;
  for (int i = 0; i < 8; i++) tail[blocks * 64 - 1 - i] = uint8_t(bits >> (8 * i));
  for (size_t i = 0; i < blocks; i++) process(tail + 64 * i);

  std::ostringstream out;
  out << std::hex;
  for (uint32_t v : h) {
    out.width(8);
    out.fill('0');
    out << v;
  }
  return out.str();
}

const std::vector<std::pair<const char*, uint32_t>>& required_kernel_abis() {
  static const std::vector<std::pair<const char*, uint32_t>> specs = {
      {"fused_fwht128_actq", 5},
      {"fused_fwht64_actq", 5},
      {"fused_fwht128_actq16", 5},
      {"fused_fwht64_actq16", 5},
      {"hf_digit_combine_bf16", 7},
      {"hf_dpas_m8_sk4", 12},
      {"hf_dpas_m16_sk4", 12},
      {"hf_dpas_m32_sk4", 12},
      {"hf_dpas_m64_n16_wg16", 12},
      {"hf_dpas_m128_n16_wg8", 12},
      {"hf_dpas_m128_n16", 12},
      {"hf_decode_fused_m1", 9},
      {"hf_decode_fused_m2", 9},
      {"hf_decode_fused_m3", 9},
      {"hf_decode_fused_m4", 9},
      {"hf_decode_fused_m5", 9},
      {"hf_decode_fused_m6", 9},
      {"hf_decode_fused_m7", 9},
      {"hf_decode_fused_m8", 9},
      {"hf_decode_fused_had64_m1", 9},
      {"hf_decode_fused_had64_m2", 9},
      {"hf_decode_fused_had64_m3", 9},
      {"hf_decode_fused_had64_m4", 9},
      {"hf_decode_fused_had64_m5", 9},
      {"hf_decode_fused_had64_m6", 9},
      {"hf_decode_fused_had64_m7", 9},
      {"hf_decode_fused_had64_m8", 9},
      {"hf_moe_pair_had128_bf16", 12},
      {"hf_moe_pair_had128_f32", 12},
      {"hf_moe_pair_had64_bf16", 12},
      {"hf_moe_pair_had64_f32", 12},
      {"hf_moe_bucket_zero", 2},
      {"hf_moe_bucket_count", 4},
      {"hf_moe_bucket_scan", 5},
      {"hf_moe_bucket_scatter", 5},
      {"hf_moe_rotate_had128", 4},
      {"hf_moe_rotate_had64", 4},
      {"hf_moe_tile_had128_bf16", 13},
      {"hf_moe_tile_had128_f32", 13},
      {"hf_moe_tile_had64_bf16", 13},
      {"hf_moe_tile_had64_f32", 13},
      {"hf_moe_actq16_scatter_had128", 7},
      {"hf_moe_actq16_scatter_had64", 7},
      {"hf_moe_dpas_tile_bf16", 14},
      {"hf_moe_dpas_tile_f32", 14},
      {"hf_moe_i8_scatter", 7},
      {"hf_tq_decode_k8v4_d128", 22},
      {"hf_tq_decode_k8v4_d256", 22},
      {"hf_tq_decode_k8v4_d512", 22},
      {"hf_tq_decode_4bit_d128", 24},
      {"hf_tq_decode_4bit_d256", 24},
      {"hf_tq_decode_4bit_d512", 24},
      {"hf_tq_decode_stage2", 12},
      {"hf_tq_dequant_k8v4_bf16", 13},
      {"hf_tq_dequant_4bit_bf16", 15},
      {"hf_tq_row_softmax_bf16", 10},
      {"hf_tq_lse_merge_bf16", 9},
  };
  return specs;
}

const std::vector<std::pair<const char*, unsigned int>>& required_xebit3_kernel_abis() {
  static const std::vector<std::pair<const char*, unsigned int>> specs = {
      {"xebit3_decode_fused_m1", 9},
      {"xebit3_decode_fused_had64_m1", 9},
      {"xebit3_dpas_m8_sk4", 12},
      {"xebit3_dpas_m16_sk4", 12},
      {"xebit3_dpas_m32_sk4", 12},
      {"xebit3_dpas_m64_n16_wg16", 12},
      {"xebit3_dpas_m128_n16_wg8", 12},
      {"xebit3_dpas_m128_n16", 12},
  };
  return specs;
}

DevState& state_for(int device_index, const std::string& binpath_or_digest, bool is_xebit3 = false) {
  // State is keyed by the native Level-Zero context and device plus the
  // SHA-256 of the exact zebin bytes passed to zeModuleCreate.  Callers that
  // admitted the binary once via admit_module() pass "sha256:<hex>" directly,
  // avoiding any per-launch file read or re-hashing.
  sycl::queue& q = current_queue(device_index);
  const auto ctx = q.get_context();
  const auto dev = q.get_device();
  const auto ze_ctx = sycl::get_native<L0>(ctx);
  const auto ze_dev = sycl::get_native<L0>(dev);
  const std::string prefix = hex_ptr(reinterpret_cast<const void*>(ze_ctx)) + ":" +
      hex_ptr(reinterpret_cast<const void*>(ze_dev)) + ":";

  if (binpath_or_digest.rfind("sha256:", 0) == 0) {
    const std::string key = prefix + binpath_or_digest;
    std::lock_guard<std::mutex> lock(g_mu);
    auto it = g_states.find(key);
    TORCH_CHECK(it != g_states.end(), "unadmitted native module digest: ", binpath_or_digest);
    return *it->second;
  }

  auto bytes = readfile(binpath_or_digest);
  const std::string digest = sha256_hex(bytes);
  const std::string key = prefix + "sha256:" + digest;

  std::lock_guard<std::mutex> lock(g_mu);
  auto it = g_states.find(key);
  if (it != g_states.end()) return *it->second;

  ze_module_desc_t md{};
  md.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
  md.format = ZE_MODULE_FORMAT_NATIVE;
  md.inputSize = bytes.size();
  md.pInputModule = reinterpret_cast<const uint8_t*>(bytes.data());
  ze_module_handle_t zmod = nullptr;
  ZE_CHECK(zeModuleCreate(ze_ctx, ze_dev, &md, &zmod, nullptr));

  auto st = std::make_unique<DevState>();
  st->module_bytes = std::move(bytes);
  st->zmod = zmod;
  // Ownership transfers intentionally.  The state is deliberately leaked for
  // process lifetime so graph executables can never observe a premature zebin
  // or kernel destruction.
  st->bundle = std::make_shared<sycl::kernel_bundle<sycl::bundle_state::executable>>(
      sycl::make_kernel_bundle<L0, sycl::bundle_state::executable>({zmod, Own::transfer}, ctx));

  // Pre-create every dispatchable kernel while the outer state mutex is held.
  // After publication the kernels map is immutable, so dispatch is lock-free
  // and cannot race a lazy emplace from another Python/threadpool thread.
  const auto& abi_specs = is_xebit3 ? required_xebit3_kernel_abis() : required_kernel_abis();
  for (const auto& [name, expected_args] : abi_specs) {
    ze_kernel_desc_t kd{};
    kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
    kd.pKernelName = name;
    ze_kernel_handle_t zk = nullptr;
    ZE_CHECK(zeKernelCreate(st->zmod, &kd, &zk));
    auto sk = sycl::make_kernel<L0>({*st->bundle, zk, Own::transfer}, ctx);
    const auto nargs = sk.get_info<sycl::info::kernel::num_args>();
    TORCH_CHECK(nargs == expected_args, "imported kernel ", name, " arity ", nargs,
                " != launcher ABI ", expected_args, " (stale zebin?)");
    st->kernels.emplace(name, std::move(sk));
  }

  auto [it2, inserted] = g_states.emplace(key, std::move(st));
  TORCH_CHECK(inserted, "duplicate native module state key");
  return *it2->second;
}

std::string admit_module(int device_index, const std::string& binpath) {
  const c10::DeviceGuard guard(c10::Device(c10::DeviceType::XPU, device_index));
  auto& st = state_for(device_index, binpath);
  return "sha256:" + sha256_hex(st.module_bytes);
}

const sycl::kernel& kernel_obj(DevState& st, const sycl::context& ctx,
                               const std::string& name, uint32_t expected_args) {
  (void)ctx;
  auto it = st.kernels.find(name);
  TORCH_CHECK(it != st.kernels.end(), "native kernel ", name, " was not pre-created");
  const auto nargs = it->second.get_info<sycl::info::kernel::num_args>();
  TORCH_CHECK(nargs == expected_args, "imported kernel ", name, " arity ", nargs,
              " != launcher ABI ", expected_args, " (stale zebin?)");
  return it->second;
}

inline void set_ptr_arg(sycl::handler& h, int index, const void* p) {
  void* v = const_cast<void*>(p);
  h.set_arg(index, v);
}

inline sycl::nd_range<3> nd_from_opencl_groups(uint32_t gx, uint32_t gy, uint32_t gz,
                                                uint32_t lx, uint32_t ly, uint32_t lz) {
  // Astra/Triton mapping: SYCL ranges are (z,y,x) for OpenCL (x,y,z), and are
  // work-item counts rather than work-group counts.
  return sycl::nd_range<3>(
      sycl::range<3>((size_t)gz * lz, (size_t)gy * ly, (size_t)gx * lx),
      sycl::range<3>((size_t)lz, (size_t)ly, (size_t)lx));
}

torch::Tensor ci32_dummy_for(const torch::TensorOptions& options, int device_index) {
  // The dummy is process-lifetime scratch, but it is still native-allocation
  // state.  Key it by the same native context/device identity as the module
  // cache rather than by a bare torch device index.
  sycl::queue& q = current_queue(device_index);
  const auto ze_ctx = sycl::get_native<L0>(q.get_context());
  const auto ze_dev = sycl::get_native<L0>(q.get_device());
  const std::string key = hex_ptr(reinterpret_cast<const void*>(ze_ctx)) + ":" +
      hex_ptr(reinterpret_cast<const void*>(ze_dev));
  std::lock_guard<std::mutex> lock(g_mu);
  auto it = g_ci32_dummy.find(key);
  if (it == g_ci32_dummy.end()) {
    it = g_ci32_dummy.emplace(key, torch::empty({1}, options)).first;
  }
  return it->second;
}

bool aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) % 16) == 0;
}

void check_aligned(const char* name, const void* p) {
  TORCH_CHECK(aligned16(p), name, " base pointer is not 16-byte aligned");
}

// Mirrors native_l0.block2d_surface_error: cl_intel_subgroup_2d_block_io 6.13.X.6.
constexpr int64_t kBlock2dMaxExtent = int64_t(1) << 24;
constexpr int64_t kInt32Max = 2147483647;
// Token rows per grouped MoE tile (native_l0.MOE_TILE_ROWS).
constexpr int64_t kMoeTileRows = 16;

void check_int32(const char* name, int64_t value) {
  TORCH_CHECK(value >= 0 && value <= kInt32Max, name, "=", value, " does not fit an int32 kernel argument");
}

void check_block2d_surface(const char* name, const void* base, int64_t width, int64_t height, int64_t pitch) {
  TORCH_CHECK(reinterpret_cast<uintptr_t>(base) % 64 == 0, name,
              " effective base address is not 64-byte aligned");
  TORCH_CHECK(width >= 64 && width <= kBlock2dMaxExtent && width % 4 == 0, name,
              " 2D block-io surface width ", width, " B must be in [64, 2^24] and a multiple of 4");
  TORCH_CHECK(height > 0 && height <= kBlock2dMaxExtent, name,
              " 2D block-io surface height ", height, " must be in [1, 2^24]");
  TORCH_CHECK(pitch >= width && pitch % 16 == 0 && pitch <= kBlock2dMaxExtent, name,
              " 2D block-io pitch ", pitch, " B must be >= width, a multiple of 16 and <= 2^24");
}

// The kernels read 16 output columns per sub-group, so N%16==0 keeps every
// tile inside the surface.  `rows` is K/8.
void check_packed_weight_surface(const void* base, int64_t rows, int64_t n) {
  TORCH_CHECK(n >= 16 && n % 16 == 0,
              "native requires N>=16 and N%16==0 (surface width 4N a multiple of 64 B), got N ", n);
  TORCH_CHECK(n <= kBlock2dMaxExtent / 4, "q_pack surface width 4N exceeds 2^24 B for N ", n);
  check_block2d_surface("q_pack", base, 4 * n, rows, 4 * n);
}

void check_same_device(const torch::Tensor& ref, const torch::Tensor& other, const char* name) {
  TORCH_CHECK(other.device() == ref.device(), name, " is on ", other.device(),
              " but input is on ", ref.device(), "; all native operands must share one XPU device");
}

void record_input_stream(const torch::Tensor& t, int device_index) {
  if (!t.defined() || !t.is_xpu() || t.numel() == 0) return;
  const auto& dp = t.storage().data_ptr();
  if (dp.get() != nullptr) {
    c10::xpu::XPUCachingAllocator::recordStream(dp, c10::xpu::getCurrentXPUStream(device_index));
  }
}

void record_optional_stream(const std::optional<torch::Tensor>& t, int device_index) {
  if (t.has_value() && t->defined()) record_input_stream(*t, device_index);
}

void check_common(const torch::Tensor& q, const torch::Tensor& u, const torch::Tensor& d) {
  TORCH_CHECK(q.is_xpu() && u.is_xpu() && d.is_xpu(), "packed tensors must be XPU tensors");
  TORCH_CHECK(q.device() == u.device() && q.device() == d.device(),
              "q_pack/u_pack/d_row must be on the same XPU device");
  TORCH_CHECK(q.is_contiguous() && u.is_contiguous() && d.is_contiguous(), "packed tensors must be contiguous");
  TORCH_CHECK(q.scalar_type() == at::kInt, "q_pack must be int32 bit container");
  TORCH_CHECK(u.scalar_type() == at::kShort, "u_pack must be int16 bit container");
  TORCH_CHECK(d.scalar_type() == at::kFloat, "d_row must be fp32");
  TORCH_CHECK(q.dim() == 2 && u.dim() == 2, "q_pack/u_pack must be rank-2");
  TORCH_CHECK(d.dim() == 1, "d_row must be rank-1");
  TORCH_CHECK(q.size(0) * 8 == u.size(0) * 64, "q/u K mismatch");
  TORCH_CHECK(q.size(1) == u.size(1) && q.size(1) == d.numel(), "q/u/D N mismatch");
  TORCH_CHECK(q.size(0) * 8 <= kNativeKMax, "K exceeds INT32-accumulation bound ", kNativeKMax);
  check_packed_weight_surface(q.data_ptr(), q.size(0), q.size(1));
  check_aligned("q_pack", q.data_ptr());
  check_aligned("u_pack", u.data_ptr());
  check_aligned("d_row", d.data_ptr());
}

void check_common_xebit3(const torch::Tensor& q, const torch::Tensor& u, const torch::Tensor& d) {
  TORCH_CHECK(q.is_xpu() && u.is_xpu() && d.is_xpu(), "packed tensors must be XPU tensors");
  TORCH_CHECK(q.device() == u.device() && q.device() == d.device(),
              "q_pack/u_pack/d_row must be on the same XPU device");
  TORCH_CHECK(q.is_contiguous() && u.is_contiguous() && d.is_contiguous(), "packed tensors must be contiguous");
  TORCH_CHECK(q.scalar_type() == at::kInt, "q_pack must be int32 bit container");
  TORCH_CHECK(u.scalar_type() == at::kShort, "u_pack must be int16 bit container");
  TORCH_CHECK(d.scalar_type() == at::kFloat, "d_row must be fp32");
  TORCH_CHECK(q.dim() == 2 && u.dim() == 2, "q_pack/u_pack must be rank-2");
  TORCH_CHECK(d.dim() == 1, "d_row must be rank-1");
  const int64_t k = u.size(0) * 64;
  TORCH_CHECK(k > 0 && q.size(0) == 3 * (k / 32), "XeBit3 q/u K mismatch");
  TORCH_CHECK(q.size(1) == u.size(1) && q.size(1) == d.numel(), "XeBit3 q/u/D N mismatch");
  TORCH_CHECK(k <= kNativeKMax, "K exceeds INT32-accumulation bound ", kNativeKMax);
  check_packed_weight_surface(q.data_ptr(), q.size(0), q.size(1));
  check_aligned("q_pack", q.data_ptr());
  check_aligned("u_pack", u.data_ptr());
  check_aligned("d_row", d.data_ptr());
}

const float* optional_bias_ptr(const std::optional<torch::Tensor>& bias, int64_t n,
                               const torch::Device& device) {
  if (!bias.has_value() || !bias->defined()) return nullptr;
  TORCH_CHECK(bias->is_xpu() && bias->scalar_type() == at::kFloat && bias->is_contiguous(),
              "bias_corr must be a contiguous fp32 XPU tensor");
  TORCH_CHECK(bias->dim() == 1, "bias_corr must be rank-1");
  TORCH_CHECK(bias->device() == device, "bias_corr must be on the same XPU device as the input");
  TORCH_CHECK(bias->numel() == n, "bias_corr length ", bias->numel(), " != N ", n);
  check_aligned("bias_corr", bias->data_ptr());
  return reinterpret_cast<const float*>(bias->data_ptr());
}

// The Hadamard block defaults to a pure function of K (format.had_block_for_k).
// Callers sharding a Had64 global K onto an even-multiple-of-128 local shard
// pass had_block=64 explicitly so the shard is never silently rotated as Had128.
int had_block_of(int64_t k, int64_t had_block = 0) {
  TORCH_CHECK(k > 0 && k % 64 == 0, "K must be a multiple of 128 (Had128) or 64 (Had64), got ", k);
  if (had_block == 0) return k % 128 == 0 ? 128 : 64;
  TORCH_CHECK(had_block == 64 || had_block == 128, "had_block must be 0, 64, or 128, got ", had_block);
  TORCH_CHECK(k % had_block == 0, "K=", k, " is not divisible by explicit had_block=", had_block);
  return (int)had_block;
}

void launch_decode_piece(const sycl::kernel& k, sycl::queue& q,
                         const char* xptr, const char* signs, const char* qp,
                         const char* up, const char* d, const float* bias,
                         char* outptr, int n, int kdim) {
  q.submit([&](sycl::handler& h) {
    set_ptr_arg(h, 0, xptr);
    set_ptr_arg(h, 1, signs);
    set_ptr_arg(h, 2, qp);
    set_ptr_arg(h, 3, up);
    set_ptr_arg(h, 4, d);
    set_ptr_arg(h, 5, bias);
    set_ptr_arg(h, 6, outptr);
    h.set_arg(7, n);
    h.set_arg(8, kdim);
    h.parallel_for(nd_from_opencl_groups((uint32_t)((n + 31) / 32), 1, 1, 128, 1, 1), k);
  });
}

} // namespace

void fwht_actq(torch::Tensor x, torch::Tensor signs, torch::Tensor xi8, torch::Tensor sx,
               const std::string& binpath, int64_t had_block = 0) {
  const c10::DeviceGuard guard(x.device());
  const int device_index = x.get_device();
  auto& st = state_for(device_index, binpath);
  sycl::queue& q = current_queue(device_index);
  TORCH_CHECK(x.dim() == 2, "native fwht_actq input must be rank-2");
  TORCH_CHECK(x.is_xpu() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
              "native fwht_actq requires contiguous bf16 XPU input");
  TORCH_CHECK(signs.dim() == 1 && signs.is_xpu() && signs.scalar_type() == at::kChar && signs.is_contiguous(),
              "signs must be contiguous rank-1 int8 XPU");
  TORCH_CHECK(xi8.dim() == 2 && xi8.is_xpu() && xi8.scalar_type() == at::kChar && xi8.is_contiguous(),
              "xi8 output must be contiguous rank-2 int8 XPU");
  TORCH_CHECK(sx.dim() == 1 && sx.is_xpu() && sx.scalar_type() == at::kFloat && sx.is_contiguous(),
              "sx output must be contiguous rank-1 fp32 XPU");
  check_same_device(x, signs, "signs");
  check_same_device(x, xi8, "xi8");
  check_same_device(x, sx, "sx");
  check_int32("M", x.size(0));
  check_int32("K", x.size(1));
  int M = (int)x.size(0), K = (int)x.size(1);
  TORCH_CHECK(K % 64 == 0 && K <= kNativeKMax, "native fwht_actq requires K%64==0 and K<=", kNativeKMax);
  TORCH_CHECK(signs.numel() == K, "signs length ", signs.numel(), " != K ", K);
  TORCH_CHECK(xi8.numel() == x.numel(), "xi8 output numel mismatch");
  TORCH_CHECK(sx.numel() == M, "sx length ", sx.numel(), " != M ", M);
  check_aligned("x", x.data_ptr());
  check_aligned("signs", signs.data_ptr());
  check_aligned("xi8", xi8.data_ptr());
  check_aligned("sx", sx.data_ptr());
  if (M == 0) return;
  record_input_stream(x, device_index);
  record_input_stream(signs, device_index);
  record_input_stream(xi8, device_index);
  record_input_stream(sx, device_index);
  const auto& k = kernel_obj(st, q.get_context(),
                             had_block_of(K, had_block) == 128 ? "fused_fwht128_actq" : "fused_fwht64_actq", 5);
  const void* xp = x.data_ptr();
  const void* sp = signs.data_ptr();
  const void* xi = xi8.data_ptr();
  const void* sxp = sx.data_ptr();
  q.submit([&](sycl::handler& h) {
    set_ptr_arg(h, 0, xp);
    set_ptr_arg(h, 1, sp);
    set_ptr_arg(h, 2, xi);
    set_ptr_arg(h, 3, sxp);
    h.set_arg(4, K);
    h.parallel_for(nd_from_opencl_groups((uint32_t)M, 1, 1, 256, 1, 1), k);
  });
}

torch::Tensor dpas_w4a8(torch::Tensor xi8, torch::Tensor sx, torch::Tensor q, torch::Tensor u,
                        torch::Tensor d, std::optional<torch::Tensor> bias, bool write_i32,
                        const std::string& binpath) {
  const c10::DeviceGuard guard(xi8.device());
  const int device_index = xi8.get_device();
  auto& st = state_for(device_index, binpath);
  sycl::queue& que = current_queue(device_index);
  check_common(q, u, d);
  TORCH_CHECK(xi8.dim() == 2, "native dpas xi8 input must be rank-2");
  TORCH_CHECK(xi8.is_xpu() && xi8.scalar_type() == at::kChar && xi8.is_contiguous());
  TORCH_CHECK(sx.dim() == 1 && sx.is_xpu() && sx.scalar_type() == at::kFloat && sx.is_contiguous());
  check_same_device(xi8, q, "q_pack");
  check_same_device(xi8, sx, "sx");
  check_int32("M", xi8.size(0));
  check_int32("K", xi8.size(1));
  check_int32("N", q.size(1));
  int M = (int)xi8.size(0), K = (int)xi8.size(1), N = (int)q.size(1);
  TORCH_CHECK(K == q.size(0) * 8, "xi8/q K mismatch");
  TORCH_CHECK(K % 64 == 0 && K <= kNativeKMax, "native dpas requires K%64==0 and K<=", kNativeKMax);
  TORCH_CHECK(sx.numel() == M, "sx length ", sx.numel(), " != M ", M);
  check_aligned("xi8", xi8.data_ptr());
  check_aligned("sx", sx.data_ptr());
  auto out = torch::empty({M, N}, xi8.options().dtype(at::kBFloat16));
  torch::Tensor ci32;
  if (write_i32) {
    ci32 = torch::empty({M, N}, xi8.options().dtype(at::kInt));
  } else {
    ci32 = ci32_dummy_for(xi8.options().dtype(at::kInt), device_index);
  }
  if (M == 0) {
    return write_i32 ? ci32 : out;
  }
  check_block2d_surface("int8 activation", xi8.data_ptr(), K, M, K);
  check_block2d_surface("bf16 output", out.data_ptr(), int64_t(2) * N, M, int64_t(2) * N);

  std::string name; int sg_m, wg_n;
  bool small_sk4 = M <= 32;
  if (M <= 8)       { name = "hf_dpas_m8_sk4";        sg_m = 8;   wg_n = 2; }
  else if (M <= 16) { name = "hf_dpas_m16_sk4";       sg_m = 16;  wg_n = 2; }
  else if (M <= 32) { name = "hf_dpas_m32_sk4";       sg_m = 32;  wg_n = 2; }
  else if (M <= 64) { name = "hf_dpas_m64_n16_wg16";  sg_m = 64;  wg_n = 16; }
  else if (N <= 5120 && M <= 1024) {
    // Narrow-output tiles at partial-wave counts benefit from twice as many
    // column work-groups; wide/large tiles use the exp8a PANEL_N=8 baseline.
    name = "hf_dpas_m128_n16_wg8"; sg_m = 128; wg_n = 8;
  } else {
    name = "hf_dpas_m128_n16"; sg_m = 128; wg_n = 16;
  }
  const auto& k = kernel_obj(st, que.get_context(), name, 12);
  const int dump = write_i32 ? 1 : 0;
  const float* biasp = optional_bias_ptr(bias, N, xi8.device());
  const void* ap = xi8.data_ptr();
  const void* qp = q.data_ptr();
  const void* up = u.data_ptr();
  const void* sxp = sx.data_ptr();
  const void* dp = d.data_ptr();
  const void* op = out.data_ptr();
  const void* cp = ci32.data_ptr();
  uint32_t lx = small_sk4 ? 128u : (uint32_t)(wg_n * 16);
  uint32_t gx = (uint32_t)((N + wg_n * 16 - 1) / (wg_n * 16));
  uint32_t gy = (uint32_t)((M + sg_m - 1) / sg_m);
  record_input_stream(xi8, device_index);
  record_input_stream(sx, device_index);
  record_input_stream(q, device_index);
  record_input_stream(u, device_index);
  record_input_stream(d, device_index);
  record_optional_stream(bias, device_index);
  que.submit([&](sycl::handler& h) {
    set_ptr_arg(h, 0, ap);
    set_ptr_arg(h, 1, qp);
    set_ptr_arg(h, 2, up);
    set_ptr_arg(h, 3, sxp);
    set_ptr_arg(h, 4, dp);
    set_ptr_arg(h, 5, biasp);
    set_ptr_arg(h, 6, op);
    set_ptr_arg(h, 7, cp);
    h.set_arg(8, M); h.set_arg(9, N); h.set_arg(10, K); h.set_arg(11, dump);
    h.parallel_for(nd_from_opencl_groups(gx, gy, 1, lx, 1, 1), k);
  });
  return write_i32 ? ci32 : out;
}

torch::Tensor fwht_dpas_w4a8(torch::Tensor x, torch::Tensor signs, torch::Tensor q, torch::Tensor u,
                             torch::Tensor d, std::optional<torch::Tensor> bias, const std::string& binpath,
                             int64_t had_block = 0) {
  TORCH_CHECK(x.dim() == 2, "native fwht_dpas input must be rank-2");
  check_int32("M", x.size(0));
  check_int32("K", x.size(1));
  int M = (int)x.size(0), K = (int)x.size(1);
  const c10::DeviceGuard guard(x.device());
  auto xi8 = torch::empty({M, K}, x.options().dtype(at::kChar));
  auto sx = torch::empty({M}, x.options().dtype(at::kFloat));
  fwht_actq(x, signs, xi8, sx, binpath, had_block);
  return dpas_w4a8(xi8, sx, q, u, d, bias, false, binpath);
}

torch::Tensor digit_combine_bf16(torch::Tensor ci32, torch::Tensor sx, torch::Tensor d,
                                 std::optional<torch::Tensor> bias, const std::string& binpath) {
  const c10::DeviceGuard guard(ci32.device());
  const int device_index = ci32.get_device();
  auto& st = state_for(device_index, binpath);
  sycl::queue& que = current_queue(device_index);
  TORCH_CHECK(ci32.dim() == 2 && ci32.is_xpu() && ci32.scalar_type() == at::kInt && ci32.is_contiguous(),
              "ci32 must be contiguous rank-2 int32 XPU");
  TORCH_CHECK(ci32.size(0) % 2 == 0, "ci32 row count must be 2*M");
  const int64_t M = ci32.size(0) / 2, N = ci32.size(1);
  TORCH_CHECK(sx.dim() == 1 && sx.is_xpu() && sx.scalar_type() == at::kFloat && sx.is_contiguous() && sx.numel() == M,
              "sx must be contiguous rank-1 fp32 XPU of length M");
  TORCH_CHECK(d.dim() == 1 && d.is_xpu() && d.scalar_type() == at::kFloat && d.is_contiguous() && d.numel() == N,
              "d_row must be contiguous rank-1 fp32 XPU of length N");
  check_same_device(ci32, sx, "sx");
  check_same_device(ci32, d, "d_row");
  check_int32("M", M);
  check_int32("N", N);
  auto out = torch::empty({M, N}, ci32.options().dtype(at::kBFloat16));
  if (M == 0 || N == 0) return out;
  const float* biasp = optional_bias_ptr(bias, N, ci32.device());
  const auto& k = kernel_obj(st, que.get_context(), "hf_digit_combine_bf16", 7);
  record_input_stream(ci32, device_index);
  record_input_stream(sx, device_index);
  record_input_stream(d, device_index);
  record_optional_stream(bias, device_index);
  const void* cp = ci32.data_ptr();
  const void* sxp = sx.data_ptr();
  const void* dp = d.data_ptr();
  const void* op = out.data_ptr();
  const int m32 = (int)M, n32 = (int)N;
  const uint32_t gx = (uint32_t)((N + 127) / 128), gy = (uint32_t)M;
  que.submit([&](sycl::handler& h) {
    set_ptr_arg(h, 0, cp);
    set_ptr_arg(h, 1, sxp);
    set_ptr_arg(h, 2, dp);
    set_ptr_arg(h, 3, biasp);
    set_ptr_arg(h, 4, op);
    h.set_arg(5, m32);
    h.set_arg(6, n32);
    h.parallel_for(nd_from_opencl_groups(gx, gy, 1, 128, 1, 1), k);
  });
  return out;
}

torch::Tensor digit_dpas_w4a16(torch::Tensor x, torch::Tensor signs, torch::Tensor q, torch::Tensor u,
                               torch::Tensor d, std::optional<torch::Tensor> bias, const std::string& binpath,
                               int64_t had_block = 0, bool two_stage = false) {
  const c10::DeviceGuard guard(x.device());
  const int device_index = x.get_device();
  auto& st = state_for(device_index, binpath);
  sycl::queue& que = current_queue(device_index);
  check_common(q, u, d);
  TORCH_CHECK(x.dim() == 2 && x.is_xpu() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
              "native digit_dpas_w4a16 requires contiguous rank-2 bf16 XPU input");
  TORCH_CHECK(signs.dim() == 1 && signs.is_xpu() && signs.scalar_type() == at::kChar && signs.is_contiguous(),
              "signs must be contiguous rank-1 int8 XPU");
  check_same_device(x, signs, "signs");
  check_same_device(x, q, "q_pack");
  const int64_t M = x.size(0), K = x.size(1), N = q.size(1);
  TORCH_CHECK(K == q.size(0) * 8, "x/q K mismatch");
  TORCH_CHECK(K % 64 == 0 && K <= kNativeKMax, "native digit_dpas_w4a16 requires K%64==0 and K<=", kNativeKMax);
  TORCH_CHECK(signs.numel() == K, "signs length ", signs.numel(), " != K ", K);
  check_int32("2*M", 2 * M);
  check_int32("K", K);
  check_int32("N", N);
  check_aligned("x", x.data_ptr());
  check_aligned("signs", signs.data_ptr());
  auto out = torch::empty({M, N}, x.options().dtype(at::kBFloat16));
  if (M == 0) return out;

  const int block = had_block_of(K, had_block);
  const int64_t M2 = 2 * M;
  auto xi8 = torch::empty({M2, K}, x.options().dtype(at::kChar));
  auto sx = torch::empty({M}, x.options().dtype(at::kFloat));
  check_block2d_surface("int8 activation", xi8.data_ptr(), K, M2, K);

  record_input_stream(x, device_index);
  record_input_stream(signs, device_index);
  record_input_stream(q, device_index);
  record_input_stream(u, device_index);
  record_input_stream(d, device_index);
  record_optional_stream(bias, device_index);
  record_input_stream(xi8, device_index);
  record_input_stream(sx, device_index);

  const auto& k_act = kernel_obj(
      st, que.get_context(), block == 128 ? "fused_fwht128_actq16" : "fused_fwht64_actq16", 5);
  {
    const void* xp = x.data_ptr();
    const void* sp = signs.data_ptr();
    const void* xip = xi8.data_ptr();
    const void* sxp = sx.data_ptr();
    const int k32 = (int)K;
    que.submit([&](sycl::handler& h) {
      set_ptr_arg(h, 0, xp);
      set_ptr_arg(h, 1, sp);
      set_ptr_arg(h, 2, xip);
      set_ptr_arg(h, 3, sxp);
      h.set_arg(4, k32);
      h.parallel_for(nd_from_opencl_groups((uint32_t)M, 1, 1, 256, 1, 1), k_act);
    });
  }

  if (two_stage) {
    // Reference 2-stage path: dpas_w4a8(write_i32=True) + hf_digit_combine_bf16.
    auto sx2 = torch::ones({M2}, x.options().dtype(at::kFloat));
    auto ci32 = dpas_w4a8(xi8, sx2, q, u, d, std::nullopt, true, binpath);
    return digit_combine_bf16(ci32, sx, d, bias, binpath);
  }

  // Fused combine epilogue (dump_i32 == 2): zero C_i32 roundtrip, bit-identical to two_stage.
  auto ci32_dummy = ci32_dummy_for(x.options().dtype(at::kInt), device_index);
  std::string name; int sg_m, wg_n;
  bool small_sk4 = M2 <= 32;
  if (M2 <= 8)       { name = "hf_dpas_m8_sk4";        sg_m = 8;   wg_n = 2; }
  else if (M2 <= 16) { name = "hf_dpas_m16_sk4";       sg_m = 16;  wg_n = 2; }
  else if (M2 <= 32) { name = "hf_dpas_m32_sk4";       sg_m = 32;  wg_n = 2; }
  else if (M2 <= 64) { name = "hf_dpas_m64_n16_wg16";  sg_m = 64;  wg_n = 16; }
  else if (N <= 5120 && M2 <= 1024) {
    name = "hf_dpas_m128_n16_wg8"; sg_m = 128; wg_n = 8;
  } else {
    name = "hf_dpas_m128_n16"; sg_m = 128; wg_n = 16;
  }
  const auto& k_gemm = kernel_obj(st, que.get_context(), name, 12);
  const float* biasp = optional_bias_ptr(bias, N, x.device());
  const void* ap = xi8.data_ptr();
  const void* qp = q.data_ptr();
  const void* up = u.data_ptr();
  const void* sxp = sx.data_ptr();
  const void* dp = d.data_ptr();
  const void* op = out.data_ptr();
  const void* cp = ci32_dummy.data_ptr();
  const int m2_32 = (int)M2, n32 = (int)N, k32 = (int)K, dump = 2;
  uint32_t lx = small_sk4 ? 128u : (uint32_t)(wg_n * 16);
  uint32_t gx = (uint32_t)((N + wg_n * 16 - 1) / (wg_n * 16));
  uint32_t gy = (uint32_t)((M2 + sg_m - 1) / sg_m);
  que.submit([&](sycl::handler& h) {
    set_ptr_arg(h, 0, ap);
    set_ptr_arg(h, 1, qp);
    set_ptr_arg(h, 2, up);
    set_ptr_arg(h, 3, sxp);
    set_ptr_arg(h, 4, dp);
    set_ptr_arg(h, 5, biasp);
    set_ptr_arg(h, 6, op);
    set_ptr_arg(h, 7, cp);
    h.set_arg(8, m2_32); h.set_arg(9, n32); h.set_arg(10, k32); h.set_arg(11, dump);
    h.parallel_for(nd_from_opencl_groups(gx, gy, 1, lx, 1, 1), k_gemm);
  });
  return out;
}

torch::Tensor decode_fused(torch::Tensor x, torch::Tensor signs, torch::Tensor q, torch::Tensor u,
                           torch::Tensor d, std::optional<torch::Tensor> bias, const std::string& binpath,
                           int64_t had_block = 0) {
  const c10::DeviceGuard guard(x.device());
  const int device_index = x.get_device();
  auto& st = state_for(device_index, binpath);
  sycl::queue& que = current_queue(device_index);
  check_common(q, u, d);
  TORCH_CHECK(x.dim() == 2, "native decode_fused input must be rank-2");
  TORCH_CHECK(x.is_xpu() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
              "native decode_fused requires contiguous bf16 XPU input");
  TORCH_CHECK(signs.dim() == 1 && signs.is_xpu() && signs.scalar_type() == at::kChar && signs.is_contiguous(),
              "signs must be contiguous rank-1 int8 XPU");
  check_same_device(x, q, "q_pack");
  check_same_device(x, signs, "signs");
  check_int32("M", x.size(0));
  check_int32("K", x.size(1));
  check_int32("N", q.size(1));
  int M = (int)x.size(0), K = (int)x.size(1), N = (int)q.size(1);
  TORCH_CHECK(M >= 1 && M <= 8, "native fused decode supports M in [1,8]");
  TORCH_CHECK(K == q.size(0) * 8, "x/q K mismatch");
  TORCH_CHECK(K % 64 == 0 && K <= kNativeKMax, "native decode requires K%64==0 and K<=", kNativeKMax);
  TORCH_CHECK(signs.numel() == K, "signs length ", signs.numel(), " != K ", K);
  check_aligned("x", x.data_ptr());
  check_aligned("signs", signs.data_ptr());
  auto out = torch::empty({M, N}, x.options().dtype(at::kBFloat16));
  const float* biasp = optional_bias_ptr(bias, N, x.device());
  const char* xp = reinterpret_cast<const char*>(x.data_ptr());
  const char* sp = reinterpret_cast<const char*>(signs.data_ptr());
  const char* qp = reinterpret_cast<const char*>(q.data_ptr());
  const char* up = reinterpret_cast<const char*>(u.data_ptr());
  const char* dp = reinterpret_cast<const char*>(d.data_ptr());
  char* op = reinterpret_cast<char*>(out.data_ptr());
  record_input_stream(x, device_index);
  record_input_stream(signs, device_index);
  record_input_stream(q, device_index);
  record_input_stream(u, device_index);
  record_input_stream(d, device_index);
  record_optional_stream(bias, device_index);

  const std::string stem = had_block_of(K, had_block) == 128 ? "hf_decode_fused_m" : "hf_decode_fused_had64_m";
  const auto& k = kernel_obj(st, que.get_context(), stem + std::to_string(M), 9);
  launch_decode_piece(k, que, xp, sp, qp, up, dp, biasp, op, N, K);
  return out;
}

torch::Tensor decode_xebit3_fused(torch::Tensor x, torch::Tensor signs, torch::Tensor q, torch::Tensor u,
                                  torch::Tensor d, std::optional<torch::Tensor> bias,
                                  const std::string& x3_decode_binpath, int64_t had_block = 0) {
  const c10::DeviceGuard guard(x.device());
  const int device_index = x.get_device();
  auto& st = state_for(device_index, x3_decode_binpath);
  sycl::queue& que = current_queue(device_index);
  check_common_xebit3(q, u, d);
  TORCH_CHECK(x.dim() == 2 && x.is_xpu() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
              "native decode_xebit3_fused requires contiguous rank-2 bf16 XPU input");
  TORCH_CHECK(signs.dim() == 1 && signs.is_xpu() && signs.scalar_type() == at::kChar && signs.is_contiguous(),
              "signs must be contiguous rank-1 int8 XPU");
  check_same_device(x, q, "q_pack");
  check_same_device(x, signs, "signs");
  check_int32("M", x.size(0));
  check_int32("K", x.size(1));
  check_int32("N", q.size(1));
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)q.size(1);
  TORCH_CHECK(M == 1, "native decode_xebit3_fused handles M==1 (use digit_dpas_w3a16 for M>1)");
  TORCH_CHECK(K == u.size(0) * 64, "x/u K mismatch");
  TORCH_CHECK(signs.numel() == K, "signs length ", signs.numel(), " != K ", K);
  check_aligned("x", x.data_ptr());
  check_aligned("signs", signs.data_ptr());
  auto out = torch::empty({M, N}, x.options().dtype(at::kBFloat16));
  const float* biasp = optional_bias_ptr(bias, N, x.device());
  const char* xp = reinterpret_cast<const char*>(x.data_ptr());
  const char* sp = reinterpret_cast<const char*>(signs.data_ptr());
  const char* qp = reinterpret_cast<const char*>(q.data_ptr());
  const char* up = reinterpret_cast<const char*>(u.data_ptr());
  const char* dp = reinterpret_cast<const char*>(d.data_ptr());
  char* op = reinterpret_cast<char*>(out.data_ptr());
  record_input_stream(x, device_index);
  record_input_stream(signs, device_index);
  record_input_stream(q, device_index);
  record_input_stream(u, device_index);
  record_input_stream(d, device_index);
  record_optional_stream(bias, device_index);

  const std::string kname = had_block_of(K, had_block) == 128
      ? "xebit3_decode_fused_m1"
      : "xebit3_decode_fused_had64_m1";
  const auto& k = kernel_obj(st, que.get_context(), kname, 9);
  launch_decode_piece(k, que, xp, sp, qp, up, dp, biasp, op, N, K);
  return out;
}

static void launch_xebit3_dpas_kernel(
    sycl::queue& que, int device_index,
    const std::string& x3_binpath, const std::string& x3_decode_binpath,
    const torch::Tensor& xi8, const torch::Tensor& sx,
    const torch::Tensor& q, const torch::Tensor& u, const torch::Tensor& d,
    const std::optional<torch::Tensor>& bias, const torch::Tensor& out,
    int M_rows, int N, int K, int dump_i32) {
  std::string name;
  int sg_m = 8, wg_n = 2;
  const bool small_sk4 = M_rows <= 32;
  if (M_rows <= 8)       { name = "xebit3_dpas_m8_sk4";        sg_m = 8;   wg_n = 2; }
  else if (M_rows <= 16) { name = "xebit3_dpas_m16_sk4";       sg_m = 16;  wg_n = 2; }
  else if (M_rows <= 32) { name = "xebit3_dpas_m32_sk4";       sg_m = 32;  wg_n = 2; }
  else if (M_rows <= 64) { name = "xebit3_dpas_m64_n16_wg16";  sg_m = 64;  wg_n = 16; }
  else if (N <= 5120 && M_rows <= 1024) {
    name = "xebit3_dpas_m128_n16_wg8"; sg_m = 128; wg_n = 8;
  } else {
    name = "xebit3_dpas_m128_n16"; sg_m = 128; wg_n = 16;
  }
  const std::string& chosen_bin = small_sk4 ? x3_decode_binpath : x3_binpath;
  auto& st = state_for(device_index, chosen_bin);
  const auto& k = kernel_obj(st, que.get_context(), name, 12);
  auto ci32_dummy = ci32_dummy_for(xi8.options().dtype(at::kInt), device_index);
  const float* biasp = optional_bias_ptr(bias, N, xi8.device());
  const void* ap = xi8.data_ptr();
  const void* qp = q.data_ptr();
  const void* up = u.data_ptr();
  const void* sxp = sx.data_ptr();
  const void* dp = d.data_ptr();
  const void* op = out.data_ptr();
  const void* cp = ci32_dummy.data_ptr();
  const uint32_t lx = small_sk4 ? 128u : (uint32_t)(wg_n * 16);
  const uint32_t gx = (uint32_t)((N + wg_n * 16 - 1) / (wg_n * 16));
  const uint32_t gy = (uint32_t)((M_rows + sg_m - 1) / sg_m);
  que.submit([&](sycl::handler& h) {
    set_ptr_arg(h, 0, ap);
    set_ptr_arg(h, 1, qp);
    set_ptr_arg(h, 2, up);
    set_ptr_arg(h, 3, sxp);
    set_ptr_arg(h, 4, dp);
    set_ptr_arg(h, 5, biasp);
    set_ptr_arg(h, 6, op);
    set_ptr_arg(h, 7, cp);
    h.set_arg(8, M_rows); h.set_arg(9, N); h.set_arg(10, K); h.set_arg(11, dump_i32);
    h.parallel_for(nd_from_opencl_groups(gx, gy, 1, lx, 1, 1), k);
  });
}

torch::Tensor fwht_dpas_w3a8(torch::Tensor x, torch::Tensor signs, torch::Tensor q, torch::Tensor u,
                             torch::Tensor d, std::optional<torch::Tensor> bias,
                             const std::string& act_binpath, const std::string& x3_binpath,
                             const std::string& x3_decode_binpath, int64_t had_block = 0) {
  const c10::DeviceGuard guard(x.device());
  const int device_index = x.get_device();
  sycl::queue& que = current_queue(device_index);
  check_common_xebit3(q, u, d);
  TORCH_CHECK(x.dim() == 2 && x.is_xpu() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
              "native fwht_dpas_w3a8 requires contiguous rank-2 bf16 XPU input");
  check_same_device(x, q, "q_pack");
  check_int32("M", x.size(0));
  check_int32("K", x.size(1));
  check_int32("N", q.size(1));
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)q.size(1);
  TORCH_CHECK(K == u.size(0) * 64, "x/u K mismatch");
  auto out = torch::empty({M, N}, x.options().dtype(at::kBFloat16));
  if (M == 0) return out;
  auto xi8 = torch::empty({M, K}, x.options().dtype(at::kChar));
  auto sx = torch::empty({M}, x.options().dtype(at::kFloat));
  fwht_actq(x, signs, xi8, sx, act_binpath, had_block);
  check_block2d_surface("int8 activation", xi8.data_ptr(), K, M, K);
  record_input_stream(xi8, device_index);
  record_input_stream(sx, device_index);
  record_input_stream(q, device_index);
  record_input_stream(u, device_index);
  record_input_stream(d, device_index);
  record_optional_stream(bias, device_index);
  launch_xebit3_dpas_kernel(que, device_index, x3_binpath, x3_decode_binpath,
                            xi8, sx, q, u, d, bias, out, M, N, K, 0);
  return out;
}

torch::Tensor digit_dpas_w3a16(torch::Tensor x, torch::Tensor signs, torch::Tensor q, torch::Tensor u,
                               torch::Tensor d, std::optional<torch::Tensor> bias,
                               const std::string& act_binpath, const std::string& x3_binpath,
                               const std::string& x3_decode_binpath, int64_t had_block = 0) {
  const c10::DeviceGuard guard(x.device());
  const int device_index = x.get_device();
  auto& act_st = state_for(device_index, act_binpath);
  sycl::queue& que = current_queue(device_index);
  check_common_xebit3(q, u, d);
  TORCH_CHECK(x.dim() == 2 && x.is_xpu() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
              "native digit_dpas_w3a16 requires contiguous rank-2 bf16 XPU input");
  TORCH_CHECK(signs.dim() == 1 && signs.is_xpu() && signs.scalar_type() == at::kChar && signs.is_contiguous(),
              "signs must be contiguous rank-1 int8 XPU");
  check_same_device(x, signs, "signs");
  check_same_device(x, q, "q_pack");
  const int64_t M = x.size(0), K = x.size(1), N = q.size(1);
  TORCH_CHECK(K == u.size(0) * 64, "x/u K mismatch");
  TORCH_CHECK(signs.numel() == K, "signs length ", signs.numel(), " != K ", K);
  check_int32("2*M", 2 * M);
  check_int32("K", K);
  check_int32("N", N);
  check_aligned("x", x.data_ptr());
  check_aligned("signs", signs.data_ptr());
  auto out = torch::empty({M, N}, x.options().dtype(at::kBFloat16));
  if (M == 0) return out;

  const int block = had_block_of(K, had_block);
  const int64_t M2 = 2 * M;
  auto xi8 = torch::empty({M2, K}, x.options().dtype(at::kChar));
  auto sx = torch::empty({M}, x.options().dtype(at::kFloat));
  check_block2d_surface("int8 activation", xi8.data_ptr(), K, M2, K);

  record_input_stream(x, device_index);
  record_input_stream(signs, device_index);
  record_input_stream(q, device_index);
  record_input_stream(u, device_index);
  record_input_stream(d, device_index);
  record_optional_stream(bias, device_index);
  record_input_stream(xi8, device_index);
  record_input_stream(sx, device_index);

  const auto& k_act = kernel_obj(
      act_st, que.get_context(), block == 128 ? "fused_fwht128_actq16" : "fused_fwht64_actq16", 5);
  {
    const void* xp = x.data_ptr();
    const void* sp = signs.data_ptr();
    const void* xip = xi8.data_ptr();
    const void* sxp = sx.data_ptr();
    const int k32 = (int)K;
    que.submit([&](sycl::handler& h) {
      set_ptr_arg(h, 0, xp);
      set_ptr_arg(h, 1, sp);
      set_ptr_arg(h, 2, xip);
      set_ptr_arg(h, 3, sxp);
      h.set_arg(4, k32);
      h.parallel_for(nd_from_opencl_groups((uint32_t)M, 1, 1, 256, 1, 1), k_act);
    });
  }
  launch_xebit3_dpas_kernel(que, device_index, x3_binpath, x3_decode_binpath,
                            xi8, sx, q, u, d, bias, out, (int)M2, (int)N, (int)K, 2);
  return out;
}

// Grouped routed-expert W4A16: one output row per (token, slot) pair.  Pair p
// reads x row p / in_div and the packed weights of expert ids[p].  Routing is
// read on the device: the launch shape depends only on (pairs, N).
torch::Tensor moe_pair(torch::Tensor x, torch::Tensor signs, torch::Tensor q, torch::Tensor u, torch::Tensor d,
                       std::optional<torch::Tensor> bias, torch::Tensor ids, int64_t in_div, bool out_f32,
                       const std::string& binpath, int64_t had_block = 0) {
  const c10::DeviceGuard guard(x.device());
  const int device_index = x.get_device();
  auto& st = state_for(device_index, binpath);
  sycl::queue& que = current_queue(device_index);
  TORCH_CHECK(x.dim() == 2 && x.is_xpu() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
              "native moe_pair requires a contiguous rank-2 bf16 XPU input");
  TORCH_CHECK(signs.dim() == 1 && signs.is_xpu() && signs.scalar_type() == at::kChar && signs.is_contiguous(),
              "signs must be contiguous rank-1 int8 XPU");
  TORCH_CHECK(q.dim() == 3 && u.dim() == 3 && d.dim() == 2, "moe q/u/d must be rank 3/3/2");
  TORCH_CHECK(q.is_xpu() && u.is_xpu() && d.is_xpu(), "packed tensors must be XPU tensors");
  TORCH_CHECK(q.is_contiguous() && u.is_contiguous() && d.is_contiguous(), "packed tensors must be contiguous");
  TORCH_CHECK(q.scalar_type() == at::kInt && u.scalar_type() == at::kShort && d.scalar_type() == at::kFloat,
              "moe packed dtypes must be int32/int16/fp32");
  TORCH_CHECK(ids.dim() == 1 && ids.is_xpu() && ids.scalar_type() == at::kInt && ids.is_contiguous(),
              "expert ids must be a contiguous rank-1 int32 XPU tensor");
  check_same_device(x, signs, "signs");
  check_same_device(x, q, "q_pack");
  check_same_device(x, u, "u_pack");
  check_same_device(x, d, "d_row");
  check_same_device(x, ids, "expert_ids");
  const int64_t K = x.size(1), E = d.size(0), N = d.size(1), P = ids.size(0);
  const int block = had_block_of(K, had_block);
  TORCH_CHECK(signs.numel() == K, "signs length ", signs.numel(), " != K ", K);
  TORCH_CHECK(E > 0, "empty expert table (E == 0)");
  TORCH_CHECK(q.size(0) == E && q.size(1) == K / 8 && q.size(2) == N, "moe q_pack shape mismatch");
  TORCH_CHECK(u.size(0) == E && u.size(1) == K / 64 && u.size(2) == N, "moe u_pack shape mismatch");
  TORCH_CHECK(in_div > 0 && P == x.size(0) * in_div, "pairs ", P, " != rows ", x.size(0), " * in_div ", in_div);
  check_int32("N", N);
  check_int32("K", K);
  check_int32("E", E);
  check_int32("in_div", in_div);
  check_int32("pairs", P);
  check_packed_weight_surface(q.data_ptr(), K / 8, N);
  TORCH_CHECK((K / 8) * N * 4 % 64 == 0, "per-expert q_pack stride is not a multiple of 64 B");
  check_aligned("x", x.data_ptr());
  check_aligned("signs", signs.data_ptr());
  check_aligned("q_pack", q.data_ptr());
  check_aligned("u_pack", u.data_ptr());
  check_aligned("d_row", d.data_ptr());
  check_aligned("expert_ids", ids.data_ptr());
  const float* biasp = nullptr;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_xpu() && bias->scalar_type() == at::kFloat && bias->is_contiguous() &&
                    bias->dim() == 2 && bias->size(0) == E && bias->size(1) == N,
                "moe bias_corr must be a contiguous fp32 XPU tensor [E,N]");
    TORCH_CHECK(bias->device() == x.device(), "bias_corr must be on the same XPU device as the input");
    check_aligned("bias_corr", bias->data_ptr());
    biasp = reinterpret_cast<const float*>(bias->data_ptr());
  }
  auto out = torch::empty({P, N}, x.options().dtype(out_f32 ? at::kFloat : at::kBFloat16));
  if (P == 0) return out;
  const std::string name = std::string("hf_moe_pair_had") + std::to_string(block) + (out_f32 ? "_f32" : "_bf16");
  const auto& k = kernel_obj(st, que.get_context(), name, 12);
  record_input_stream(x, device_index);
  record_input_stream(signs, device_index);
  record_input_stream(q, device_index);
  record_input_stream(u, device_index);
  record_input_stream(d, device_index);
  record_input_stream(ids, device_index);
  record_optional_stream(bias, device_index);
  const void* xp = x.data_ptr();
  const void* sp = signs.data_ptr();
  const void* qp = q.data_ptr();
  const void* up = u.data_ptr();
  const void* dp = d.data_ptr();
  const void* ip = ids.data_ptr();
  const void* op = out.data_ptr();
  const int n32 = (int)N, k32 = (int)K, e32 = (int)E, div32 = (int)in_div;
  const uint32_t gx = (uint32_t)((N + 31) / 32), gy = (uint32_t)P;
  que.submit([&](sycl::handler& h) {
    set_ptr_arg(h, 0, xp);
    set_ptr_arg(h, 1, sp);
    set_ptr_arg(h, 2, qp);
    set_ptr_arg(h, 3, up);
    set_ptr_arg(h, 4, dp);
    set_ptr_arg(h, 5, biasp);
    set_ptr_arg(h, 6, ip);
    set_ptr_arg(h, 7, op);
    h.set_arg(8, n32); h.set_arg(9, k32); h.set_arg(10, e32); h.set_arg(11, div32);
    h.parallel_for(nd_from_opencl_groups(gx, gy, 1, 128, 1, 1), k);
  });
  return out;
}

// ---------------------------------------------------------------------------
// Grouped-by-expert prefill.  All routing work happens on the device, in
// launches whose shapes depend only on (pairs, E, N, K), so a captured graph
// follows new routes on replay.  Scratch is allocated per call on the current
// stream (and from the capture pool while a graph records).
// ---------------------------------------------------------------------------
template <typename SetArgs>
void submit_nd(sycl::queue& que, const sycl::kernel& k, size_t gx, size_t gy, size_t lx, SetArgs&& set_args) {
  que.submit([&](sycl::handler& h) {
    set_args(h);
    h.parallel_for(nd_from_opencl_groups((uint32_t)gx, (uint32_t)gy, 1, (uint32_t)lx, 1, 1), k);
  });
}

int64_t moe_max_tiles(int64_t pairs, int64_t buckets) {
  // sum over buckets of ceil(count / rows) <= pairs / rows + (non-empty buckets)
  return std::min(pairs, pairs / kMoeTileRows + std::min(buckets, pairs));
}

// The tile kernel uses the bucket buffers as activation, expert and output
// addresses and does not bounds-check them.  They are therefore only reachable
// through this capsule: Python can neither read, build nor replace them, and
// moe_tile accepts them only for the (pairs, E, device) they were built for.
struct GroupedBuckets {
  torch::Tensor perm, tiles, ntiles;
  int64_t pairs, num_experts;
  int device_index;
};

constexpr const char* kBucketsName = "hf_int4_g16.GroupedBucketDescriptor";

const GroupedBuckets& grouped_buckets(const pybind11::capsule& capsule) {
  TORCH_CHECK(PyCapsule_IsValid(capsule.ptr(), kBucketsName),
              "buckets must be the GroupedBucketDescriptor returned by moe_bucket");
  return *static_cast<const GroupedBuckets*>(PyCapsule_GetPointer(capsule.ptr(), kBucketsName));
}

// Copies for tests and benchmarks; writing to them cannot change the descriptor.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> moe_bucket_snapshot(const pybind11::capsule& capsule) {
  const auto& b = grouped_buckets(capsule);
  const c10::DeviceGuard guard(b.perm.device());
  return {b.perm.clone(), b.tiles.clone(), b.ntiles.clone()};
}

pybind11::capsule moe_bucket(torch::Tensor ids, int64_t E, const std::string& binpath) {
  TORCH_CHECK(ids.dim() == 1 && ids.is_xpu() && ids.scalar_type() == at::kInt && ids.is_contiguous(),
              "expert ids must be a contiguous rank-1 int32 XPU tensor");
  check_aligned("expert_ids", ids.data_ptr());
  const c10::DeviceGuard guard(ids.device());
  const int device_index = ids.get_device();
  auto& st = state_for(device_index, binpath);
  sycl::queue& que = current_queue(device_index);
  const int64_t P = ids.size(0);
  TORCH_CHECK(E > 0, "empty expert table (E == 0)");
  TORCH_CHECK(P > 0 && P <= kInt32Max / 4, "grouped MoE needs 0 < pairs <= 2^29, got ", P);
  check_int32("E + 1", E + 1);
  const int64_t buckets = E + 1;  // the last bucket collects out-of-range ids
  const auto options = ids.options();
  auto counts = torch::empty({buckets}, options);
  auto perm = torch::empty({P}, options);
  auto tiles = torch::empty({moe_max_tiles(P, buckets), 3}, options);
  auto ntiles = torch::empty({1}, options);
  for (const auto* t : {&ids, &counts, &perm, &tiles, &ntiles}) record_input_stream(*t, device_index);
  const void* ip = ids.data_ptr();
  const void* cp = counts.data_ptr();
  const void* pp = perm.data_ptr();
  const void* tp = tiles.data_ptr();
  const void* np = ntiles.data_ptr();
  const int e32 = (int)E, p32 = (int)P, b32 = (int)buckets, rows32 = (int)kMoeTileRows;
  const auto ctx = que.get_context();

  submit_nd(que, kernel_obj(st, ctx, "hf_moe_bucket_zero", 2), (buckets + 15) / 16, 1, 16, [&](sycl::handler& h) {
    set_ptr_arg(h, 0, cp); h.set_arg(1, b32);
  });
  submit_nd(que, kernel_obj(st, ctx, "hf_moe_bucket_count", 4), (P + 15) / 16, 1, 16, [&](sycl::handler& h) {
    set_ptr_arg(h, 0, ip); set_ptr_arg(h, 1, cp); h.set_arg(2, e32); h.set_arg(3, p32);
  });
  submit_nd(que, kernel_obj(st, ctx, "hf_moe_bucket_scan", 5), 1, 1, 1, [&](sycl::handler& h) {
    set_ptr_arg(h, 0, cp); set_ptr_arg(h, 1, tp); set_ptr_arg(h, 2, np); h.set_arg(3, b32); h.set_arg(4, rows32);
  });
  submit_nd(que, kernel_obj(st, ctx, "hf_moe_bucket_scatter", 5), (P + 15) / 16, 1, 16, [&](sycl::handler& h) {
    set_ptr_arg(h, 0, ip); set_ptr_arg(h, 1, cp); set_ptr_arg(h, 2, pp); h.set_arg(3, e32); h.set_arg(4, p32);
  });
  auto owned = std::make_unique<GroupedBuckets>(GroupedBuckets{perm, tiles, ntiles, P, E, device_index});
  pybind11::capsule capsule(static_cast<const void*>(owned.get()), kBucketsName, [](PyObject* o) {
    delete static_cast<GroupedBuckets*>(PyCapsule_GetPointer(o, kBucketsName));
  });
  owned.release();
  return capsule;
}

torch::Tensor moe_rotate(torch::Tensor x, torch::Tensor signs, const std::string& binpath,
                         int64_t had_block = 0) {
  TORCH_CHECK(x.dim() == 2 && x.is_xpu() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
              "native moe_rotate requires a contiguous rank-2 bf16 XPU input");
  TORCH_CHECK(signs.dim() == 1 && signs.is_xpu() && signs.scalar_type() == at::kChar && signs.is_contiguous(),
              "signs must be contiguous rank-1 int8 XPU");
  const c10::DeviceGuard guard(x.device());
  const int device_index = x.get_device();
  auto& st = state_for(device_index, binpath);
  sycl::queue& que = current_queue(device_index);
  check_same_device(x, signs, "signs");
  const int64_t M = x.size(0), K = x.size(1);
  check_int32("M", M);
  check_int32("K", K);
  const int block = had_block_of(K, had_block);
  TORCH_CHECK(signs.numel() == K, "signs length ", signs.numel(), " != K ", K);
  check_aligned("x", x.data_ptr());
  check_aligned("signs", signs.data_ptr());
  auto out = torch::empty({M, K}, x.options().dtype(at::kFloat));
  if (M == 0) return out;
  check_aligned("rotated activation", out.data_ptr());
  const auto& k = kernel_obj(st, que.get_context(), "hf_moe_rotate_had" + std::to_string(block), 4);
  for (const auto* t : {&x, &signs, &out}) record_input_stream(*t, device_index);
  const void* xp = x.data_ptr();
  const void* sp = signs.data_ptr();
  const void* op = out.data_ptr();
  const int k32 = (int)K;
  submit_nd(que, k, 1, M, 128, [&](sycl::handler& h) {
    set_ptr_arg(h, 0, xp); set_ptr_arg(h, 1, sp); set_ptr_arg(h, 2, op); h.set_arg(3, k32);
  });
  return out;
}

torch::Tensor moe_tile(torch::Tensor xr, torch::Tensor q, torch::Tensor u, torch::Tensor d,
                       std::optional<torch::Tensor> bias, const pybind11::capsule& capsule, int64_t in_div,
                       bool out_f32, const std::string& binpath, int64_t had_block = 0) {
  TORCH_CHECK(xr.dim() == 2 && xr.is_xpu() && xr.scalar_type() == at::kFloat && xr.is_contiguous(),
              "native moe_tile requires a contiguous rank-2 fp32 rotated activation");
  TORCH_CHECK(q.dim() == 3 && u.dim() == 3 && d.dim() == 2, "moe q/u/d must be rank 3/3/2");
  TORCH_CHECK(q.is_xpu() && u.is_xpu() && d.is_xpu() && q.is_contiguous() && u.is_contiguous() && d.is_contiguous(),
              "packed tensors must be contiguous XPU tensors");
  TORCH_CHECK(q.scalar_type() == at::kInt && u.scalar_type() == at::kShort && d.scalar_type() == at::kFloat,
              "moe packed dtypes must be int32/int16/fp32");
  const c10::DeviceGuard guard(xr.device());
  const int device_index = xr.get_device();
  auto& st = state_for(device_index, binpath);
  sycl::queue& que = current_queue(device_index);
  const auto& buckets = grouped_buckets(capsule);
  const int64_t K = xr.size(1), E = d.size(0), N = d.size(1), P = buckets.pairs;
  TORCH_CHECK(buckets.device_index == device_index, "bucket descriptor was built on XPU device ",
              buckets.device_index, ", the activation is on device ", device_index);
  TORCH_CHECK(buckets.num_experts == E, "bucket descriptor was built for E=", buckets.num_experts,
              " experts, the expert table has E=", E);
  const int block = had_block_of(K, had_block);
  TORCH_CHECK(E > 0, "empty expert table (E == 0)");
  TORCH_CHECK(q.size(0) == E && q.size(1) == K / 8 && q.size(2) == N, "moe q_pack shape mismatch");
  TORCH_CHECK(u.size(0) == E && u.size(1) == K / 64 && u.size(2) == N, "moe u_pack shape mismatch");
  TORCH_CHECK(in_div > 0 && P == xr.size(0) * in_div, "bucket descriptor was built for ", P,
              " pairs, this batch has rows ", xr.size(0), " * in_div ", in_div);
  const int64_t max_tiles = moe_max_tiles(P, E + 1);
  torch::Tensor perm = buckets.perm, tiles = buckets.tiles, ntiles = buckets.ntiles;  // handles, no copy
  check_same_device(xr, q, "q_pack");
  check_same_device(xr, u, "u_pack");
  check_same_device(xr, d, "d_row");
  check_int32("N", N);
  check_int32("K", K);
  check_int32("E", E);
  check_int32("in_div", in_div);
  check_packed_weight_surface(q.data_ptr(), K / 8, N);
  TORCH_CHECK((K / 8) * N * 4 % 64 == 0, "per-expert q_pack stride is not a multiple of 64 B");
  check_aligned("rotated activation", xr.data_ptr());
  check_aligned("u_pack", u.data_ptr());
  check_aligned("d_row", d.data_ptr());
  const float* biasp = nullptr;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_xpu() && bias->scalar_type() == at::kFloat && bias->is_contiguous() &&
                    bias->dim() == 2 && bias->size(0) == E && bias->size(1) == N,
                "moe bias_corr must be a contiguous fp32 XPU tensor [E,N]");
    check_same_device(xr, *bias, "bias_corr");
    check_aligned("bias_corr", bias->data_ptr());
    biasp = reinterpret_cast<const float*>(bias->data_ptr());
  }
  auto out = torch::empty({P, N}, xr.options().dtype(out_f32 ? at::kFloat : at::kBFloat16));
  const std::string name = std::string("hf_moe_tile_had") + std::to_string(block) + (out_f32 ? "_f32" : "_bf16");
  const auto& k = kernel_obj(st, que.get_context(), name, 13);
  for (const auto* t : {&xr, &q, &u, &d, &perm, &tiles, &ntiles}) record_input_stream(*t, device_index);
  record_optional_stream(bias, device_index);
  const void* xp = xr.data_ptr();
  const void* qp = q.data_ptr();
  const void* up = u.data_ptr();
  const void* dp = d.data_ptr();
  const void* pp = perm.data_ptr();
  const void* tp = tiles.data_ptr();
  const void* np = ntiles.data_ptr();
  const void* op = out.data_ptr();
  const int n32 = (int)N, k32 = (int)K, e32 = (int)E, div32 = (int)in_div;
  submit_nd(que, k, (N + 31) / 32, max_tiles, 128, [&](sycl::handler& h) {
    set_ptr_arg(h, 0, xp);
    set_ptr_arg(h, 1, qp);
    set_ptr_arg(h, 2, up);
    set_ptr_arg(h, 3, dp);
    set_ptr_arg(h, 4, biasp);
    set_ptr_arg(h, 5, pp);
    set_ptr_arg(h, 6, tp);
    set_ptr_arg(h, 7, np);
    set_ptr_arg(h, 8, op);
    h.set_arg(9, n32); h.set_arg(10, k32); h.set_arg(11, e32); h.set_arg(12, div32);
  });
  return out;
}

torch::Tensor moe_dpas_grouped(torch::Tensor x, torch::Tensor signs, torch::Tensor q, torch::Tensor u,
                               torch::Tensor d, std::optional<torch::Tensor> bias, pybind11::capsule capsule,
                               int64_t in_div, bool out_f32, const std::string& binpath, int64_t had_block = 0) {
  const auto& buckets = grouped_buckets(capsule);
  TORCH_CHECK(x.dim() == 2 && x.is_xpu() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
              "native moe_dpas_grouped requires contiguous rank-2 bf16 XPU input");
  TORCH_CHECK(signs.dim() == 1 && signs.is_xpu() && signs.scalar_type() == at::kChar && signs.is_contiguous(),
              "signs must be contiguous rank-1 int8 XPU");
  TORCH_CHECK(q.dim() == 3 && u.dim() == 3 && d.dim() == 2, "moe q/u/d must be rank 3/3/2");
  TORCH_CHECK(q.is_xpu() && u.is_xpu() && d.is_xpu(), "packed tensors must be XPU tensors");
  TORCH_CHECK(q.is_contiguous() && u.is_contiguous() && d.is_contiguous(), "packed tensors must be contiguous");
  TORCH_CHECK(q.scalar_type() == at::kInt && u.scalar_type() == at::kShort && d.scalar_type() == at::kFloat,
              "moe packed dtypes must be int32/int16/fp32");
  const c10::DeviceGuard guard(x.device());
  const int device_index = x.get_device();
  auto& st = state_for(device_index, binpath);
  sycl::queue& que = current_queue(device_index);
  const int64_t K = x.size(1), E = d.size(0), N = d.size(1), P = buckets.pairs;
  TORCH_CHECK(buckets.device_index == device_index, "bucket descriptor belongs to xpu:", buckets.device_index,
              " but input is on xpu:", device_index);
  TORCH_CHECK(buckets.num_experts == E, "bucket descriptor was built for E=", buckets.num_experts,
              " experts, the expert table has E=", E);
  const int block = had_block_of(K, had_block);
  TORCH_CHECK(K <= kNativeKMax, "moe_dpas_grouped requires K<=", kNativeKMax);
  TORCH_CHECK(signs.numel() == K, "signs length ", signs.numel(), " != K ", K);
  TORCH_CHECK(E > 0, "empty expert table (E == 0)");
  TORCH_CHECK(q.size(0) == E && q.size(1) == K / 8 && q.size(2) == N, "moe q_pack shape mismatch");
  TORCH_CHECK(u.size(0) == E && u.size(1) == K / 64 && u.size(2) == N, "moe u_pack shape mismatch");
  TORCH_CHECK(in_div > 0 && P == x.size(0) * in_div, "bucket descriptor was built for ", P,
              " pairs, this batch has rows ", x.size(0), " * in_div ", in_div);
  check_same_device(x, signs, "signs");
  check_same_device(x, q, "q_pack");
  check_same_device(x, u, "u_pack");
  check_same_device(x, d, "d_row");
  check_int32("2*P", 2 * P);
  check_int32("N", N);
  check_int32("K", K);
  check_int32("E", E);
  check_int32("in_div", in_div);
  check_packed_weight_surface(q.data_ptr(), K / 8, N);
  TORCH_CHECK((K / 8) * N * 4 % 64 == 0, "per-expert q_pack stride is not a multiple of 64 B");
  check_aligned("x", x.data_ptr());
  check_aligned("signs", signs.data_ptr());
  check_aligned("u_pack", u.data_ptr());
  check_aligned("d_row", d.data_ptr());
  const float* biasp = nullptr;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_xpu() && bias->scalar_type() == at::kFloat && bias->is_contiguous() &&
                    bias->dim() == 2 && bias->size(0) == E && bias->size(1) == N,
                "moe bias_corr must be a contiguous fp32 XPU tensor [E,N]");
    check_same_device(x, *bias, "bias_corr");
    check_aligned("bias_corr", bias->data_ptr());
    biasp = reinterpret_cast<const float*>(bias->data_ptr());
  }

  const int64_t max_tiles = moe_max_tiles(P, E + 1);
  torch::Tensor perm = buckets.perm, tiles = buckets.tiles, ntiles = buckets.ntiles;
  auto xi8 = torch::empty({2 * P, K}, x.options().dtype(at::kChar));
  auto sx = torch::empty({P}, x.options().dtype(at::kFloat));
  auto out = torch::empty({P, N}, x.options().dtype(out_f32 ? at::kFloat : at::kBFloat16));
  check_block2d_surface("moe int8 activation", xi8.data_ptr(), K, 2 * P, K);

  for (const auto* t : {&x, &signs, &q, &u, &d, &perm, &tiles, &ntiles, &xi8, &sx}) {
    record_input_stream(*t, device_index);
  }
  record_optional_stream(bias, device_index);

  const auto& k_tile = kernel_obj(
      st, que.get_context(), out_f32 ? "hf_moe_dpas_tile_f32" : "hf_moe_dpas_tile_bf16", 14);

  const void* xp = x.data_ptr();
  const void* sp = signs.data_ptr();
  const void* pp = perm.data_ptr();
  const void* xip = xi8.data_ptr();
  const void* sxp = sx.data_ptr();
  const void* qp = q.data_ptr();
  const void* up = u.data_ptr();
  const void* dp = d.data_ptr();
  const void* tp = tiles.data_ptr();
  const void* np = ntiles.data_ptr();
  const void* op = out.data_ptr();
  const int p32 = (int)P, n32 = (int)N, k32 = (int)K, e32 = (int)E, div32 = (int)in_div;

  if (in_div > 1) {
    const int64_t M_in = x.size(0);
    auto xi8_in = torch::empty({2 * M_in, K}, x.options().dtype(at::kChar));
    auto sx_in = torch::empty({M_in}, x.options().dtype(at::kFloat));
    record_input_stream(xi8_in, device_index);
    record_input_stream(sx_in, device_index);
    const void* xip_in = xi8_in.data_ptr();
    const void* sxp_in = sx_in.data_ptr();
    const auto& k_act1 = kernel_obj(
        st, que.get_context(), block == 128 ? "fused_fwht128_actq16" : "fused_fwht64_actq16", 5);
    submit_nd(que, k_act1, (size_t)M_in, 1, 256, [&](sycl::handler& h) {
      set_ptr_arg(h, 0, xp);
      set_ptr_arg(h, 1, sp);
      set_ptr_arg(h, 2, xip_in);
      set_ptr_arg(h, 3, sxp_in);
      h.set_arg(4, k32);
    });
    const auto& k_scat = kernel_obj(st, que.get_context(), "hf_moe_i8_scatter", 7);
    submit_nd(que, k_scat, (size_t)P, 1, 128, [&](sycl::handler& h) {
      set_ptr_arg(h, 0, xip_in);
      set_ptr_arg(h, 1, sxp_in);
      set_ptr_arg(h, 2, pp);
      set_ptr_arg(h, 3, xip);
      set_ptr_arg(h, 4, sxp);
      h.set_arg(5, k32);
      h.set_arg(6, div32);
    });
  } else {
    const auto& k_act = kernel_obj(
        st, que.get_context(), block == 128 ? "hf_moe_actq16_scatter_had128" : "hf_moe_actq16_scatter_had64", 7);
    submit_nd(que, k_act, (size_t)P, 1, 256, [&](sycl::handler& h) {
      set_ptr_arg(h, 0, xp);
      set_ptr_arg(h, 1, sp);
      set_ptr_arg(h, 2, pp);
      set_ptr_arg(h, 3, xip);
      set_ptr_arg(h, 4, sxp);
      h.set_arg(5, k32);
      h.set_arg(6, div32);
    });
  }

  submit_nd(que, k_tile, (size_t)max_tiles, (size_t)((N + 127) / 128), 128, [&](sycl::handler& h) {
    set_ptr_arg(h, 0, xip);
    set_ptr_arg(h, 1, sxp);
    set_ptr_arg(h, 2, qp);
    set_ptr_arg(h, 3, up);
    set_ptr_arg(h, 4, dp);
    set_ptr_arg(h, 5, biasp);
    set_ptr_arg(h, 6, pp);
    set_ptr_arg(h, 7, tp);
    set_ptr_arg(h, 8, np);
    set_ptr_arg(h, 9, op);
    h.set_arg(10, p32); h.set_arg(11, n32); h.set_arg(12, k32); h.set_arg(13, e32);
  });
  return out;
}


torch::Tensor tq_decode_xmx(
    torch::Tensor query,
    torch::Tensor kv_cache,
    torch::Tensor block_table,
    torch::Tensor seq_lens,
    std::optional<torch::Tensor> centroids,
    double attn_scale,
    int64_t num_splits,
    int64_t sliding_window,
    double softcap,
    bool key_fp8,
    bool norm_correction,
    int64_t out_dtype_code,
    const std::string& binpath
) {
  TORCH_CHECK(query.dim() == 3 && query.is_xpu() && query.is_contiguous(),
              "tq_decode_xmx requires contiguous rank-3 XPU query [B, Hq, D]");
  int q_dtype = -1;
  if (query.scalar_type() == at::kBFloat16) q_dtype = 0;
  else if (query.scalar_type() == at::kHalf) q_dtype = 1;
  else if (query.scalar_type() == at::kFloat) q_dtype = 2;
  else TORCH_CHECK(false, "tq_decode_xmx query must be bf16, fp16, or fp32");

  TORCH_CHECK(kv_cache.dim() == 4 && kv_cache.is_xpu() && kv_cache.scalar_type() == at::kByte &&
                  kv_cache.stride(3) == 1,
              "tq_decode_xmx kv_cache must be 4D uint8 XPU with contiguous slot dim");
  TORCH_CHECK(block_table.dim() == 2 && block_table.is_xpu() && block_table.scalar_type() == at::kInt &&
                  block_table.is_contiguous(),
              "tq_decode_xmx block_table must be contiguous rank-2 int32 XPU");
  TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.is_xpu() && seq_lens.scalar_type() == at::kInt &&
                  seq_lens.is_contiguous(),
              "tq_decode_xmx seq_lens must be contiguous rank-1 int32 XPU");
  check_same_device(query, kv_cache, "kv_cache");
  check_same_device(query, block_table, "block_table");
  check_same_device(query, seq_lens, "seq_lens");

  const int64_t B = query.size(0), Hq = query.size(1), D = query.size(2);
  const int64_t block_size = kv_cache.size(1), Hk = kv_cache.size(2);
  TORCH_CHECK(D == 128 || D == 256 || D == 512, "tq_decode_xmx supports D in {128,256,512}, got ", D);
  TORCH_CHECK(Hk > 0 && Hq % Hk == 0, "Hq must be a positive multiple of Hk");
  const int64_t G = Hq / Hk;
  TORCH_CHECK(G >= 1 && G <= 16, "tq_decode_xmx supports G in [1..16], got ", G);
  TORCH_CHECK(num_splits >= 1 && num_splits <= 256, "invalid num_splits ", num_splits);
  TORCH_CHECK(block_table.size(0) == B && seq_lens.size(0) == B, "batch size mismatch");
  const int64_t align = key_fp8 ? 4 : 2;
  TORCH_CHECK(reinterpret_cast<uintptr_t>(kv_cache.data_ptr()) % align == 0 &&
                  kv_cache.stride(0) % align == 0 && kv_cache.stride(1) % align == 0 &&
                  kv_cache.stride(2) % align == 0,
              "kv_cache base/strides must be ", align, "-byte aligned");
  const float* centp = nullptr;
  if (!key_fp8) {
    TORCH_CHECK(centroids.has_value() && centroids->defined() && centroids->is_xpu() &&
                    centroids->scalar_type() == at::kFloat && centroids->is_contiguous() &&
                    centroids->numel() == 16,
                "4bit_nc requires contiguous fp32 centroids[16]");
    check_same_device(query, *centroids, "centroids");
    centp = reinterpret_cast<const float*>(centroids->data_ptr());
  }

  const c10::DeviceGuard guard(query.device());
  const int device_index = query.get_device();
  auto& st = state_for(device_index, binpath);
  sycl::queue& que = current_queue(device_index);

  auto out_scalar = (out_dtype_code == 1) ? at::kHalf : at::kBFloat16;
  auto out = torch::empty({B, Hq, D}, query.options().dtype(out_scalar));
  if (B == 0) return out;

  auto mid_o = torch::empty({B, Hq, num_splits, D + 1}, query.options().dtype(at::kFloat));
  for (const auto* t : {&query, &kv_cache, &block_table, &seq_lens, &mid_o}) {
    record_input_stream(*t, device_index);
  }
  record_optional_stream(centroids, device_index);

  const int nsg = (int)(D / 64);
  const int64_t num_gt = (G + 7) / 8;
  const int64_t s_qb = query.stride(0), s_qh = query.stride(1);
  const int64_t s_cb = kv_cache.stride(0), s_cp = kv_cache.stride(1), s_ch = kv_cache.stride(2);
  const int64_t s_bt = block_table.stride(0);
  const int64_t s_mb = mid_o.stride(0), s_mh = mid_o.stride(1), s_ms = mid_o.stride(2);
  const int hk32 = (int)Hk, g32 = (int)G, bs32 = (int)block_size, ns32 = (int)num_splits;
  const int win32 = (int)(sliding_window > 0 ? sliding_window : 0);
  const float scale_f = (float)attn_scale, sc_f = (float)softcap;
  const void* qp = query.data_ptr();
  const void* kvp = kv_cache.data_ptr();
  const void* btp = block_table.data_ptr();
  const void* slp = seq_lens.data_ptr();
  const void* mop = mid_o.data_ptr();
  const void* outp = out.data_ptr();

  if (key_fp8) {
    const std::string kname = "hf_tq_decode_k8v4_d" + std::to_string(D);
    const auto& k1 = kernel_obj(st, que.get_context(), kname, 22);
    submit_nd(que, k1, (size_t)num_splits, (size_t)(B * Hk * num_gt), (size_t)(nsg * 16),
              [&](sycl::handler& h) {
                set_ptr_arg(h, 0, qp);
                set_ptr_arg(h, 1, kvp);
                set_ptr_arg(h, 2, btp);
                set_ptr_arg(h, 3, slp);
                set_ptr_arg(h, 4, mop);
                h.set_arg(5, s_qb); h.set_arg(6, s_qh);
                h.set_arg(7, s_cb); h.set_arg(8, s_cp); h.set_arg(9, s_ch);
                h.set_arg(10, s_bt);
                h.set_arg(11, s_mb); h.set_arg(12, s_mh); h.set_arg(13, s_ms);
                h.set_arg(14, hk32); h.set_arg(15, g32); h.set_arg(16, bs32); h.set_arg(17, ns32);
                h.set_arg(18, win32); h.set_arg(19, scale_f); h.set_arg(20, sc_f); h.set_arg(21, q_dtype);
              });
  } else {
    const std::string kname = "hf_tq_decode_4bit_d" + std::to_string(D);
    const auto& k1 = kernel_obj(st, que.get_context(), kname, 24);
    const int nc32 = norm_correction ? 1 : 0;
    submit_nd(que, k1, (size_t)num_splits, (size_t)(B * Hk * num_gt), (size_t)(nsg * 16),
              [&](sycl::handler& h) {
                set_ptr_arg(h, 0, qp);
                set_ptr_arg(h, 1, kvp);
                set_ptr_arg(h, 2, btp);
                set_ptr_arg(h, 3, slp);
                set_ptr_arg(h, 4, centp);
                set_ptr_arg(h, 5, mop);
                h.set_arg(6, s_qb); h.set_arg(7, s_qh);
                h.set_arg(8, s_cb); h.set_arg(9, s_cp); h.set_arg(10, s_ch);
                h.set_arg(11, s_bt);
                h.set_arg(12, s_mb); h.set_arg(13, s_mh); h.set_arg(14, s_ms);
                h.set_arg(15, hk32); h.set_arg(16, g32); h.set_arg(17, bs32); h.set_arg(18, ns32);
                h.set_arg(19, win32); h.set_arg(20, scale_f); h.set_arg(21, sc_f);
                h.set_arg(22, q_dtype); h.set_arg(23, nc32);
              });
  }

  const auto& k2 = kernel_obj(st, que.get_context(), "hf_tq_decode_stage2", 12);
  const int b32 = (int)B, hq32 = (int)Hq, d32 = (int)D, od32 = (int)out_dtype_code;
  submit_nd(que, k2, (size_t)Hq, (size_t)B, 128, [&](sycl::handler& h) {
    set_ptr_arg(h, 0, mop);
    set_ptr_arg(h, 1, outp);
    set_ptr_arg(h, 2, slp);
    h.set_arg(3, s_mb); h.set_arg(4, s_mh); h.set_arg(5, s_ms);
    h.set_arg(6, b32); h.set_arg(7, hq32); h.set_arg(8, d32); h.set_arg(9, ns32);
    h.set_arg(10, win32); h.set_arg(11, od32);
  });
  return out;
}

void tq_dequant_native(
    torch::Tensor kv_cache,
    torch::Tensor block_table_row,
    std::optional<torch::Tensor> centroids,
    torch::Tensor k_out,
    torch::Tensor v_out,
    int64_t n_deq,
    int64_t blk0,
    bool key_fp8,
    bool norm_correction,
    const std::string& binpath
) {
  TORCH_CHECK(kv_cache.dim() == 4 && kv_cache.is_xpu() && kv_cache.scalar_type() == at::kByte &&
                  kv_cache.stride(3) == 1,
              "kv_cache must be 4D uint8 XPU");
  TORCH_CHECK(block_table_row.is_xpu() && block_table_row.scalar_type() == at::kInt &&
                  block_table_row.is_contiguous(),
              "block_table_row must be contiguous int32 XPU");
  TORCH_CHECK(k_out.dim() == 3 && v_out.dim() == 3 && k_out.is_xpu() && v_out.is_xpu() &&
                  k_out.is_contiguous() && v_out.is_contiguous() && k_out.sizes() == v_out.sizes() &&
                  k_out.scalar_type() == v_out.scalar_type(),
              "k_out/v_out must be matching contiguous rank-3 [Hk, n_deq, D] XPU tensors");
  int out_dtype = -1;
  if (k_out.scalar_type() == at::kBFloat16) out_dtype = 0;
  else if (k_out.scalar_type() == at::kHalf) out_dtype = 1;
  else TORCH_CHECK(false, "tq_dequant_native supports bf16 or fp16 outputs");

  const int64_t Hk = k_out.size(0), D = k_out.size(2);
  const int64_t block_size = kv_cache.size(1);
  TORCH_CHECK(k_out.size(1) == n_deq && D % 2 == 0, "n_deq/D mismatch");
  if (n_deq == 0) return;

  const c10::DeviceGuard guard(kv_cache.device());
  const int device_index = kv_cache.get_device();
  auto& st = state_for(device_index, binpath);
  sycl::queue& que = current_queue(device_index);

  for (const auto* t : {&kv_cache, &block_table_row, &k_out, &v_out}) {
    record_input_stream(*t, device_index);
  }
  record_optional_stream(centroids, device_index);

  const void* kvp = kv_cache.data_ptr();
  const void* btp = block_table_row.data_ptr();
  const void* kop = k_out.data_ptr();
  const void* vop = v_out.data_ptr();
  const int64_t s_cb = kv_cache.stride(0), s_cp = kv_cache.stride(1), s_ch = kv_cache.stride(2);
  const int nd32 = (int)n_deq, hk32 = (int)Hk, d32 = (int)D, bs32 = (int)block_size, b032 = (int)blk0;

  if (key_fp8) {
    const auto& k = kernel_obj(st, que.get_context(), "hf_tq_dequant_k8v4_bf16", 13);
    submit_nd(que, k, (size_t)n_deq, (size_t)Hk, 64, [&](sycl::handler& h) {
      set_ptr_arg(h, 0, kvp);
      set_ptr_arg(h, 1, btp);
      set_ptr_arg(h, 2, kop);
      set_ptr_arg(h, 3, vop);
      h.set_arg(4, s_cb); h.set_arg(5, s_cp); h.set_arg(6, s_ch);
      h.set_arg(7, nd32); h.set_arg(8, hk32); h.set_arg(9, d32); h.set_arg(10, bs32);
      h.set_arg(11, b032); h.set_arg(12, out_dtype);
    });
  } else {
    TORCH_CHECK(centroids.has_value() && centroids->defined() && centroids->is_xpu() &&
                    centroids->scalar_type() == at::kFloat && centroids->is_contiguous() &&
                    centroids->numel() == 16,
                "4bit dequant requires centroids[16]");
    const void* cp = centroids->data_ptr();
    const int nc32 = norm_correction ? 1 : 0;
    const auto& k = kernel_obj(st, que.get_context(), "hf_tq_dequant_4bit_bf16", 15);
    submit_nd(que, k, (size_t)n_deq, (size_t)Hk, 64, [&](sycl::handler& h) {
      set_ptr_arg(h, 0, kvp);
      set_ptr_arg(h, 1, btp);
      set_ptr_arg(h, 2, cp);
      set_ptr_arg(h, 3, kop);
      set_ptr_arg(h, 4, vop);
      h.set_arg(5, s_cb); h.set_arg(6, s_cp); h.set_arg(7, s_ch);
      h.set_arg(8, nd32); h.set_arg(9, hk32); h.set_arg(10, d32); h.set_arg(11, bs32);
      h.set_arg(12, b032); h.set_arg(13, nc32); h.set_arg(14, out_dtype);
    });
  }
}

std::tuple<torch::Tensor, torch::Tensor> tq_row_softmax_inplace(
    torch::Tensor scores, double scale, double softcap,
    int64_t causal_qt, int64_t causal_base, const std::string& binpath
) {
  TORCH_CHECK(scores.is_xpu() && scores.is_contiguous() && scores.dim() >= 2,
              "scores must be contiguous >=2D XPU");
  int dtype = -1;
  if (scores.scalar_type() == at::kBFloat16) dtype = 0;
  else if (scores.scalar_type() == at::kHalf) dtype = 1;
  else TORCH_CHECK(false, "scores must be bf16 or fp16");

  const int64_t KT = scores.size(-1);
  const int64_t R = scores.numel() / KT;
  const c10::DeviceGuard guard(scores.device());
  const int device_index = scores.get_device();
  auto& st = state_for(device_index, binpath);
  sycl::queue& que = current_queue(device_index);

  auto cm = torch::empty({R}, scores.options().dtype(at::kFloat));
  auto lc = torch::empty({R}, scores.options().dtype(at::kFloat));
  if (R == 0 || KT == 0) return {cm, lc};
  record_input_stream(scores, device_index);
  record_input_stream(cm, device_index);
  record_input_stream(lc, device_index);
  const auto& k = kernel_obj(st, que.get_context(), "hf_tq_row_softmax_bf16", 10);
  const void* sp = scores.data_ptr();
  const void* cmp = cm.data_ptr();
  const void* lcp = lc.data_ptr();
  const int r32 = (int)R, kt32 = (int)KT;
  const float sc_f = (float)scale, cap_f = (float)softcap;
  const int cqt32 = (int)causal_qt, cb32 = (int)causal_base;
  submit_nd(que, k, (size_t)R, 1, 256, [&](sycl::handler& h) {
    set_ptr_arg(h, 0, sp);
    set_ptr_arg(h, 1, cmp);
    set_ptr_arg(h, 2, lcp);
    h.set_arg(3, r32); h.set_arg(4, kt32);
    h.set_arg(5, sc_f); h.set_arg(6, cap_f); h.set_arg(7, dtype);
    h.set_arg(8, cqt32); h.set_arg(9, cb32);
  });
  return {cm, lc};
}

void tq_lse_merge_inplace(
    torch::Tensor oc, torch::Tensor cm, torch::Tensor lc,
    torch::Tensor o_acc, torch::Tensor m_acc, torch::Tensor l_acc,
    const std::string& binpath
) {
  TORCH_CHECK(oc.is_xpu() && oc.is_contiguous() && o_acc.is_xpu() && o_acc.is_contiguous(),
              "oc and o_acc must be contiguous XPU");
  TORCH_CHECK(cm.is_contiguous() && lc.is_contiguous() && m_acc.is_contiguous() && l_acc.is_contiguous(),
              "cm/lc/m_acc/l_acc must be contiguous");
  int in_dtype = -1;
  if (oc.scalar_type() == at::kBFloat16) in_dtype = 0;
  else if (oc.scalar_type() == at::kHalf) in_dtype = 1;
  else TORCH_CHECK(false, "oc must be bf16 or fp16");

  const int64_t D = o_acc.size(-1);
  const int64_t R = o_acc.numel() / D;
  TORCH_CHECK(oc.numel() == o_acc.numel() && cm.numel() == R && lc.numel() == R &&
                  m_acc.numel() == R && l_acc.numel() == R,
              "tq_lse_merge_inplace shape mismatch");
  if (R == 0 || D == 0) return;

  const c10::DeviceGuard guard(oc.device());
  const int device_index = oc.get_device();
  auto& st = state_for(device_index, binpath);
  sycl::queue& que = current_queue(device_index);
  for (const auto* t : {&oc, &cm, &lc, &o_acc, &m_acc, &l_acc}) {
    record_input_stream(*t, device_index);
  }
  const auto& k = kernel_obj(st, que.get_context(), "hf_tq_lse_merge_bf16", 9);
  const void* ocp = oc.data_ptr();
  const void* cmp = cm.data_ptr();
  const void* lcp = lc.data_ptr();
  const void* oap = o_acc.data_ptr();
  const void* map = m_acc.data_ptr();
  const void* lap = l_acc.data_ptr();
  const int r32 = (int)R, d32 = (int)D;
  submit_nd(que, k, (size_t)R, 1, 128, [&](sycl::handler& h) {
    set_ptr_arg(h, 0, ocp);
    set_ptr_arg(h, 1, cmp);
    set_ptr_arg(h, 2, lcp);
    set_ptr_arg(h, 3, oap);
    set_ptr_arg(h, 4, map);
    set_ptr_arg(h, 5, lap);
    h.set_arg(6, r32); h.set_arg(7, d32); h.set_arg(8, in_dtype);
  });
}

std::string probe_stream() {
  sycl::queue& q = c10::xpu::getCurrentXPUStream().queue();
  auto native = sycl::get_native<L0>(q);
  return std::holds_alternative<ze_command_list_handle_t>(native) ? "immediate_command_list" : "command_queue";
}

std::string launch_mechanism() {
  return "sycl_submit_imported_zebin";
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  namespace py = pybind11;
  m.def("admit_module", &admit_module);
  m.def("admit_xebit3_module", [](int device_index, const std::string& binpath) {
    auto& st = state_for(device_index, binpath, true);
    return std::string("sha256:") + sha256_hex(st.module_bytes);
  });
  m.def("fwht_actq", &fwht_actq,
        py::arg("x"), py::arg("signs"), py::arg("xi8"), py::arg("sx"),
        py::arg("binpath"), py::arg("had_block") = 0);
  m.def("dpas_w4a8", &dpas_w4a8);
  m.def("fwht_dpas_w4a8", &fwht_dpas_w4a8,
        py::arg("x"), py::arg("signs"), py::arg("q"), py::arg("u"),
        py::arg("d"), py::arg("bias"), py::arg("binpath"), py::arg("had_block") = 0);
  m.def("digit_combine_bf16", &digit_combine_bf16,
        py::arg("ci32"), py::arg("sx"), py::arg("d"), py::arg("bias"), py::arg("binpath"));
  m.def("digit_dpas_w4a16", &digit_dpas_w4a16,
        py::arg("x"), py::arg("signs"), py::arg("q"), py::arg("u"),
        py::arg("d"), py::arg("bias"), py::arg("binpath"),
        py::arg("had_block") = 0, py::arg("two_stage") = false);
  m.def("decode_fused", &decode_fused,
        py::arg("x"), py::arg("signs"), py::arg("q"), py::arg("u"),
        py::arg("d"), py::arg("bias"), py::arg("binpath"), py::arg("had_block") = 0);
  m.def("decode_xebit3_fused", &decode_xebit3_fused,
        py::arg("x"), py::arg("signs"), py::arg("q"), py::arg("u"),
        py::arg("d"), py::arg("bias"), py::arg("x3_decode_binpath"), py::arg("had_block") = 0);
  m.def("fwht_dpas_w3a8", &fwht_dpas_w3a8,
        py::arg("x"), py::arg("signs"), py::arg("q"), py::arg("u"),
        py::arg("d"), py::arg("bias"), py::arg("act_binpath"), py::arg("x3_binpath"),
        py::arg("x3_decode_binpath"), py::arg("had_block") = 0);
  m.def("digit_dpas_w3a16", &digit_dpas_w3a16,
        py::arg("x"), py::arg("signs"), py::arg("q"), py::arg("u"),
        py::arg("d"), py::arg("bias"), py::arg("act_binpath"), py::arg("x3_binpath"),
        py::arg("x3_decode_binpath"), py::arg("had_block") = 0);
  m.def("moe_pair", &moe_pair,
        py::arg("x"), py::arg("signs"), py::arg("q"), py::arg("u"),
        py::arg("d"), py::arg("bias"), py::arg("ids"), py::arg("in_div"),
        py::arg("out_f32"), py::arg("binpath"), py::arg("had_block") = 0);
  m.def("moe_bucket", &moe_bucket);
  m.def("moe_bucket_snapshot", &moe_bucket_snapshot);
  m.def("moe_rotate", &moe_rotate,
        py::arg("x"), py::arg("signs"), py::arg("binpath"), py::arg("had_block") = 0);
  m.def("moe_tile", &moe_tile,
        py::arg("xr"), py::arg("q"), py::arg("u"), py::arg("d"),
        py::arg("bias"), py::arg("capsule"), py::arg("in_div"),
        py::arg("out_f32"), py::arg("binpath"), py::arg("had_block") = 0);
  m.def("moe_dpas_grouped", &moe_dpas_grouped,
        py::arg("x"), py::arg("signs"), py::arg("q"), py::arg("u"),
        py::arg("d"), py::arg("bias"), py::arg("capsule"), py::arg("in_div"),
        py::arg("out_f32"), py::arg("binpath"), py::arg("had_block") = 0);
  m.def("tq_decode_xmx", &tq_decode_xmx,
        py::arg("query"), py::arg("kv_cache"), py::arg("block_table"), py::arg("seq_lens"),
        py::arg("centroids"), py::arg("attn_scale"), py::arg("num_splits"),
        py::arg("sliding_window"), py::arg("softcap"), py::arg("key_fp8"),
        py::arg("norm_correction"), py::arg("out_dtype_code"), py::arg("binpath"));
  m.def("tq_dequant_native", &tq_dequant_native,
        py::arg("kv_cache"), py::arg("block_table_row"), py::arg("centroids"),
        py::arg("k_out"), py::arg("v_out"), py::arg("n_deq"), py::arg("blk0"),
        py::arg("key_fp8"), py::arg("norm_correction"), py::arg("binpath"));
  m.def("tq_row_softmax_inplace", &tq_row_softmax_inplace,
        py::arg("scores"), py::arg("scale"), py::arg("softcap"),
        py::arg("causal_qt"), py::arg("causal_base"), py::arg("binpath"));
  m.def("tq_lse_merge_inplace", &tq_lse_merge_inplace,
        py::arg("oc"), py::arg("cm"), py::arg("lc"),
        py::arg("o_acc"), py::arg("m_acc"), py::arg("l_acc"), py::arg("binpath"));
  m.def("probe_stream", &probe_stream);
  m.def("launch_mechanism", &launch_mechanism);
}
