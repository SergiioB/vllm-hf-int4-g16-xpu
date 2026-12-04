#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// =========================================================================
// Native XeBit3 (xebit3_g16_v1, 3.255 bpw) OpenCL Kernels for Intel Xe2
// Optimized 128-K 8r+4r 2D Block Read Architecture (ADR-007 §D3)
//   - Zero 2r16x1c tiny reads on the 128-K fast path (2x fewer DRAM messages!)
//   - Clean 64-K tail (4r+2r) for K % 128 == 64 (Had64 widths)
//   - Exhaustively verified bit-exact SWAR unpack (1024/1024 cases, y = 4*u)
// =========================================================================

inline void fwht128_sg16_x3(float v[8], const int lane) {
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        float o = sub_group_shuffle_xor(v[j], 1);
        v[j] = (lane & 1) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        float o = sub_group_shuffle_xor(v[j], 2);
        v[j] = (lane & 2) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        float o = sub_group_shuffle_xor(v[j], 4);
        v[j] = (lane & 4) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        float o = sub_group_shuffle_xor(v[j], 8);
        v[j] = (lane & 8) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        float a = v[j], b = v[j + 1];
        v[j] = a + b; v[j + 1] = a - b;
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
        v[j] = a0 + b0; v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    const float inv_s = 0.088388347648f;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float a = v[j], b = v[j + 4];
        v[j]     = (a + b) * inv_s;
        v[j + 4] = (a - b) * inv_s;
    }
}

inline void fwht64_sg16_x3(float v[4], const int lane) {
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float o = sub_group_shuffle_xor(v[j], 1);
        v[j] = (lane & 1) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float o = sub_group_shuffle_xor(v[j], 2);
        v[j] = (lane & 2) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float o = sub_group_shuffle_xor(v[j], 4);
        v[j] = (lane & 4) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float o = sub_group_shuffle_xor(v[j], 8);
        v[j] = (lane & 8) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 4; j += 2) {
        float a = v[j], b = v[j + 1];
        v[j] = a + b; v[j + 1] = a - b;
    }
    const float inv_s = 0.125f;
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        float a = v[j], b = v[j + 2];
        v[j]     = (a + b) * inv_s;
        v[j + 2] = (a - b) * inv_s;
    }
}

inline uint load_u4_safe_x3(global const ushort* U_packed, const int kb, const int N, const int n0, const int lane) {
    if (n0 + 16 <= N) {
        return (uint)intel_sub_group_block_read_us(U_packed + (long)kb * N + n0);
    }
    const int col = n0 + lane;
    return (col < N) ? (uint)U_packed[(long)kb * N + col] : 0u;
}

inline int swar_unpack4_x3(const uint nib4, const uint u, const uint y_lo, const uint y_inv) {
    const uint prod = nib4 * u;
    return as_int(((prod | 0x80808080u) - y_lo) ^ ((prod ^ y_inv) & 0x80808080u));
}

inline uint pack4_3b(const uint lo8, const uint hi4) {
    return ((((lo8 & 0x33u) * 0x00001001u) & 0x00030003u) |
            (((lo8 & 0xCCu) * 0x00040040u) & 0x03000300u) |
            ((hi4 * 0x00810204u) & 0x04040404u));
}

inline int8 unpack_k32_xebit3_s8(
    const uint lo0, const uint lo1, const uint hi,
    const uint u0, const uint u1
) {
    const uint y0_lo  = ((4u * u0) & 0x7Fu) * 0x01010101u;
    const uint y0_inv = (~(4u * u0))        * 0x01010101u;
    const uint y1_lo  = ((4u * u1) & 0x7Fu) * 0x01010101u;
    const uint y1_inv = (~(4u * u1))        * 0x01010101u;
    return (int8)(
        swar_unpack4_x3(pack4_3b( lo0        & 0xFFu,  hi        & 0xFu), u0, y0_lo, y0_inv),
        swar_unpack4_x3(pack4_3b((lo0 >>  8) & 0xFFu, (hi >>  4) & 0xFu), u0, y0_lo, y0_inv),
        swar_unpack4_x3(pack4_3b((lo0 >> 16) & 0xFFu, (hi >>  8) & 0xFu), u0, y0_lo, y0_inv),
        swar_unpack4_x3(pack4_3b((lo0 >> 24) & 0xFFu, (hi >> 12) & 0xFu), u0, y0_lo, y0_inv),
        swar_unpack4_x3(pack4_3b( lo1        & 0xFFu, (hi >> 16) & 0xFu), u1, y1_lo, y1_inv),
        swar_unpack4_x3(pack4_3b((lo1 >>  8) & 0xFFu, (hi >> 20) & 0xFu), u1, y1_lo, y1_inv),
        swar_unpack4_x3(pack4_3b((lo1 >> 16) & 0xFFu, (hi >> 24) & 0xFu), u1, y1_lo, y1_inv),
        swar_unpack4_x3(pack4_3b((lo1 >> 24) & 0xFFu, (hi >> 28) & 0xFu), u1, y1_lo, y1_inv)
    );
}

// Fast 128-K load: 12 uint32 rows = ONE 8r16x1c + ONE 4r16x1c (ADR-007 §D3)
inline void load_xebit3_12r(global const uint* W, const int N, const int total_rows, const int n0, const int row0, uint w[12]) {
    uint a[8], b[4];
    intel_sub_group_2d_block_read_32b_8r16x1c((global void*)W, N * 4, total_rows, N * 4, (int2)(n0, row0),     a);
    intel_sub_group_2d_block_read_32b_4r16x1c((global void*)W, N * 4, total_rows, N * 4, (int2)(n0, row0 + 8), b);
    #pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = a[i];
    w[8] = b[0]; w[9] = b[1]; w[10] = b[2]; w[11] = b[3];
}

// Tail 64-K load: 6 uint32 rows = ONE 4r16x1c + ONE 2r16x1c (only for K % 128 == 64)
inline void load_xebit3_6r(global const uint* W, const int N, const int total_rows, const int n0, const int row0, uint w[6]) {
    uint a[4], b[2];
    intel_sub_group_2d_block_read_32b_4r16x1c((global void*)W, N * 4, total_rows, N * 4, (int2)(n0, row0),     a);
    intel_sub_group_2d_block_read_32b_2r16x1c((global void*)W, N * 4, total_rows, N * 4, (int2)(n0, row0 + 4), b);
    w[0] = a[0]; w[1] = a[1]; w[2] = a[2]; w[3] = a[3]; w[4] = b[0]; w[5] = b[1];
}

// Shared-broadcast paired 16-element dot for 2x16 output columns (1x reduce + 1x broadcast!)
inline void dot16_xebit3_pair(const float xl, const uint lo0, const uint hi0,
                              const uint lo1, const uint hi1,
                              float* out0, float* out1) {
    const float xsum = sub_group_reduce_add(xl);
    float s0 = -4.0f * xsum;
    float s1 = s0;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const float xb  = sub_group_broadcast(xl, r);
        const float xb4 = 4.0f * xb;
        s0 = fma(xb, (float)((lo0 >> (2 * r)) & 3u), s0);
        if (hi0 & (1u << r)) s0 += xb4;
        s1 = fma(xb, (float)((lo1 >> (2 * r)) & 3u), s1);
        if (hi1 & (1u << r)) s1 += xb4;
    }
    *out0 = s0;
    *out1 = s1;
}

// =========================================================================
// 1A. FUSED W3A16 SIMT DECODE KERNEL (M=1, Had128, 128-K 8r+4r reads, 128-GRF!)
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void xebit3_decode_fused_m1(
    global const ushort* X_base,
    global const char*   Signs,
    global const uint*   W_base,
    global const ushort* U_base,
    global const float*  D_base,
    global const float*  B_base,
    global ushort*       C_base,
    const int N, const int K
) {
    local float slm_part[8][2][16];
    const int n0 = get_group_id(0) * 32;
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    if (n0 >= N) return;
    const bool has1 = (n0 + 16 < N);
    const int total_rows = (K >> 5) * 3;
    const int nblocks = K >> 7; // 128-K blocks
    float acc0 = 0.0f, acc1 = 0.0f;

    for (int blk = sg; blk < nblocks; blk += 8) {
        const int base = blk << 7;
        float xv[8];
        ushort8 xraw = intel_sub_group_block_read_us8(X_base + base);
        #pragma unroll
        for (int j = 0; j < 8; j++)
            xv[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)Signs[base + j * 16 + lane];
        fwht128_sg16_x3(xv, lane);

        // Load ALL 12 rows (128 K-elements) in 2 hardware 2D block reads per 16 cols!
        uint w0[12], w1[12];
        load_xebit3_12r(W_base, N, total_rows, n0, blk * 12, w0);
        if (has1) {
            load_xebit3_12r(W_base, N, total_rows, n0 + 16, blk * 12, w1);
        } else {
            #pragma unroll
            for (int j = 0; j < 12; j++) w1[j] = 0u;
        }
        const int kb0 = blk * 2;
        const uint u4_0a = load_u4_safe_x3(U_base, kb0,     N, n0, lane);
        const uint u4_0b = load_u4_safe_x3(U_base, kb0 + 1, N, n0, lane);
        const uint u4_1a = has1 ? load_u4_safe_x3(U_base, kb0,     N, n0 + 16, lane) : 0u;
        const uint u4_1b = has1 ? load_u4_safe_x3(U_base, kb0 + 1, N, n0 + 16, lane) : 0u;

        // 8 groups of 16 weights = 128 weights
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            const uint ua = (g < 4) ? u4_0a : u4_0b;
            const uint ub = (g < 4) ? u4_1a : u4_1b;
            const int sh = (g & 3) * 4;
            const float ug0 = (float)(((ua >> sh) & 0xFu) + 1u);
            const float ug1 = (float)(((ub >> sh) & 0xFu) + 1u);
            const int b32 = g >> 1;
            const int hlf = g & 1;
            const uint lo0 = w0[b32 * 3 + hlf], hi0 = w0[b32 * 3 + 2] >> (hlf * 16);
            const uint lo1 = w1[b32 * 3 + hlf], hi1 = w1[b32 * 3 + 2] >> (hlf * 16);
            float s0, s1;
            dot16_xebit3_pair(xv[g], lo0, hi0, lo1, hi1, &s0, &s1);
            acc0 = fma(s0, ug0, acc0);
            acc1 = fma(s1, ug1, acc1);
        }
    }
    slm_part[sg][0][lane] = acc0;
    slm_part[sg][1][lane] = acc1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const int c0 = n0 + lane, c1 = n0 + 16 + lane;
        const float d0 = (c0 < N) ? D_base[c0] : 0.0f, b0 = (B_base != 0 && c0 < N) ? B_base[c0] : -0.0f;
        const float d1 = (c1 < N) ? D_base[c1] : 0.0f, b1 = (B_base != 0 && c1 < N) ? B_base[c1] : -0.0f;
        float t0 = 0.0f, t1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            t0 += slm_part[s][0][lane]; t1 += slm_part[s][1][lane];
        }
        if (c0 < N) C_base[c0] = intel_convert_bfloat16_as_ushort(fma(t0, d0, b0));
        if (c1 < N) C_base[c1] = intel_convert_bfloat16_as_ushort(fma(t1, d1, b1));
    }
}

// 1B. Had64 M=1 variant
__attribute__((intel_reqd_sub_group_size(16)))
kernel void xebit3_decode_fused_had64_m1(
    global const ushort* X_base,
    global const char*   Signs,
    global const uint*   W_base,
    global const ushort* U_base,
    global const float*  D_base,
    global const float*  B_base,
    global ushort*       C_base,
    const int N, const int K
) {
    local float slm_part[8][2][16];
    const int n0 = get_group_id(0) * 32;
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    if (n0 >= N) return;
    const bool has1 = (n0 + 16 < N);
    const int total_rows = (K >> 5) * 3;
    const int nblocks = K >> 6;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (int blk = sg; blk < nblocks; blk += 8) {
        const int base = blk << 6;
        float xv[4];
        ushort4 xraw = intel_sub_group_block_read_us4(X_base + base);
        #pragma unroll
        for (int j = 0; j < 4; j++)
            xv[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)Signs[base + j * 16 + lane];
        fwht64_sg16_x3(xv, lane);

        uint w0[6], w1[6];
        load_xebit3_6r(W_base, N, total_rows, n0, blk * 6, w0);
        if (has1) load_xebit3_6r(W_base, N, total_rows, n0 + 16, blk * 6, w1);
        else {
            #pragma unroll
            for (int j = 0; j < 6; j++) w1[j] = 0u;
        }
        const uint u4_0 = load_u4_safe_x3(U_base, blk, N, n0, lane);
        const uint u4_1 = has1 ? load_u4_safe_x3(U_base, blk, N, n0 + 16, lane) : 0u;
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            const float ug0 = (float)(((u4_0 >> (4 * g)) & 0xFu) + 1u);
            const float ug1 = (float)(((u4_1 >> (4 * g)) & 0xFu) + 1u);
            const int b32 = g >> 1, hlf = g & 1;
            const uint lo0 = w0[b32 * 3 + hlf], hi0 = w0[b32 * 3 + 2] >> (hlf * 16);
            const uint lo1 = w1[b32 * 3 + hlf], hi1 = w1[b32 * 3 + 2] >> (hlf * 16);
            float s0, s1;
            dot16_xebit3_pair(xv[g], lo0, hi0, lo1, hi1, &s0, &s1);
            acc0 = fma(s0, ug0, acc0);
            acc1 = fma(s1, ug1, acc1);
        }
    }
    slm_part[sg][0][lane] = acc0;
    slm_part[sg][1][lane] = acc1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const int c0 = n0 + lane, c1 = n0 + 16 + lane;
        const float d0 = (c0 < N) ? D_base[c0] : 0.0f, b0 = (B_base != 0 && c0 < N) ? B_base[c0] : -0.0f;
        const float d1 = (c1 < N) ? D_base[c1] : 0.0f, b1 = (B_base != 0 && c1 < N) ? B_base[c1] : -0.0f;
        float t0 = 0.0f, t1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            t0 += slm_part[s][0][lane]; t1 += slm_part[s][1][lane];
        }
        if (c0 < N) C_base[c0] = intel_convert_bfloat16_as_ushort(fma(t0, d0, b0));
        if (c1 < N) C_base[c1] = intel_convert_bfloat16_as_ushort(fma(t1, d1, b1));
    }
}

// =========================================================================
// 2. SMALL-M XMX DPAS KERNELS (128-K 8r+4r loop! W3A8 + W3A16 dump_i32==2!)
// =========================================================================
#define DEFINE_XEBIT3_DPAS_SMALLM_SLM(NAME, SG_M, K_SPLIT, WG_N)                                 \
__attribute__((intel_reqd_sub_group_size(16)))                                                   \
kernel void NAME(                                                                                \
    global const char*   A_i8,                                                                   \
    global const uint*   W_packed,                                                               \
    global const ushort* U_packed,                                                               \
    global const float*  Sx,                                                                     \
    global const float*  D_row,                                                                  \
    global const float*  Bias,                                                                   \
    global ushort*       C_bf16,                                                                 \
    global int*          C_i32,                                                                  \
    const int M, const int N, const int K, const int dump_i32                                    \
) {                                                                                              \
    local int slm_acc[K_SPLIT][WG_N][SG_M][16];                                                  \
    const int lane = get_sub_group_local_id();                                                   \
    const int sg = get_sub_group_id();                                                           \
    const int ks = sg % (K_SPLIT);                                                               \
    const int wn = sg / (K_SPLIT);                                                               \
    const int m0 = get_group_id(1) * (SG_M);                                                     \
    const int n0 = (get_group_id(0) * (WG_N) + wn) * 16;                                         \
    const bool active = (m0 < M && n0 < N);                                                      \
    const int total_rows = (K >> 5) * 3;                                                         \
    int8 acc[(SG_M) / 8];                                                                        \
    _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) acc[i] = (int8)(0);                   \
    if (active) {                                                                                \
        const int n_k128 = K >> 7;                                                               \
        for (int blk = ks; blk < n_k128; blk += (K_SPLIT)) {                                     \
            uint w[12];                                                                          \
            load_xebit3_12r(W_packed, N, total_rows, n0, blk * 12, w);                           \
            const int kb0 = blk * 2;                                                             \
            const uint u4a = load_u4_safe_x3(U_packed, kb0,     N, n0, lane);                    \
            const uint u4b = load_u4_safe_x3(U_packed, kb0 + 1, N, n0, lane);                    \
            {                                                                                    \
                const int8 b0 = unpack_k32_xebit3_s8(w[0], w[1], w[2],                           \
                                                     ( u4a        & 0xFu) + 1u,                  \
                                                     ((u4a >>  4) & 0xFu) + 1u);                 \
                const int8 b1 = unpack_k32_xebit3_s8(w[3], w[4], w[5],                           \
                                                     ((u4a >>  8) & 0xFu) + 1u,                  \
                                                     ((u4a >> 12) & 0xFu) + 1u);                 \
                _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                         \
                    ushort a_buf[16];                                                            \
                    intel_sub_group_2d_block_read_16b_8r16x2c(                                   \
                        (global void*)A_i8, K, M, K, (int2)(kb0 * 32, m0 + 8 * i), a_buf);       \
                    acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[0])), b0, acc[i]); \
                    acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[8])), b1, acc[i]); \
                }                                                                                \
            }                                                                                    \
            {                                                                                    \
                const int8 b2 = unpack_k32_xebit3_s8(w[6], w[7], w[8],                           \
                                                     ( u4b        & 0xFu) + 1u,                  \
                                                     ((u4b >>  4) & 0xFu) + 1u);                 \
                const int8 b3 = unpack_k32_xebit3_s8(w[9], w[10], w[11],                         \
                                                     ((u4b >>  8) & 0xFu) + 1u,                  \
                                                     ((u4b >> 12) & 0xFu) + 1u);                 \
                _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                         \
                    ushort a_buf[16];                                                            \
                    intel_sub_group_2d_block_read_16b_8r16x2c(                                   \
                        (global void*)A_i8, K, M, K, (int2)((kb0 + 1) * 32, m0 + 8 * i), a_buf); \
                    acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[0])), b2, acc[i]); \
                    acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[8])), b3, acc[i]); \
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
        if (((K >> 6) & 1) != 0 && ks == 0) {                                                    \
            const int kb = (K >> 6) - 1;                                                         \
            uint w[6];                                                                           \
            load_xebit3_6r(W_packed, N, total_rows, n0, kb * 6, w);                              \
            const uint u4 = load_u4_safe_x3(U_packed, kb, N, n0, lane);                          \
            const int8 b0 = unpack_k32_xebit3_s8(w[0], w[1], w[2],                               \
                                                 ( u4        & 0xFu) + 1u,                       \
                                                 ((u4 >>  4) & 0xFu) + 1u);                      \
            const int8 b1 = unpack_k32_xebit3_s8(w[3], w[4], w[5],                               \
                                                 ((u4 >>  8) & 0xFu) + 1u,                       \
                                                 ((u4 >> 12) & 0xFu) + 1u);                      \
            _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                             \
                ushort a_buf[16];                                                                \
                intel_sub_group_2d_block_read_16b_8r16x2c(                                       \
                    (global void*)A_i8, K, M, K, (int2)(kb * 32, m0 + 8 * i), a_buf);            \
                acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[0])), b0, acc[i]); \
                acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[8])), b1, acc[i]); \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
    _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++)                                       \
        _Pragma("unroll") for (int r = 0; r < 8; r++) slm_acc[ks][wn][8 * i + r][lane] = acc[i][r]; \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                \
    if (ks == 0 && active) {                                                                     \
        const int col = n0 + lane;                                                               \
        const float dc = (col < N) ? D_row[col] : 0.0f;                                          \
        if (dump_i32 == 2) {                                                                     \
            const float bc2 = (Bias != 0 && col < N) ? Bias[col] : -0.0f;                        \
            if (col < N) {                                                                       \
                const int M_orig = M >> 1;                                                       \
                _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                         \
                    _Pragma("unroll") for (int r = 0; r < 4; r++) {                              \
                        const int orow = (m0 >> 1) + 4 * i + r;                                  \
                        if (orow < M_orig) {                                                     \
                            int s_hi = 0, s_lo = 0;                                              \
                            _Pragma("unroll") for (int k = 0; k < (K_SPLIT); k++) {              \
                                s_hi += slm_acc[k][wn][8 * i + 2 * r][lane];                     \
                                s_lo += slm_acc[k][wn][8 * i + 2 * r + 1][lane];                 \
                            }                                                                    \
                            const float fv = fma(fma(256.0f, (float)s_hi, (float)s_lo), Sx[orow] * dc, bc2); \
                            C_bf16[(long)orow * N + col] = intel_convert_bfloat16_as_ushort(fv); \
                        }                                                                        \
                    }                                                                            \
                }                                                                                \
            }                                                                                    \
            return;                                                                              \
        }                                                                                        \
        const float bc = (Bias != 0 && col < N) ? Bias[col] : 0.0f;                              \
        _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                                 \
            int8 tot = (int8)(0);                                                                \
            _Pragma("unroll") for (int r = 0; r < 8; r++) {                                      \
                int s = 0;                                                                       \
                _Pragma("unroll") for (int k = 0; k < (K_SPLIT); k++) s += slm_acc[k][wn][8 * i + r][lane]; \
                tot[r] = s;                                                                      \
            }                                                                                    \
            float8 sx_v;                                                                         \
            _Pragma("unroll") for (int r = 0; r < 8; r++) sx_v[r] = (m0 + 8 * i + r < M) ? Sx[m0 + 8 * i + r] : 0.0f; \
            float8 fv = convert_float8(tot) * (sx_v * dc) + bc;                                  \
            if (col < N) {                                                                       \
                _Pragma("unroll") for (int r = 0; r < 8; r++)                                    \
                    if (m0 + 8 * i + r < M)                                                      \
                        C_bf16[(long)(m0 + 8 * i + r) * N + col] = intel_convert_bfloat16_as_ushort(fv[r]); \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_XEBIT3_DPAS_SMALLM_SLM(xebit3_dpas_m8_sk4,   8, 4, 2)
DEFINE_XEBIT3_DPAS_SMALLM_SLM(xebit3_dpas_m16_sk4, 16, 4, 2)
DEFINE_XEBIT3_DPAS_SMALLM_SLM(xebit3_dpas_m32_sk4, 32, 4, 2)

// =========================================================================
// 3. TALL-M PREFILL XMX DPAS KERNELS (128-K 8r+4r loop! M=33..128, 256-GRF!)
// =========================================================================
#define DEFINE_XEBIT3_DPAS_TALL(NAME, SG_M, WG_N)                                                \
__attribute__((intel_reqd_sub_group_size(16)))                                                   \
kernel void NAME(                                                                                \
    global const char*   A_i8,                                                                   \
    global const uint*   W_packed,                                                               \
    global const ushort* U_packed,                                                               \
    global const float*  Sx,                                                                     \
    global const float*  D_row,                                                                  \
    global const float*  Bias,                                                                   \
    global ushort*       C_bf16,                                                                 \
    global int*          C_i32,                                                                  \
    const int M, const int N, const int K, const int dump_i32                                    \
) {                                                                                              \
    const int lane = get_sub_group_local_id();                                                   \
    const int sg = get_sub_group_id();                                                           \
    const int m0 = get_group_id(1) * (SG_M);                                                     \
    const int n0 = (get_group_id(0) * (WG_N) + sg) * 16;                                         \
    if (m0 >= M || n0 >= N) return;                                                              \
    const int total_rows = (K >> 5) * 3;                                                         \
    int8 acc[(SG_M) / 8];                                                                        \
    _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) acc[i] = (int8)(0);                   \
    const int n_k128 = K >> 7;                                                                   \
    for (int blk = 0; blk < n_k128; blk++) {                                                     \
        uint w[12];                                                                              \
        load_xebit3_12r(W_packed, N, total_rows, n0, blk * 12, w);                               \
        const int kb0 = blk * 2;                                                                 \
        const uint u4a = load_u4_safe_x3(U_packed, kb0,     N, n0, lane);                        \
        const uint u4b = load_u4_safe_x3(U_packed, kb0 + 1, N, n0, lane);                        \
        {                                                                                        \
            const int8 b0 = unpack_k32_xebit3_s8(w[0], w[1], w[2],                               \
                                                 ( u4a        & 0xFu) + 1u,                      \
                                                 ((u4a >>  4) & 0xFu) + 1u);                     \
            const int8 b1 = unpack_k32_xebit3_s8(w[3], w[4], w[5],                               \
                                                 ((u4a >>  8) & 0xFu) + 1u,                      \
                                                 ((u4a >> 12) & 0xFu) + 1u);                     \
            _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                             \
                ushort a_buf[16];                                                                \
                intel_sub_group_2d_block_read_16b_8r16x2c(                                       \
                    (global void*)A_i8, K, M, K, (int2)(kb0 * 32, m0 + 8 * i), a_buf);           \
                acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[0])), b0, acc[i]); \
                acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[8])), b1, acc[i]); \
            }                                                                                    \
        }                                                                                        \
        {                                                                                        \
            const int8 b2 = unpack_k32_xebit3_s8(w[6], w[7], w[8],                               \
                                                 ( u4b        & 0xFu) + 1u,                      \
                                                 ((u4b >>  4) & 0xFu) + 1u);                     \
            const int8 b3 = unpack_k32_xebit3_s8(w[9], w[10], w[11],                             \
                                                 ((u4b >>  8) & 0xFu) + 1u,                      \
                                                 ((u4b >> 12) & 0xFu) + 1u);                     \
            _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                             \
                ushort a_buf[16];                                                                \
                intel_sub_group_2d_block_read_16b_8r16x2c(                                       \
                    (global void*)A_i8, K, M, K, (int2)((kb0 + 1) * 32, m0 + 8 * i), a_buf);     \
                acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[0])), b2, acc[i]); \
                acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[8])), b3, acc[i]); \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
    if (((K >> 6) & 1) != 0) {                                                                   \
        const int kb = (K >> 6) - 1;                                                             \
        uint w[6];                                                                               \
        load_xebit3_6r(W_packed, N, total_rows, n0, kb * 6, w);                                  \
        const uint u4 = load_u4_safe_x3(U_packed, kb, N, n0, lane);                              \
        const int8 b0 = unpack_k32_xebit3_s8(w[0], w[1], w[2],                                   \
                                             ( u4        & 0xFu) + 1u,                           \
                                             ((u4 >>  4) & 0xFu) + 1u);                          \
        const int8 b1 = unpack_k32_xebit3_s8(w[3], w[4], w[5],                                   \
                                             ((u4 >>  8) & 0xFu) + 1u,                           \
                                             ((u4 >> 12) & 0xFu) + 1u);                          \
        _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                                 \
            ushort a_buf[16];                                                                    \
            intel_sub_group_2d_block_read_16b_8r16x2c(                                           \
                (global void*)A_i8, K, M, K, (int2)(kb * 32, m0 + 8 * i), a_buf);                \
            acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[0])), b0, acc[i]); \
            acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[8])), b1, acc[i]); \
        }                                                                                        \
    }                                                                                            \
    const int col = n0 + lane;                                                                   \
    if (col < N) {                                                                               \
        const float dc = D_row[col];                                                             \
        if (dump_i32 == 2) {                                                                     \
            const float bc2 = (Bias != 0) ? Bias[col] : -0.0f;                                   \
            const int M_orig = M >> 1;                                                           \
            _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                             \
                _Pragma("unroll") for (int r = 0; r < 4; r++) {                                  \
                    const int orow = (m0 >> 1) + 4 * i + r;                                      \
                    if (orow < M_orig) {                                                         \
                        const float fv = fma(                                                    \
                            fma(256.0f, (float)acc[i][2 * r], (float)acc[i][2 * r + 1]),         \
                            Sx[orow] * dc, bc2);                                                 \
                        C_bf16[(long)orow * N + col] = intel_convert_bfloat16_as_ushort(fv);     \
                    }                                                                            \
                }                                                                                \
            }                                                                                    \
            return;                                                                              \
        }                                                                                        \
        const float bc = (Bias != 0) ? Bias[col] : 0.0f;                                         \
        _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                                 \
            _Pragma("unroll") for (int r = 0; r < 8; r++) {                                      \
                int row = m0 + 8 * i + r;                                                        \
                if (row < M) {                                                                   \
                    float fv = (float)acc[i][r] * (Sx[row] * dc) + bc;                           \
                    C_bf16[(long)row * N + col] = intel_convert_bfloat16_as_ushort(fv);          \
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_XEBIT3_DPAS_TALL(xebit3_dpas_m64_n16_wg16,  64, 16)
DEFINE_XEBIT3_DPAS_TALL(xebit3_dpas_m128_n16_wg8, 128,  8)
DEFINE_XEBIT3_DPAS_TALL(xebit3_dpas_m128_n16,     128, 16)
