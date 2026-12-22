// NVRTC CUDA quantization kernels: exact ports of ggml/src/ggml-quants.c (Q4_K, Q5_K, Q6_K,
// Q8_0, Q4_0, BF16, F16) for GPU-accelerated GGUF conversion in `llmrs --convert`.
//
// Each K-quant kernel assigns 1 warp (32 threads) per 256-element super-block, or 1 thread per
// 32-element block for Q8_0 / Q4_0, keeping all inner loops register-resident and warp-uniform.
#include <cuda_fp16.h>
#include <cuda_bf16.h>

typedef unsigned char      u8;
typedef signed char        i8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef long long          i64;
typedef unsigned long long u64;

#define KERNEL extern "C" __global__ void

__device__ __forceinline__ int nearest_int(float v) {
    return __float2int_rn(v);
}

__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ void get_scale_min_k4(int j, const u8* q, u8& d, u8& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Exact port of ggml `make_qkx2_quants` for a 32-element sub-block (1 thread owns 32 elements).
__device__ float make_qkx2_32(int nmax, const float* x, const float* w, u8* L, float& the_min,
                              float rmin, float rdelta, int nstep) {
    float mn = x[0], mx = x[0];
    float sum_w = w[0], sum_x = w[0] * x[0];
    for (int i = 1; i < 32; ++i) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
        sum_w += w[i];
        sum_x += w[i] * x[i];
    }
    if (mn > 0.f) mn = 0.f;
    if (mx == mn) {
        for (int i = 0; i < 32; ++i) L[i] = 0;
        the_min = -mn;
        return 0.f;
    }
    const float nmax_f = (float)nmax;
    const float span = mx - mn;
    float iscale = nmax_f / span;
    float scale = 1.f / iscale;
    float best_err = 0.f;
    for (int i = 0; i < 32; ++i) {
        int l = clamp_i(nearest_int(iscale * (x[i] - mn)), 0, nmax);
        L[i] = (u8)l;
        float diff = scale * l + mn - x[i];
        best_err += w[i] * diff * diff;
    }
    u8 Laux[32];
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + nmax_f) / span;
        float sum_l = 0.f, sum_l2 = 0.f, sum_xl = 0.f;
        for (int i = 0; i < 32; ++i) {
            int l = clamp_i(nearest_int(iscale * (x[i] - mn)), 0, nmax);
            Laux[i] = (u8)l;
            float wf = w[i];
            float lf = (float)l;
            sum_l += wf * lf;
            sum_l2 += wf * lf * lf;
            sum_xl += wf * lf * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0.f) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0.f) {
                this_min = 0.f;
                this_scale = sum_xl / sum_l2;
            }
            float cur_err = 0.f;
            for (int i = 0; i < 32; ++i) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                cur_err += w[i] * diff * diff;
            }
            if (cur_err < best_err) {
                for (int i = 0; i < 32; ++i) L[i] = Laux[i];
                best_err = cur_err;
                scale = this_scale;
                mn = this_min;
            }
        }
    }
    the_min = -mn;
    return scale;
}

// Q4_K: 1 block of 128 threads handles 16 super-blocks (8 threads per 256-elem super-block, 1 thread per 32-elem sub-block).
KERNEL quant_q4_k(const float* __restrict__ src, u8* __restrict__ dst, i64 n_blocks) {
    const int sb_local = threadIdx.x >> 3;   // 0..15 within CTA
    const int j = threadIdx.x & 7;           // sub-block 0..7
    const i64 sb = (i64)blockIdx.x * 16 + sb_local;
    const bool active = sb < n_blocks;

    float xv[32];
    u8 L[32];
    float min_j = 0.f, sc_j = 0.f;
    if (active) {
        const float* xj = src + sb * 256 + j * 32;
        float wv[32];
        float sum_x2 = 0.f;
        for (int l = 0; l < 32; ++l) {
            xv[l] = xj[l];
            sum_x2 += xv[l] * xv[l];
        }
        const float av_x = sqrtf(sum_x2 * (1.f / 32.f));
        for (int l = 0; l < 32; ++l) wv[l] = av_x + fabsf(xv[l]);
        sc_j = make_qkx2_32(15, xv, wv, L, min_j, -1.f, 0.1f, 20);
    }

    __shared__ float s_sc[16][8];
    __shared__ float s_mn[16][8];
    __shared__ u8    s_bytes[16][12];
    __shared__ u8    s_L[16][256];
    __shared__ float s_d[16];
    __shared__ float s_dmin[16];

    s_sc[sb_local][j] = sc_j;
    s_mn[sb_local][j] = min_j;
    __syncthreads();

    u8* out = dst + sb * 144;
    if (active && j == 0) {
        float max_scale = 0.f, max_min = 0.f;
        for (int k = 0; k < 8; ++k) {
            if (s_sc[sb_local][k] > max_scale) max_scale = s_sc[sb_local][k];
            if (s_mn[sb_local][k] > max_min)   max_min   = s_mn[sb_local][k];
        }
        const float inv_s = max_scale > 0.f ? 63.f / max_scale : 0.f;
        const float inv_m = max_min   > 0.f ? 63.f / max_min   : 0.f;
        u8 scb[12];
        for (int k = 0; k < 12; ++k) scb[k] = 0;
        for (int k = 0; k < 8; ++k) {
            u8 ls = (u8)clamp_i(nearest_int(inv_s * s_sc[sb_local][k]), 0, 63);
            u8 lm = (u8)clamp_i(nearest_int(inv_m * s_mn[sb_local][k]), 0, 63);
            if (k < 4) {
                scb[k] = ls;
                scb[k + 4] = lm;
            } else {
                scb[k + 4] = (u8)((ls & 0xF) | ((lm & 0xF) << 4));
                scb[k - 4] |= (u8)((ls >> 4) << 6);
                scb[k]     |= (u8)((lm >> 4) << 6);
            }
        }
        for (int k = 0; k < 12; ++k) {
            s_bytes[sb_local][k] = scb[k];
            out[4 + k] = scb[k];
        }
        __half dh = __float2half_rn(max_scale * (1.f / 63.f));
        __half mh = __float2half_rn(max_min   * (1.f / 63.f));
        u16 du = __half_as_ushort(dh);
        u16 mu = __half_as_ushort(mh);
        out[0] = (u8)(du & 0xFF); out[1] = (u8)(du >> 8);
        out[2] = (u8)(mu & 0xFF); out[3] = (u8)(mu >> 8);
        s_d[sb_local] = __half2float(dh);
        s_dmin[sb_local] = __half2float(mh);
    }
    __syncthreads();

    if (active) {
        u8 sc_u, m_u;
        get_scale_min_k4(j, s_bytes[sb_local], sc_u, m_u);
        const float d = s_d[sb_local] * (float)sc_u;
        const float dm = s_dmin[sb_local] * (float)m_u;
        if (d != 0.f) {
            const float id = 1.f / d;
            for (int l = 0; l < 32; ++l) {
                s_L[sb_local][j * 32 + l] = (u8)clamp_i(nearest_int((xv[l] + dm) * id), 0, 15);
            }
        } else {
            for (int l = 0; l < 32; ++l) s_L[sb_local][j * 32 + l] = L[l];
        }
    }
    __syncthreads();

    // Pack 4 chunks of 64 nibbles into out[16..144]: threads j=0..3 each pack 32 bytes
    if (active && j < 4) {
        const int base = j * 64;
        u8* q = out + 16 + j * 32;
        for (int l = 0; l < 32; ++l) {
            q[l] = s_L[sb_local][base + l] | (u8)(s_L[sb_local][base + l + 32] << 4);
        }
    }
}

// Weighted least-squares affine quantizer for 64-element sub-blocks (llmrquant LQ4_64).
__device__ float make_qkx2_64(int nmax, const float* x, float av_x, u8* L, float& the_min,
                              float rmin, float rdelta, int nstep) {
    float mn = x[0], mx = x[0];
    float sum_w = 0.f, sum_x = 0.f;
    for (int i = 0; i < 64; ++i) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
        float wi = av_x + fabsf(x[i]);
        sum_w += wi;
        sum_x += wi * x[i];
    }
    if (mn > 0.f) mn = 0.f;
    if (mx == mn) {
        for (int i = 0; i < 64; ++i) L[i] = 0;
        the_min = -mn;
        return 0.f;
    }
    const float nmax_f = (float)nmax;
    const float span = mx - mn;
    float iscale = nmax_f / span;
    float scale = 1.f / iscale;
    float best_err = 0.f;
    for (int i = 0; i < 64; ++i) {
        int l = clamp_i(nearest_int(iscale * (x[i] - mn)), 0, nmax);
        L[i] = (u8)l;
        float diff = scale * l + mn - x[i];
        best_err += (av_x + fabsf(x[i])) * diff * diff;
    }
    u8 Laux[64];
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + nmax_f) / span;
        float sum_l = 0.f, sum_l2 = 0.f, sum_xl = 0.f;
        for (int i = 0; i < 64; ++i) {
            int l = clamp_i(nearest_int(iscale * (x[i] - mn)), 0, nmax);
            Laux[i] = (u8)l;
            float wf = av_x + fabsf(x[i]);
            float lf = (float)l;
            sum_l += wf * lf;
            sum_l2 += wf * lf * lf;
            sum_xl += wf * lf * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0.f) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0.f) {
                this_min = 0.f;
                this_scale = sum_xl / sum_l2;
            }
            float cur_err = 0.f;
            for (int i = 0; i < 64; ++i) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                cur_err += (av_x + fabsf(x[i])) * diff * diff;
            }
            if (cur_err < best_err) {
                for (int i = 0; i < 64; ++i) L[i] = Laux[i];
                best_err = cur_err;
                scale = this_scale;
                mn = this_min;
            }
        }
    }
    the_min = -mn;
    return scale;
}

// LQ4_64: 1 block of 128 threads handles 16 super-blocks of 512 elements (8 threads/super-block,
// 1 thread per 64-elem sub-block). Output: 272 bytes per 512 elements (4.25 bpw, 16-byte aligned).
KERNEL quant_lq4_64(const float* __restrict__ src, u8* __restrict__ dst, i64 n_blocks) {
    const int sb_local = threadIdx.x >> 3;   // 0..15 within CTA
    const int j = threadIdx.x & 7;           // sub-block 0..7 (each 64 weights)
    const i64 sb = (i64)blockIdx.x * 16 + sb_local;
    const bool active = sb < n_blocks;

    float xv[64];
    u8 L[64];
    float min_j = 0.f, sc_j = 0.f;
    if (active) {
        const float* xj = src + sb * 512 + j * 64;
        float sum_x2 = 0.f;
        for (int l = 0; l < 64; ++l) {
            xv[l] = xj[l];
            sum_x2 += xv[l] * xv[l];
        }
        const float av_x = sqrtf(sum_x2 * (1.f / 64.f));
        sc_j = make_qkx2_64(15, xv, av_x, L, min_j, -1.f, 0.1f, 20);
    }

    __shared__ float s_sc[16][8];
    __shared__ float s_mn[16][8];
    __shared__ u8    s_bytes[16][12];
    __shared__ u8    s_L[16][512];
    __shared__ float s_d[16];
    __shared__ float s_dmin[16];

    s_sc[sb_local][j] = sc_j;
    s_mn[sb_local][j] = min_j;
    __syncthreads();

    u8* out = dst + sb * 272;
    if (active && j == 0) {
        float max_scale = 0.f, max_min = 0.f;
        for (int k = 0; k < 8; ++k) {
            if (s_sc[sb_local][k] > max_scale) max_scale = s_sc[sb_local][k];
            if (s_mn[sb_local][k] > max_min)   max_min   = s_mn[sb_local][k];
        }
        const float inv_s = max_scale > 0.f ? 63.f / max_scale : 0.f;
        const float inv_m = max_min   > 0.f ? 63.f / max_min   : 0.f;
        u8 scb[12];
        for (int k = 0; k < 12; ++k) scb[k] = 0;
        for (int k = 0; k < 8; ++k) {
            u8 ls = (u8)clamp_i(nearest_int(inv_s * s_sc[sb_local][k]), 0, 63);
            u8 lm = (u8)clamp_i(nearest_int(inv_m * s_mn[sb_local][k]), 0, 63);
            if (k < 4) {
                scb[k] = ls;
                scb[k + 4] = lm;
            } else {
                scb[k + 4] = (u8)((ls & 0xF) | ((lm & 0xF) << 4));
                scb[k - 4] |= (u8)((ls >> 4) << 6);
                scb[k]     |= (u8)((lm >> 4) << 6);
            }
        }
        for (int k = 0; k < 12; ++k) {
            s_bytes[sb_local][k] = scb[k];
            out[4 + k] = scb[k];
        }
        __half dh = __float2half_rn(max_scale * (1.f / 63.f));
        __half mh = __float2half_rn(max_min   * (1.f / 63.f));
        u16 du = __half_as_ushort(dh);
        u16 mu = __half_as_ushort(mh);
        out[0] = (u8)(du & 0xFF); out[1] = (u8)(du >> 8);
        out[2] = (u8)(mu & 0xFF); out[3] = (u8)(mu >> 8);
        s_d[sb_local] = __half2float(dh);
        s_dmin[sb_local] = __half2float(mh);
    }
    __syncthreads();

    if (active) {
        u8 sc_u, m_u;
        get_scale_min_k4(j, s_bytes[sb_local], sc_u, m_u);
        const float d = s_d[sb_local] * (float)sc_u;
        const float dm = s_dmin[sb_local] * (float)m_u;
        if (d != 0.f) {
            const float id = 1.f / d;
            for (int l = 0; l < 64; ++l) {
                s_L[sb_local][j * 64 + l] = (u8)clamp_i(nearest_int((xv[l] + dm) * id), 0, 15);
            }
        } else {
            for (int l = 0; l < 64; ++l) s_L[sb_local][j * 64 + l] = L[l];
        }
    }
    __syncthreads();

    // Pack 4 chunks of 128 nibbles into out[16..272]: threads j=0..3 each pack 64 bytes
    if (active && j < 4) {
        const int base = j * 128;
        u8* q = out + 16 + j * 64;
        for (int l = 0; l < 64; ++l) {
            q[l] = s_L[sb_local][base + l] | (u8)(s_L[sb_local][base + l + 64] << 4);
        }
    }
}

__device__ __forceinline__ void fwht32_arr(float* x) {
    for (int step = 1; step < 32; step <<= 1) {
        for (int base = 0; base < 32; base += step * 2) {
            for (int i = 0; i < step; ++i) {
                const float a = x[base + i];
                const float b = x[base + i + step];
                x[base + i] = a + b;
                x[base + i + step] = a - b;
            }
        }
    }
    const float inv = 0.17677669529663687f;
    for (int i = 0; i < 32; ++i) x[i] *= inv;
}

// LQ3_64: Hadamard-32 rotated 3-bit K-quant (512 weights -> 208 bytes = 3.25 bpw, 16-byte aligned).
// 1 block of 128 threads handles 16 super-blocks (8 threads/super-block, 1 thread per 64-elem sub-block).
KERNEL quant_lq3_64(const float* __restrict__ src, u8* __restrict__ dst, i64 n_blocks) {
    const int sb_local = threadIdx.x >> 3;
    const int j = threadIdx.x & 7;
    const i64 sb = (i64)blockIdx.x * 16 + sb_local;
    const bool active = sb < n_blocks;

    float xv[64];
    u8 L[64];
    float min_j = 0.f, sc_j = 0.f;
    if (active) {
        const float* xj = src + sb * 512 + j * 64;
        for (int l = 0; l < 64; ++l) xv[l] = xj[l];
        fwht32_arr(xv);
        fwht32_arr(xv + 32);
        float sum_x2 = 0.f;
        for (int l = 0; l < 64; ++l) sum_x2 += xv[l] * xv[l];
        const float av_x = sqrtf(sum_x2 * (1.f / 64.f));
        sc_j = make_qkx2_64(7, xv, av_x, L, min_j, -1.f, 0.1f, 20);
    }

    __shared__ float s_sc[16][8];
    __shared__ float s_mn[16][8];
    __shared__ u8    s_bytes[16][12];
    __shared__ u8    s_L[16][512];
    __shared__ float s_d[16];
    __shared__ float s_dmin[16];

    s_sc[sb_local][j] = sc_j;
    s_mn[sb_local][j] = min_j;
    __syncthreads();

    u8* out = dst + sb * 208;
    if (active && j == 0) {
        float max_scale = 0.f, max_min = 0.f;
        for (int k = 0; k < 8; ++k) {
            if (s_sc[sb_local][k] > max_scale) max_scale = s_sc[sb_local][k];
            if (s_mn[sb_local][k] > max_min)   max_min   = s_mn[sb_local][k];
        }
        const float inv_s = max_scale > 0.f ? 63.f / max_scale : 0.f;
        const float inv_m = max_min   > 0.f ? 63.f / max_min   : 0.f;
        u8 scb[12];
        for (int k = 0; k < 12; ++k) scb[k] = 0;
        for (int k = 0; k < 8; ++k) {
            u8 ls = (u8)clamp_i(nearest_int(inv_s * s_sc[sb_local][k]), 0, 63);
            u8 lm = (u8)clamp_i(nearest_int(inv_m * s_mn[sb_local][k]), 0, 63);
            if (k < 4) {
                scb[k] = ls;
                scb[k + 4] = lm;
            } else {
                scb[k + 4] = (u8)((ls & 0xF) | ((lm & 0xF) << 4));
                scb[k - 4] |= (u8)((ls >> 4) << 6);
                scb[k]     |= (u8)((lm >> 4) << 6);
            }
        }
        for (int k = 0; k < 12; ++k) {
            s_bytes[sb_local][k] = scb[k];
            out[4 + k] = scb[k];
        }
        __half dh = __float2half_rn(max_scale * (1.f / 63.f));
        __half mh = __float2half_rn(max_min   * (1.f / 63.f));
        u16 du = __half_as_ushort(dh);
        u16 mu = __half_as_ushort(mh);
        out[0] = (u8)(du & 0xFF); out[1] = (u8)(du >> 8);
        out[2] = (u8)(mu & 0xFF); out[3] = (u8)(mu >> 8);
        s_d[sb_local] = __half2float(dh);
        s_dmin[sb_local] = __half2float(mh);
    }
    __syncthreads();

    if (active) {
        u8 sc_u, m_u;
        get_scale_min_k4(j, s_bytes[sb_local], sc_u, m_u);
        const float d = s_d[sb_local] * (float)sc_u;
        const float dm = s_dmin[sb_local] * (float)m_u;
        if (d != 0.f) {
            const float id = 1.f / d;
            for (int l = 0; l < 64; ++l) {
                s_L[sb_local][j * 64 + l] = (u8)clamp_i(nearest_int((xv[l] + dm) * id), 0, 7);
            }
        } else {
            for (int l = 0; l < 64; ++l) s_L[sb_local][j * 64 + l] = L[l];
        }
    }
    __syncthreads();

    // Pack 4 pairs of 128 3-bit weights into ql[16..144] + qh[144..208]
    if (active && j < 4) {
        const int base = j * 128;
        u8* ql = out + 16 + j * 32;
        u32 h0 = 0, h1 = 0, h2 = 0, h3 = 0;
        for (int l = 0; l < 32; ++l) {
            const u8 a = s_L[sb_local][base + l];
            const u8 b = s_L[sb_local][base + 32 + l];
            const u8 c = s_L[sb_local][base + 64 + l];
            const u8 d = s_L[sb_local][base + 96 + l];
            ql[l] = (u8)((a & 3u) | ((b & 3u) << 2) | ((c & 3u) << 4) | ((d & 3u) << 6));
            h0 |= ((u32)(a >> 2) & 1u) << l;
            h1 |= ((u32)(b >> 2) & 1u) << l;
            h2 |= ((u32)(c >> 2) & 1u) << l;
            h3 |= ((u32)(d >> 2) & 1u) << l;
        }
        u32* qh = reinterpret_cast<u32*>(out + 144 + j * 16);
        qh[0] = h0;
        qh[1] = h1;
        qh[2] = h2;
        qh[3] = h3;
    }
}

// Q5_K: 1 block of 128 threads handles 16 super-blocks (8 threads per super-block).
KERNEL quant_q5_k(const float* __restrict__ src, u8* __restrict__ dst, i64 n_blocks) {
    const int sb_local = threadIdx.x >> 3;
    const int j = threadIdx.x & 7;
    const i64 sb = (i64)blockIdx.x * 16 + sb_local;
    const bool active = sb < n_blocks;

    float xv[32];
    u8 L[32];
    float min_j = 0.f, sc_j = 0.f;
    if (active) {
        const float* xj = src + sb * 256 + j * 32;
        float wv[32];
        float sum_x2 = 0.f;
        for (int l = 0; l < 32; ++l) {
            xv[l] = xj[l];
            sum_x2 += xv[l] * xv[l];
        }
        const float av_x = sqrtf(sum_x2 * (1.f / 32.f));
        for (int l = 0; l < 32; ++l) wv[l] = av_x + fabsf(xv[l]);
        sc_j = make_qkx2_32(31, xv, wv, L, min_j, -0.5f, 0.1f, 15);
    }

    __shared__ float s_sc[16][8];
    __shared__ float s_mn[16][8];
    __shared__ u8    s_bytes[16][12];
    __shared__ u8    s_L[16][256];
    __shared__ float s_d[16];
    __shared__ float s_dmin[16];

    s_sc[sb_local][j] = sc_j;
    s_mn[sb_local][j] = min_j;
    __syncthreads();

    u8* out = dst + sb * 176;
    if (active && j == 0) {
        float max_scale = 0.f, max_min = 0.f;
        for (int k = 0; k < 8; ++k) {
            if (s_sc[sb_local][k] > max_scale) max_scale = s_sc[sb_local][k];
            if (s_mn[sb_local][k] > max_min)   max_min   = s_mn[sb_local][k];
        }
        const float inv_s = max_scale > 0.f ? 63.f / max_scale : 0.f;
        const float inv_m = max_min   > 0.f ? 63.f / max_min   : 0.f;
        u8 scb[12];
        for (int k = 0; k < 12; ++k) scb[k] = 0;
        for (int k = 0; k < 8; ++k) {
            u8 ls = (u8)clamp_i(nearest_int(inv_s * s_sc[sb_local][k]), 0, 63);
            u8 lm = (u8)clamp_i(nearest_int(inv_m * s_mn[sb_local][k]), 0, 63);
            if (k < 4) {
                scb[k] = ls;
                scb[k + 4] = lm;
            } else {
                scb[k + 4] = (u8)((ls & 0xF) | ((lm & 0xF) << 4));
                scb[k - 4] |= (u8)((ls >> 4) << 6);
                scb[k]     |= (u8)((lm >> 4) << 6);
            }
        }
        for (int k = 0; k < 12; ++k) {
            s_bytes[sb_local][k] = scb[k];
            out[4 + k] = scb[k];
        }
        __half dh = __float2half_rn(max_scale * (1.f / 63.f));
        __half mh = __float2half_rn(max_min   * (1.f / 63.f));
        u16 du = __half_as_ushort(dh);
        u16 mu = __half_as_ushort(mh);
        out[0] = (u8)(du & 0xFF); out[1] = (u8)(du >> 8);
        out[2] = (u8)(mu & 0xFF); out[3] = (u8)(mu >> 8);
        s_d[sb_local] = __half2float(dh);
        s_dmin[sb_local] = __half2float(mh);
    }
    __syncthreads();

    if (active) {
        u8 sc_u, m_u;
        get_scale_min_k4(j, s_bytes[sb_local], sc_u, m_u);
        const float d = s_d[sb_local] * (float)sc_u;
        const float dm = s_dmin[sb_local] * (float)m_u;
        if (d != 0.f) {
            const float id = 1.f / d;
            for (int l = 0; l < 32; ++l) {
                s_L[sb_local][j * 32 + l] = (u8)clamp_i(nearest_int((xv[l] + dm) * id), 0, 31);
            }
        } else {
            for (int l = 0; l < 32; ++l) s_L[sb_local][j * 32 + l] = L[l];
        }
    }
    __syncthreads();

    if (active && j == 0) {
        u8 qh[32];
        for (int l = 0; l < 32; ++l) qh[l] = 0;
        u8 m1 = 1, m2 = 2;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int base = chunk * 64;
            u8* ql = out + 48 + chunk * 32;
            for (int l = 0; l < 32; ++l) {
                u8 l1 = s_L[sb_local][base + l];
                if (l1 > 15) { l1 -= 16; qh[l] |= m1; }
                u8 l2 = s_L[sb_local][base + l + 32];
                if (l2 > 15) { l2 -= 16; qh[l] |= m2; }
                ql[l] = l1 | (u8)(l2 << 4);
            }
            m1 <<= 2;
            m2 <<= 2;
        }
        for (int l = 0; l < 32; ++l) out[16 + l] = qh[l];
    }
}

// Q6_K: 1 block of 128 threads handles 8 super-blocks (16 threads per super-block, 1 thread per 16-elem sub-block).
KERNEL quant_q6_k(const float* __restrict__ src, u8* __restrict__ dst, i64 n_blocks) {
    const int sb_local = threadIdx.x >> 4;   // 0..7
    const int ib = threadIdx.x & 15;         // sub-block 0..15
    const i64 sb = (i64)blockIdx.x * 8 + sb_local;
    const bool active = sb < n_blocks;

    float xv[16];
    i8 L[16];
    float scale = 0.f;
    if (active) {
        const float* xb = src + sb * 256 + ib * 16;
        float mx = 0.f, amax = 0.f;
        for (int i = 0; i < 16; ++i) {
            xv[i] = xb[i];
            float ax = fabsf(xv[i]);
            if (ax > amax) { amax = ax; mx = xv[i]; }
        }
        if (amax < 1e-15f) {
            for (int i = 0; i < 16; ++i) L[i] = 0;
        } else {
            float iscale = -32.f / mx;
            float sumlx = 0.f, suml2 = 0.f;
            for (int i = 0; i < 16; ++i) {
                int l = clamp_i(nearest_int(iscale * xv[i]), -32, 31);
                L[i] = (i8)(l + 32);
                float w = xv[i] * xv[i];
                float lf = (float)l;
                sumlx += w * xv[i] * lf;
                suml2 += w * lf * lf;
            }
            scale = suml2 != 0.f ? sumlx / suml2 : 0.f;
            float best = scale * sumlx;
            for (int is = -9; is <= 9; ++is) {
                if (is == 0) continue;
                iscale = -(32.f + 0.1f * is) / mx;
                sumlx = 0.f; suml2 = 0.f;
                for (int i = 0; i < 16; ++i) {
                    int l = clamp_i(nearest_int(iscale * xv[i]), -32, 31);
                    float w = xv[i] * xv[i];
                    float lf = (float)l;
                    sumlx += w * xv[i] * lf;
                    suml2 += w * lf * lf;
                }
                if (suml2 > 0.f && sumlx * sumlx > best * suml2) {
                    for (int i = 0; i < 16; ++i) {
                        int l = clamp_i(nearest_int(iscale * xv[i]), -32, 31);
                        L[i] = (i8)(l + 32);
                    }
                    scale = sumlx / suml2;
                    best = scale * sumlx;
                }
            }
        }
    }

    __shared__ float s_sc[8][16];
    __shared__ i8    s_sci[8][16];
    __shared__ u8    s_L[8][256];
    __shared__ float s_d[8];
    __shared__ int   s_zero[8];

    s_sc[sb_local][ib] = scale;
    __syncthreads();

    u8* out = dst + sb * 210;
    if (active && ib == 0) {
        float max_scale = 0.f, max_abs = 0.f;
        for (int k = 0; k < 16; ++k) {
            float a = fabsf(s_sc[sb_local][k]);
            if (a > max_abs) { max_abs = a; max_scale = s_sc[sb_local][k]; }
        }
        if (max_abs < 1e-15f) {
            s_zero[sb_local] = 1;
            for (int k = 0; k < 210; ++k) out[k] = 0;
        } else {
            s_zero[sb_local] = 0;
            const float iscale = -128.f / max_scale;
            __half dh = __float2half_rn(1.f / iscale);
            u16 du = __half_as_ushort(dh);
            out[208] = (u8)(du & 0xFF);
            out[209] = (u8)(du >> 8);
            s_d[sb_local] = __half2float(dh);
            for (int k = 0; k < 16; ++k) {
                i8 sc = (i8)clamp_i(nearest_int(iscale * s_sc[sb_local][k]), -128, 127);
                s_sci[sb_local][k] = sc;
                out[192 + k] = (u8)sc;
            }
        }
    }
    __syncthreads();

    const bool nz = active && !s_zero[sb_local];
    if (nz) {
        const float d = s_d[sb_local] * (float)s_sci[sb_local][ib];
        if (d != 0.f) {
            const float id = 1.f / d;
            for (int i = 0; i < 16; ++i) {
                int l = clamp_i(nearest_int(xv[i] * id), -32, 31);
                s_L[sb_local][ib * 16 + i] = (u8)(l + 32);
            }
        } else {
            for (int i = 0; i < 16; ++i) s_L[sb_local][ib * 16 + i] = (u8)L[i];
        }
    }
    __syncthreads();

    if (nz) {
        for (int chunk = 0; chunk < 2; ++chunk) {
            const int base = chunk * 128;
            const int ql_off = chunk * 64;
            const int qh_off = 128 + chunk * 32;
            for (int u = 0; u < 2; ++u) {
                const int l = ib * 2 + u;
                const u8 v0 = s_L[sb_local][base + l];
                const u8 v1 = s_L[sb_local][base + l + 32];
                const u8 v2 = s_L[sb_local][base + l + 64];
                const u8 v3 = s_L[sb_local][base + l + 96];
                out[ql_off + l]      = (v0 & 0xF) | (u8)((v2 & 0xF) << 4);
                out[ql_off + l + 32] = (v1 & 0xF) | (u8)((v3 & 0xF) << 4);
                out[qh_off + l]      = (v0 >> 4) | (u8)((v1 >> 4) << 2) | (u8)((v2 >> 4) << 4) | (u8)((v3 >> 4) << 6);
            }
        }
    }
}

// Q8_0: 1 thread per 32-element block (34 bytes out).
KERNEL quant_q8_0(const float* __restrict__ src, u8* __restrict__ dst, i64 n_blocks) {
    const i64 b = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const float* x = src + b * 32;
    float amax = 0.f;
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(x[j]));
    const float d = amax * (1.f / 127.f);
    const float id = d != 0.f ? 1.f / d : 0.f;
    u8* out = dst + b * 34;
    u16 du = __half_as_ushort(__float2half_rn(d));
    out[0] = (u8)(du & 0xFF); out[1] = (u8)(du >> 8);
    for (int j = 0; j < 32; ++j) {
        out[2 + j] = (u8)(i8)clamp_i(nearest_int(x[j] * id), -127, 127);
    }
}

// Q4_0: 1 thread per 32-element block (18 bytes out).
KERNEL quant_q4_0(const float* __restrict__ src, u8* __restrict__ dst, i64 n_blocks) {
    const i64 b = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const float* x = src + b * 32;
    float amax = 0.f, mx = 0.f;
    for (int j = 0; j < 32; ++j) {
        float a = fabsf(x[j]);
        if (a > amax) { amax = a; mx = x[j]; }
    }
    const float d = mx * (-1.f / 8.f);
    const float id = d != 0.f ? 1.f / d : 0.f;
    u8* out = dst + b * 18;
    u16 du = __half_as_ushort(__float2half_rn(d));
    out[0] = (u8)(du & 0xFF); out[1] = (u8)(du >> 8);
    for (int j = 0; j < 16; ++j) {
        u8 x0 = (u8)clamp_i((int)(x[j] * id + 8.5f), 0, 15);
        u8 x1 = (u8)clamp_i((int)(x[j + 16] * id + 8.5f), 0, 15);
        out[2 + j] = x0 | (u8)(x1 << 4);
    }
}

// BF16: 1 thread per element.
KERNEL quant_bf16(const float* __restrict__ src, u16* __restrict__ dst, i64 n) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __bfloat16_as_ushort(__float2bfloat16_rn(src[i]));
}

// F16: 1 thread per element.
KERNEL quant_f16(const float* __restrict__ src, u16* __restrict__ dst, i64 n) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __half_as_ushort(__float2half_rn(src[i]));
}

// basalt nvfp4_planes (type 45) and f8_e4m3 (type 44) quantization kernels

__device__ __forceinline__ float ue4m3_val(int c) {
    const int e = c >> 3;
    const int m = c & 7;
    if (e == 0) return (float)m * (1.0f / 512.0f);
    return __uint_as_float((u32)(((e + 120) << 23) | (m << 20)));
}

__device__ __forceinline__ int ue4m3_round(float x) {
    x = fminf(fmaxf(x, 0.0f), 448.0f);
    int lo = 0, hi = 127;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (ue4m3_val(mid) < x) lo = mid + 1; else hi = mid;
    }
    const int i = lo < 1 ? 1 : (lo > 126 ? 126 : lo);
    const float l = ue4m3_val(i - 1);
    const float h = ue4m3_val(i);
    const bool up = (x - l > h - x) || ((x - l == h - x) && ((i & 1) == 0));
    return up ? i : i - 1;
}

__device__ __forceinline__ int e2m1_round(float x) {
    const float a = fabsf(x);
    const int c = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
    return c | ((x < 0.0f && c > 0) ? 8 : 0);
}

__device__ __forceinline__ float e2m1_val(int c) {
    static const float kE2[16] = {
        0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
        -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
    };
    return kE2[c & 15];
}

// Candidate offsets around c0: 0, -1, 1, -2, 2, ..., -8, 8, 9..16 (25 candidates).
__device__ __forceinline__ int fp4q_step(int k) {
    if (k < 17) return (k & 1) ? -((k + 1) >> 1) : (k >> 1);
    return k - 8;
}

// NVFP4_PLANES: 1 thread per 16-value group.
// Requires rows % 128 == 0 and cols % 64 == 0.
// Writes row-major E2M1 nibbles to `dst_codes` [rows, cols/2] and 128x4-tiled UE4M3 scales
// to `dst_scales_tiled` [rows/128, cols/64, 512].
KERNEL quant_nvfp4_planes(const float* __restrict__ src, u8* __restrict__ dst_codes,
                          u8* __restrict__ dst_scales_tiled, i64 rows, i64 cols, float gs) {
    const i64 gpr = cols >> 4; // groups per row (cols / 16)
    const i64 total_groups = rows * gpr;
    const i64 gi = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= total_groups) return;

    float x[16];
    float amax = 0.0f;
    const float* p = src + gi * 16;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        x[j] = p[j];
        amax = fmaxf(amax, fabsf(x[j]));
    }

    const int c0 = ue4m3_round(amax / (6.0f * gs));
    float best_err = 0.0f;
    int best = 0;
    for (int k = 0; k < 25; ++k) {
        const int c = clamp_i(c0 + fp4q_step(k), 0, 126);
        const float sd = ue4m3_val(c) * gs;
        const float inv = sd > 0.0f ? 1.0f / sd : 0.0f;
        float e[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float d = e2m1_val(e2m1_round(x[j] * inv)) * sd - x[j];
            e[j] = d * d;
        }
        float r[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) r[j] = e[j] + e[j + 8];
        const float err = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        if (k == 0 || err < best_err) {
            best_err = err;
            best = c;
        }
    }

    const float sd = ue4m3_val(best) * gs;
    const float inv = sd > 0.0f ? 1.0f / sd : 0.0f;
    u8* o = dst_codes + gi * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        o[j] = (u8)(e2m1_round(x[2 * j] * inv) | (e2m1_round(x[2 * j + 1] * inv) << 4));
    }

    const i64 r = gi / gpr;
    const i64 g = gi % gpr;
    const i64 tile_off = ((r >> 7) * (cols >> 6) + (g >> 2)) * 512
                       + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3);
    dst_scales_tiled[tile_off] = (u8)best;
}

// F8_E4M3 rows: 1 thread per element, divided by its row's FP32 scale and rounded to E4M3FN (no -0).
KERNEL quant_f8_e4m3_rows(const float* __restrict__ src, u8* __restrict__ dst,
                          const float* __restrict__ row_scales, i64 rows, i64 cols) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    const i64 total = rows * cols;
    if (i >= total) return;
    const i64 r = i / cols;
    const float v = src[i] / row_scales[r];
    const int c = ue4m3_round(fabsf(v));
    dst[i] = (u8)(c | ((v < 0.0f && c > 0) ? 0x80 : 0));
}
