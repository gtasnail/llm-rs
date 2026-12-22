// llmrs CUDA kernels (GGUF and llmrquant). Compiled at runtime by NVRTC via src/llm/kern.rs.
//
// Weight formats on the GPU (per row, rows contiguous):
//   0 Q4_K  144 B / 256  (ggml layout, 16 B aligned)
//   1 Q5_K  176 B / 256  (ggml layout)
//   2 Q6_K  216 B / 256  (ggml 210 B + 6 B pad -> 8 B aligned: ql128 qh64 sc16 d2 pad6)
//   3 Q8_0    36 B / 32   (d f16, 2 B pad, qs[32])  (F16/BF16/F32 matrices are converted to this)
//   4 Q4_0    20 B / 32   (d f16, 2 B pad, qs[16])
//   5 LQ4_64  272 B / 512 (llmrquant v1: d/dmin f16, scales[12], qs[256], 16 B aligned)
//   6 LQ4_64T 272 B / 512 (transposed neuron-major LQ4_64 for dynamic sparse SwiGLU down-proj)
//   9 LQ3_64  208 B / 512 (llmrquant v2: Hadamard-32 rotated 3.25 bpw, d/dmin/sc[16], ql[128], qh[64])
//  10 LQ3_64T 208 B / 512 (transposed neuron-major LQ3_64 for dynamic sparse SwiGLU down-proj)
// Decode GEMVs take activations quantized to int8 per 32 (q8, like ggml q8_1) and use dp4a.
#include <cuda_fp16.h>

#define KERNEL extern "C" __global__ void
typedef unsigned char u8;
typedef unsigned int u32;
typedef long long i64;
typedef signed char i8;

#define NEG_INF (-__int_as_float(0x7f800000))

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
__device__ float block_sum(float v) {
    __shared__ float sh[32];
    __syncthreads();
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    int nw = blockDim.x >> 5;
    v = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.f;
    if (threadIdx.x < 32) v = warp_sum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    return sh[0];
}
__device__ float block_max(float v) {
    __shared__ float sh[32];
    __syncthreads();
    v = warp_max(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    int nw = blockDim.x >> 5;
    v = (threadIdx.x < nw) ? sh[threadIdx.x] : NEG_INF;
    if (threadIdx.x < 32) v = warp_max(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    return sh[0];
}
__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float h2f(const u8* p) { return __half2float(*reinterpret_cast<const __half*>(p)); }

__device__ __forceinline__ i64 row_bytes(int type, int K) {
    switch (type) {
        case 0: return (i64)(K / 256) * 144;
        case 1: return (i64)(K / 256) * 176;
        case 2: return (i64)(K / 256) * 216;
        case 3: return (i64)(K / 32) * 36;
        case 5: case 6: return (i64)(K / 512) * 272;
        case 9: case 10: return (i64)(K / 512) * 208;
        default: return (i64)(K / 32) * 20;
    }
}

__device__ __forceinline__ void scale_min_k4(int j, const u8* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ u32 k4_byte(u32 a, u32 b, u32 c, int i) {
    const u32 w = i < 4 ? a : (i < 8 ? b : c);
    return (w >> ((i & 3) * 8)) & 255u;
}

// Register-only k-quant 6-bit scale/min decode (avoids taking the address of hdr).
__device__ __forceinline__ void scale_min_k4_u32(int j, u32 a, u32 b, u32 c, int& d, int& m) {
    if (j < 4) {
        d = k4_byte(a, b, c, j) & 63;
        m = k4_byte(a, b, c, j + 4) & 63;
    } else {
        d = (k4_byte(a, b, c, j + 4) & 0xF) | ((k4_byte(a, b, c, j - 4) >> 6) << 4);
        m = (k4_byte(a, b, c, j + 4) >> 4) | ((k4_byte(a, b, c, j) >> 6) << 4);
    }
}

// Orthonormal 32-point Walsh-Hadamard transform across a warp (H_32 = H_32^T = H_32^-1).
__device__ __forceinline__ float fwht32(float v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o = __shfl_xor_sync(0xffffffff, v, s);
        v = (lane & s) ? (o - v) : (v + o);
    }
    return v * 0.17677669529663687f;
}

// Expand 4 low bits of m into bit 2 of each of the 4 bytes of a u32 (0x04040404 mask).
__device__ __forceinline__ u32 bit4_to_b2(u32 m) {
    return ((m & 15u) * 0x00810204u) & 0x04040404u;
}

// Dequantize group g (32 consecutive values) of a row.
__device__ void deq32(int type, const u8* row, int g, float* out) {
    if (type == 0 || type == 1) {
        const int blk = g >> 3, sb = g & 7, j = sb >> 1, hi = sb & 1;
        const u8* b = row + (i64)blk * (type == 0 ? 144 : 176);
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min_k4(sb, b + 4, sc, m);
        const float d1 = d * sc, m1 = dmin * m;
        if (type == 0) {
            const u8* qs = b + 16 + j * 32;
            for (int l = 0; l < 32; ++l) out[l] = d1 * (hi ? (qs[l] >> 4) : (qs[l] & 15)) - m1;
        } else {
            const u8* qh = b + 16;
            const u8* qs = b + 48 + j * 32;
            for (int l = 0; l < 32; ++l) {
                int q = (hi ? (qs[l] >> 4) : (qs[l] & 15)) + (((qh[l] >> sb) & 1) << 4);
                out[l] = d1 * q - m1;
            }
        }
    } else if (type == 2) {
        const int blk = g >> 3, v0 = (g & 7) * 32, n = v0 >> 7, q = (v0 & 127) >> 5;
        const u8* b = row + (i64)blk * 216;
        const float d = h2f(b + 208);
        const i8* sc = reinterpret_cast<const i8*>(b + 192);
        for (int l = 0; l < 32; ++l) {
            int ql = b[n * 64 + l + (q & 1) * 32];
            int nib = (q >= 2) ? (ql >> 4) : (ql & 15);
            int h = (b[128 + n * 32 + l] >> (q * 2)) & 3;
            out[l] = d * sc[n * 8 + q * 2 + l / 16] * (float)((nib | (h << 4)) - 32);
        }
    } else if (type == 5 || type == 6) {
        const int blk = g >> 4, sb = (g & 15) >> 1, half32 = g & 1, p = sb >> 1, hi = sb & 1;
        const u8* b = row + (i64)blk * 272;
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min_k4(sb, b + 4, sc, m);
        const float d1 = d * sc, m1 = dmin * m;
        const u8* qs = b + 16 + p * 64 + half32 * 32;
        for (int l = 0; l < 32; ++l) out[l] = d1 * (hi ? (qs[l] >> 4) : (qs[l] & 15)) - m1;
    } else if (type == 3) {
        const u8* b = row + (i64)g * 36;
        const float d = h2f(b);
        const i8* qs = reinterpret_cast<const i8*>(b + 4);
        for (int l = 0; l < 32; ++l) out[l] = d * qs[l];
    } else {
        const u8* b = row + (i64)g * 20;
        const float d = h2f(b);
        const u8* qs = b + 4;
        for (int l = 0; l < 16; ++l) {
            out[l] = d * ((qs[l] & 15) - 8);
            out[l + 16] = d * ((qs[l] >> 4) - 8);
        }
    }
}

// ---------------------------------------------------------------- embeddings / dequant

// x[m, :] = dequant(W[ids[m], :]) (fp32)
KERNEL llm_embed(const int* ids, const u8* w, int type, int K, float* x) {
    const u8* row = w + (i64)ids[blockIdx.x] * row_bytes(type, K);
    float* xr = x + (i64)blockIdx.x * K;
    float v[32];
    for (int g = threadIdx.x; g < K / 32; g += blockDim.x) {
        deq32(type, row, g, v);
#pragma unroll
        for (int l = 0; l < 32; ++l) xr[g * 32 + l] = v[l];
    }
}

// 8 consecutive values starting at column c (c % 8 == 0) of a row.
__device__ __forceinline__ void deq8(int type, const u8* row, int c, float* out) {
    if (type == 0 || type == 1) {
        const int blk = c >> 8, sb = (c & 255) >> 5, l0 = c & 31, j = sb >> 1, hi = sb & 1;
        const u8* b = row + (i64)blk * (type == 0 ? 144 : 176);
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min_k4(sb, b + 4, sc, m);
        const float d1 = d * sc, m1 = dmin * m;
        const uint2 qv = *reinterpret_cast<const uint2*>(b + (type == 0 ? 16 : 48) + j * 32 + l0);
        const u8* q = reinterpret_cast<const u8*>(&qv);
        if (type == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) out[i] = d1 * (hi ? (q[i] >> 4) : (q[i] & 15)) - m1;
        } else {
            const uint2 hv = *reinterpret_cast<const uint2*>(b + 16 + l0);
            const u8* qh = reinterpret_cast<const u8*>(&hv);
#pragma unroll
            for (int i = 0; i < 8; ++i) out[i] = d1 * ((hi ? (q[i] >> 4) : (q[i] & 15)) + (((qh[i] >> sb) & 1) << 4)) - m1;
        }
    } else if (type == 2) {
        const int blk = c >> 8, v0 = c & 255, n = v0 >> 7, q = (v0 & 127) >> 5, l0 = v0 & 31;
        const u8* b = row + (i64)blk * 216;
        const float d = h2f(b + 208) * (float)reinterpret_cast<const i8*>(b + 192)[n * 8 + q * 2 + l0 / 16];
        const uint2 lv = *reinterpret_cast<const uint2*>(b + n * 64 + l0 + (q & 1) * 32);
        const uint2 hv = *reinterpret_cast<const uint2*>(b + 128 + n * 32 + l0);
        const u8* ql = reinterpret_cast<const u8*>(&lv);
        const u8* qh = reinterpret_cast<const u8*>(&hv);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int nib = (q >= 2) ? (ql[i] >> 4) : (ql[i] & 15);
            out[i] = d * (float)((nib | (((qh[i] >> (q * 2)) & 3) << 4)) - 32);
        }
    } else if (type == 5 || type == 6) {
        const int blk = c >> 9, sb = (c & 511) >> 6, l0 = c & 63, p = sb >> 1, hi = sb & 1;
        const u8* b = row + (i64)blk * 272;
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min_k4(sb, b + 4, sc, m);
        const float d1 = d * sc, m1 = dmin * m;
        const uint2 qv = *reinterpret_cast<const uint2*>(b + 16 + p * 64 + l0);
        const u8* q = reinterpret_cast<const u8*>(&qv);
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = d1 * (hi ? (q[i] >> 4) : (q[i] & 15)) - m1;
    } else if (type == 3) {
        const u8* b = row + (i64)(c >> 5) * 36;
        const float d = h2f(b);
        const int qa[2] = {*reinterpret_cast<const int*>(b + 4 + (c & 31)), *reinterpret_cast<const int*>(b + 8 + (c & 31))};
        const i8* q = reinterpret_cast<const i8*>(qa);
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = d * q[i];
    } else {
        const u8* b = row + (i64)(c >> 5) * 20;
        const float d = h2f(b);
        const int l = c & 31;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const u8 q = b[4 + ((l + i) & 15)];
            out[i] = d * ((l < 16 ? (q & 15) : (q >> 4)) - 8);
        }
    }
}

// out[r, :] (fp16, row-major [rows, K]) = dequant(W[r, :]) for r < rows. One thread per 8
// values (one 16-byte store), so the fp16 writes are fully coalesced.
KERNEL llm_deq_h(const u8* w, int type, int K, int rows, __half* out) {
    const i64 gid = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    const int gpr = K / 8;
    if (gid >= (i64)rows * gpr) return;
    const int r = (int)(gid / gpr), c = (int)(gid % gpr) * 8;
    float v[8];
    deq8(type, w + (i64)r * row_bytes(type, K), c, v);
    uint4 o;
    __half2* oh = reinterpret_cast<__half2*>(&o);
#pragma unroll
    for (int l = 0; l < 4; ++l) oh[l] = __floats2half2_rn(v[2 * l], v[2 * l + 1]);
    *reinterpret_cast<uint4*>(out + (i64)r * K + c) = o;
}

// Fast vectorized LQ4_64 -> FP16 dequant: 1 warp per 512-element super-block (4 warps/block).
// grid ceil(rows * (K/512) / 4), block 128.
KERNEL llmrq_deq_lq4_64_h(const u8* __restrict__ w, int K, int rows, __half* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const i64 nblk = K >> 9;
    const i64 sb = (i64)blockIdx.x * 4 + warp;
    if (sb >= (i64)rows * nblk) return;
    const i64 r = sb / nblk;
    const i64 blk = sb - r * nblk;
    const u8* b = w + (r * nblk + blk) * 272;
    const uint4 hdr = *reinterpret_cast<const uint4*>(b);
    const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
    const float d = __low2float(dd), dmin = __high2float(dd);
    const u8* sc = reinterpret_cast<const u8*>(&hdr) + 4;
    const int p = lane >> 3;
    const int l8 = (lane & 7) * 8;
    int s0, m0, s1, m1;
    scale_min_k4(2 * p, sc, s0, m0);
    scale_min_k4(2 * p + 1, sc, s1, m1);
    const float ds0 = d * (float)s0, mn0 = dmin * (float)m0;
    const float ds1 = d * (float)s1, mn1 = dmin * (float)m1;
    const uint2 qv = *reinterpret_cast<const uint2*>(b + 16 + p * 64 + l8);
    const u32 w0 = qv.x, w1 = qv.y;
    uint4 o0, o1;
    __half2* h0 = reinterpret_cast<__half2*>(&o0);
    __half2* h1 = reinterpret_cast<__half2*>(&o1);
    h0[0] = __floats2half2_rn(ds0 * (float)((w0 >>  0) & 15u) - mn0, ds0 * (float)((w0 >>  8) & 15u) - mn0);
    h0[1] = __floats2half2_rn(ds0 * (float)((w0 >> 16) & 15u) - mn0, ds0 * (float)((w0 >> 24) & 15u) - mn0);
    h0[2] = __floats2half2_rn(ds0 * (float)((w1 >>  0) & 15u) - mn0, ds0 * (float)((w1 >>  8) & 15u) - mn0);
    h0[3] = __floats2half2_rn(ds0 * (float)((w1 >> 16) & 15u) - mn0, ds0 * (float)((w1 >> 24) & 15u) - mn0);
    h1[0] = __floats2half2_rn(ds1 * (float)((w0 >>  4) & 15u) - mn1, ds1 * (float)((w0 >> 12) & 15u) - mn1);
    h1[1] = __floats2half2_rn(ds1 * (float)((w0 >> 20) & 15u) - mn1, ds1 * (float)((w0 >> 28) & 15u) - mn1);
    h1[2] = __floats2half2_rn(ds1 * (float)((w1 >>  4) & 15u) - mn1, ds1 * (float)((w1 >> 12) & 15u) - mn1);
    h1[3] = __floats2half2_rn(ds1 * (float)((w1 >> 20) & 15u) - mn1, ds1 * (float)((w1 >> 28) & 15u) - mn1);
    __half* dst = out + r * K + blk * 512 + p * 128 + l8;
    *reinterpret_cast<uint4*>(dst) = o0;
    *reinterpret_cast<uint4*>(dst + 64) = o1;
}

// Vectorized LQ3_64 -> FP16 dequant without inverse Hadamard (activations rotated once on input/output).
// 1 warp per 512-element super-block (2 lanes per 32-element group, 2 coalesced uint4 stores/lane).
// grid ceil(rows * (K/512) / 4), block 128.
KERNEL llmrq_deq_lq3_64_h_nohad(const u8* __restrict__ w, int K, int rows, __half* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const i64 nblk = K >> 9;
    const i64 sb = (i64)blockIdx.x * 4 + warp;
    if (sb >= (i64)rows * nblk) return;
    const i64 r = sb / nblk;
    const i64 blk = sb - r * nblk;
    const u8* b = w + (r * nblk + blk) * 208;
    const uint4 hdr = *reinterpret_cast<const uint4*>(b);
    const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
    const float d = __low2float(dd), dmin = __high2float(dd);
    const int p = lane >> 3;
    const int h = (lane >> 1) & 3;
    const int half16 = lane & 1;
    int s, m;
    scale_min_k4_u32(2 * p + (h >> 1), hdr.y, hdr.z, hdr.w, s, m);
    const float ds = d * (float)s, mn = dmin * (float)m;
    const uint4 ql4 = *reinterpret_cast<const uint4*>(b + 16 + p * 32 + half16 * 16);
    const u32 qh16 = (*reinterpret_cast<const u32*>(b + 144 + p * 16 + h * 4)) >> (half16 * 16);
    const int sh2 = h * 2;
    const u32 ws[4] = {ql4.x, ql4.y, ql4.z, ql4.w};
    uint4 o0, o1;
    __half2* ho = reinterpret_cast<__half2*>(&o0);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const u32 wv = ws[j];
        const u32 hb = qh16 >> (4 * j);
        const u32 q0 = ((wv >> (0 + sh2)) & 3u) | ((hb & 1u) << 2);
        const u32 q1 = ((wv >> (8 + sh2)) & 3u) | (((hb >> 1) & 1u) << 2);
        const u32 q2 = ((wv >> (16 + sh2)) & 3u) | (((hb >> 2) & 1u) << 2);
        const u32 q3 = ((wv >> (24 + sh2)) & 3u) | (((hb >> 3) & 1u) << 2);
        ho[2 * j]     = __floats2half2_rn(fmaf(ds, (float)q0, -mn), fmaf(ds, (float)q1, -mn));
        ho[2 * j + 1] = __floats2half2_rn(fmaf(ds, (float)q2, -mn), fmaf(ds, (float)q3, -mn));
    }
    ho = reinterpret_cast<__half2*>(&o1);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const u32 wv = ws[2 + j];
        const u32 hb = qh16 >> (8 + 4 * j);
        const u32 q0 = ((wv >> (0 + sh2)) & 3u) | ((hb & 1u) << 2);
        const u32 q1 = ((wv >> (8 + sh2)) & 3u) | (((hb >> 1) & 1u) << 2);
        const u32 q2 = ((wv >> (16 + sh2)) & 3u) | (((hb >> 2) & 1u) << 2);
        const u32 q3 = ((wv >> (24 + sh2)) & 3u) | (((hb >> 3) & 1u) << 2);
        ho[2 * j]     = __floats2half2_rn(fmaf(ds, (float)q0, -mn), fmaf(ds, (float)q1, -mn));
        ho[2 * j + 1] = __floats2half2_rn(fmaf(ds, (float)q2, -mn), fmaf(ds, (float)q3, -mn));
    }
    __half* dst = out + r * K + blk * 512 + p * 128 + h * 32 + half16 * 16;
    *reinterpret_cast<uint4*>(dst) = o0;
    *reinterpret_cast<uint4*>(dst + 8) = o1;
}

// Fast LQ3_64 -> FP16 dequant with inline inverse Hadamard-32: 1 warp per 512-element super-block.
// grid ceil(rows * (K/512) / 4), block 128.
KERNEL llmrq_deq_lq3_64_h(const u8* __restrict__ w, int K, int rows, __half* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const i64 nblk = K >> 9;
    const i64 sb = (i64)blockIdx.x * 4 + warp;
    if (sb >= (i64)rows * nblk) return;
    const i64 r = sb / nblk;
    const i64 blk = sb - r * nblk;
    const u8* b = w + (r * nblk + blk) * 208;
    const uint4 hdr = *reinterpret_cast<const uint4*>(b);
    const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
    const float d = __low2float(dd), dmin = __high2float(dd);
    __half* dst = out + r * K + blk * 512;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int s0, m0, s1, m1;
        scale_min_k4_u32(2 * p, hdr.y, hdr.z, hdr.w, s0, m0);
        scale_min_k4_u32(2 * p + 1, hdr.y, hdr.z, hdr.w, s1, m1);
        const float ds0 = d * (float)s0, mn0 = dmin * (float)m0;
        const float ds1 = d * (float)s1, mn1 = dmin * (float)m1;
        const u8 ql = b[16 + p * 32 + lane];
        const uint4 qh = *reinterpret_cast<const uint4*>(b + 144 + p * 16);
        const float v0 = fwht32(ds0 * (float)((ql & 3u) | (((qh.x >> lane) & 1u) << 2)) - mn0);
        const float v1 = fwht32(ds0 * (float)(((ql >> 2) & 3u) | (((qh.y >> lane) & 1u) << 2)) - mn0);
        const float v2 = fwht32(ds1 * (float)(((ql >> 4) & 3u) | (((qh.z >> lane) & 1u) << 2)) - mn1);
        const float v3 = fwht32(ds1 * (float)(((ql >> 6) & 3u) | (((qh.w >> lane) & 1u) << 2)) - mn1);
        __half* dp = dst + p * 128;
        dp[lane] = __float2half_rn(v0);
        dp[32 + lane] = __float2half_rn(v1);
        dp[64 + lane] = __float2half_rn(v2);
        dp[96 + lane] = __float2half_rn(v3);
    }
}

// ---------------------------------------------------------------- norms / activations

// Per-row RMSNorm * w, quantized to int8 blocks of 32 (xq [M,K], xd [M,K/32]). blockDim 256.
KERNEL llm_norm_q8(const float* x, const float* w, int K, float eps, i8* xq, float* xd) {
    const float* xr = x + (i64)blockIdx.x * K;
    float ss = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) ss += xr[i] * xr[i];
    const float r = rsqrtf(block_sum(ss) / K + eps);
    // warp-uniform trip count (warp_max inside): every lane runs every iteration
    for (int i0 = 0; i0 < K; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const bool ok = i < K;
        float v = ok ? xr[i] * r * w[i] : 0.f;
        float a = warp_max(fabsf(v));
        float d = a / 127.f;
        float id = d > 0.f ? 1.f / d : 0.f;
        if (ok) xq[(i64)blockIdx.x * K + i] = (i8)__float2int_rn(v * id);
        if (ok && (threadIdx.x & 31) == 0) xd[(i64)blockIdx.x * (K / 32) + i / 32] = d;
    }
}

// Per-row RMSNorm * w -> fp16.
KERNEL llm_norm_h(const float* x, const float* w, int K, float eps, __half* y) {
    const float* xr = x + (i64)blockIdx.x * K;
    float ss = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) ss += xr[i] * xr[i];
    const float r = rsqrtf(block_sum(ss) / K + eps);
    for (int i = threadIdx.x; i < K; i += blockDim.x) y[(i64)blockIdx.x * K + i] = __float2half(xr[i] * r * w[i]);
}

// Per-row RMSNorm * w -> q8 + per-32 block sums xs[blk] = d * sum(xq) (optional d_ss/d_cnt zero).
KERNEL llmrq_norm_q8_xs(const float* x, const float* w, int K, float eps,
                        i8* xq, float* xd, float* xs, float* d_ss, int* d_cnt) {
    const float* xr = x + (i64)blockIdx.x * K;
    float ss = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) ss += xr[i] * xr[i];
    const float r = rsqrtf(block_sum(ss) / K + eps);
    for (int i0 = 0; i0 < K; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const bool ok = i < K;
        float v = ok ? xr[i] * r * w[i] : 0.f;
        float a = warp_max(fabsf(v));
        float d = a / 127.f;
        float id = d > 0.f ? 1.f / d : 0.f;
        int q = ok ? __float2int_rn(v * id) : 0;
        if (ok) xq[(i64)blockIdx.x * K + i] = (i8)q;
        int qs = q;
        for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffff, qs, o);
        if (ok && (threadIdx.x & 31) == 0) {
            const i64 bi = (i64)blockIdx.x * (K / 32) + i / 32;
            xd[bi] = d;
            xs[bi] = d * (float)qs;
        }
    }
    if (d_ss && blockIdx.x == 0 && threadIdx.x == 0) {
        *d_ss = 0.f;
        *d_cnt = 0;
    }
}

// Per-row RMSNorm * w -> optional Hadamard-32 -> q8 + xd + xs.
KERNEL llmrq_norm_q8_xs_had(const float* x, const float* w, int K, float eps, int had,
                            i8* xq, float* xd, float* xs, float* d_ss, int* d_cnt) {
    const float* xr = x + (i64)blockIdx.x * K;
    float ss = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) ss += xr[i] * xr[i];
    const float r = rsqrtf(block_sum(ss) / K + eps);
    for (int i0 = 0; i0 < K; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const bool ok = i < K;
        float v = ok ? xr[i] * r * w[i] : 0.f;
        if (had) v = fwht32(v);
        const float a = warp_max(fabsf(v));
        const float d = a / 127.f;
        const float id = d > 0.f ? 1.f / d : 0.f;
        const int q = ok ? __float2int_rn(v * id) : 0;
        if (ok) xq[(i64)blockIdx.x * K + i] = (i8)q;
        int qs = q;
        for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffff, qs, o);
        if (ok && (threadIdx.x & 31) == 0) {
            const i64 bi = (i64)blockIdx.x * (K / 32) + i / 32;
            xd[bi] = d;
            xs[bi] = d * (float)qs;
        }
    }
    if (d_ss && blockIdx.x == 0 && threadIdx.x == 0) {
        *d_ss = 0.f;
        if (d_cnt) *d_cnt = 0;
    }
}

// h = silu(gu[:, :F]) * gu[:, F:] quantized to q8 (decode path, fp32 in). grid (ceil(F/256), M),
// blockDim 256, F % 32 == 0. No early exit: every lane reaches the warp_max.
KERNEL llm_silu_q8(const float* gu, int F, i8* xq, float* xd) {
    const int m = blockIdx.y;
    const float* g = gu + (i64)m * 2 * F;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool ok = i < F;
    float v = ok ? silu(g[i]) * g[F + i] : 0.f;
    float a = warp_max(fabsf(v));
    float d = a / 127.f;
    float id = d > 0.f ? 1.f / d : 0.f;
    if (ok) xq[(i64)m * F + i] = (i8)__float2int_rn(v * id);
    if (ok && (threadIdx.x & 31) == 0) xd[(i64)m * (F / 32) + i / 32] = d;
}

// fp16 version for the prefill path: out[m, i] = silu(gu[m, i]) * gu[m, F + i]
KERNEL llm_silu_h(const __half* gu, int F, int M, __half* out) {
    const i64 id = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (i64)M * F) return;
    const i64 m = id / F, i = id % F;
    const __half* g = gu + m * 2 * F;
    out[id] = __float2half(silu(__half2float(g[i])) * __half2float(g[F + i]));
}

// Vectorized 8x fp16 SwiGLU for prefill (F % 8 == 0): grid (ceil(F/2048), M, 1), block 256.
KERNEL llm_silu_h8(const __half* __restrict__ gu, int F, __half* __restrict__ out) {
    const int i8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i8 >= F) return;
    const i64 m = blockIdx.y;
    const __half* g = gu + m * 2 * F;
    const uint4 gv = *reinterpret_cast<const uint4*>(g + i8);
    const uint4 uv = *reinterpret_cast<const uint4*>(g + F + i8);
    const __half2* gh = reinterpret_cast<const __half2*>(&gv);
    const __half2* uh = reinterpret_cast<const __half2*>(&uv);
    uint4 ov;
    __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 gf = __half22float2(gh[j]);
        const float2 uf = __half22float2(uh[j]);
        oh[j] = __floats2half2_rn(silu(gf.x) * uf.x, silu(gf.y) * uf.y);
    }
    *reinterpret_cast<uint4*>(out + m * F + i8) = ov;
}

__device__ __forceinline__ float gelu_tanh(float x) {
    const float c = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.f + tanhf(c));
}

// GeGLU (Gemma / Gemma 2 / Gemma 3): h = gelu_tanh(gu[:, :F]) * gu[:, F:] -> q8.
KERNEL llm_geglu_q8(const float* gu, int F, i8* xq, float* xd) {
    const int m = blockIdx.y;
    const float* g = gu + (i64)m * 2 * F;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool ok = i < F;
    float v = ok ? gelu_tanh(g[i]) * g[F + i] : 0.f;
    float a = warp_max(fabsf(v));
    float d = a / 127.f;
    float id = d > 0.f ? 1.f / d : 0.f;
    if (ok) xq[(i64)m * F + i] = (i8)__float2int_rn(v * id);
    if (ok && (threadIdx.x & 31) == 0) xd[(i64)m * (F / 32) + i / 32] = d;
}

// GeGLU fp16 version for prefill.
KERNEL llm_geglu_h(const __half* gu, int F, int M, __half* out) {
    const i64 id = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (i64)M * F) return;
    const i64 m = id / F, i = id % F;
    const __half* g = gu + m * 2 * F;
    out[id] = __float2half(gelu_tanh(__half2float(g[i])) * __half2float(g[F + i]));
}

// In-place scale (e.g. Gemma sqrt(d) embedding scaling).
KERNEL llm_scale(float* x, i64 n, float s) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

// In-place scaleless RMSNorm on fp32 rows [M, K] (Muse-Glimmer token embeddings).
KERNEL llm_rms_norm_inplace(float* x, int K, float eps) {
    float* xr = x + (i64)blockIdx.x * K;
    float ss = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) ss += xr[i] * xr[i];
    const float r = rsqrtf(block_sum(ss) / (float)K + eps);
    for (int i = threadIdx.x; i < K; i += blockDim.x) xr[i] *= r;
}

// Residual add with RMSNorm on branch output: x[m, i] += rms_norm(y[m, :], eps)[i] * w[i].
KERNEL llm_rms_norm_add(float* x, const float* y, const float* w, int K, float eps) {
    float* xr = x + (i64)blockIdx.x * K;
    const float* yr = y + (i64)blockIdx.x * K;
    float ss = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) ss += yr[i] * yr[i];
    const float r = rsqrtf(block_sum(ss) / (float)K + eps);
    for (int i = threadIdx.x; i < K; i += blockDim.x) xr[i] += yr[i] * r * w[i];
}

// Per-row RMSNorm * w + optional Hadamard-32 -> fp16 (K % 32 == 0). grid (M, 1, 1), block 256.
KERNEL llm_norm_h_had(const float* __restrict__ x, const float* __restrict__ w, int K, float eps, int had, __half* __restrict__ out) {
    const float* xr = x + (i64)blockIdx.x * K;
    __half* yr = out + (i64)blockIdx.x * K;
    float ss = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) ss += xr[i] * xr[i];
    const float r = rsqrtf(block_sum(ss) / (float)K + eps);
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = xr[i] * r * w[i];
        if (had) v = fwht32(v);
        yr[i] = __float2half_rn(v);
    }
}

// In-place Hadamard-32 on fp16 activations (n % 32 == 0). grid (ceil(n/256), 1, 1), block 256.
KERNEL llm_fwht32_h(__half* __restrict__ x, i64 n) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = __float2half_rn(fwht32(__half2float(x[i])));
    }
}

// Residual add with inverse Hadamard-32 on branch output + RMSNorm (K % 32 == 0).
// Orthogonal H32 preserves L2 norm, so ss is computed directly on y before rotating.
KERNEL llm_rms_norm_add_had(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ w, int K, float eps, int had) {
    float* xr = x + (i64)blockIdx.x * K;
    const float* yr = y + (i64)blockIdx.x * K;
    float ss = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) ss += yr[i] * yr[i];
    const float r = rsqrtf(block_sum(ss) / (float)K + eps);
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = yr[i];
        if (had) v = fwht32(v);
        xr[i] += v * r * w[i];
    }
}

// Residual add with inverse Hadamard-32 on fp16 branch output + RMSNorm (K % 32 == 0).
// Orthogonal H32 preserves L2 norm, so ss is computed directly on y before rotating.
KERNEL llm_rms_norm_add_h_had(float* __restrict__ x, const __half* __restrict__ y, const float* __restrict__ w, int K, float eps, int had) {
    float* xr = x + (i64)blockIdx.x * K;
    const __half* yr = y + (i64)blockIdx.x * K;
    float ss = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        const float v = __half2float(yr[i]);
        ss += v * v;
    }
    const float r = rsqrtf(block_sum(ss) / (float)K + eps);
    for (int i0 = 0; i0 < K; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const bool ok = i < K;
        float v = ok ? __half2float(yr[i]) : 0.f;
        if (had) v = fwht32(v);
        if (ok) xr[i] += v * r * w[i];
    }
}

// Fused post-norm residual add (fp16 branch y + optional H32) + next pre-norm (optional H32) -> fp16 out_h.
// grid (M, 1, 1), block 256, K % 32 == 0.
KERNEL llm_rms_norm_add_norm_h_had(float* __restrict__ x, const __half* __restrict__ y,
                                   const float* __restrict__ w_post, const float* __restrict__ w_next,
                                   int K, float post_eps, float next_eps, int had_y, int had_next,
                                   __half* __restrict__ out_h) {
    const i64 row = (i64)blockIdx.x * K;
    float* xr = x + row;
    const __half* yr = y + row;
    float ss_y = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        const float v = __half2float(yr[i]);
        ss_y += v * v;
    }
    const float ry = rsqrtf(block_sum(ss_y) / (float)K + post_eps);
    float ss_x = 0.f;
    for (int i0 = 0; i0 < K; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const bool ok = i < K;
        float v = ok ? __half2float(yr[i]) : 0.f;
        if (had_y) v = fwht32(v);
        if (ok) {
            const float xv = xr[i] + v * ry * w_post[i];
            xr[i] = xv;
            ss_x += xv * xv;
        }
    }
    if (!w_next) return;
    const float rx = rsqrtf(block_sum(ss_x) / (float)K + next_eps);
    __half* oh = out_h + row;
    for (int i0 = 0; i0 < K; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const bool ok = i < K;
        float v = ok ? xr[i] * rx * w_next[i] : 0.f;
        if (had_next) v = fwht32(v);
        if (ok) oh[i] = __float2half_rn(v);
    }
}

// Fused sigmoid attention gate + optional Hadamard-32 on fp16 activations (n % 32 == 0).
// grid (ceil(n/256), 1, 1), block 256.
KERNEL llm_mul_sigm_fwht32_h(__half* __restrict__ x, const __half* __restrict__ gate, i64 n, int had) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    const bool ok = i < n;
    float v = ok ? __half2float(x[i]) : 0.f;
    if (ok && gate) {
        const float g = __half2float(gate[i]);
        v /= (1.f + __expf(-g));
    }
    if (had) v = fwht32(v);
    if (ok) x[i] = __float2half_rn(v);
}

// Residual add with inverse Hadamard-32 (n % 32 == 0): x[i] += fwht32(y[i]). grid (ceil(n/256), 1, 1), block 256.
KERNEL llm_fwht32_add(float* __restrict__ x, const float* __restrict__ y, i64 n) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += fwht32(y[i]);
}

// Copy M rows of D floats from x [M, D] into interleaved fp16 cap_buf [M, n_cap * D] at slice ci.
// grid (ceil(D/256), M, 1), block 256.
KERNEL llm_cap_hidden(const float* __restrict__ x, __half* __restrict__ cap_buf, int D, int n_cap, int ci) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        cap_buf[((i64)m * n_cap + ci) * D + i] = __float2half_rn(x[(i64)m * D + i]);
    }
}

// Fused post-norm residual add + optional zero of y + next-norm q8/xd/xs + optional d_ss reset.
// grid (M, 1, 1), block 1024, K % 32 == 0.
KERNEL llm_rms_norm_add_q8_xs(float* __restrict__ x, float* __restrict__ y, const float* __restrict__ w_post,
                              const float* __restrict__ w_next, int K, float post_eps, float next_eps, int zero_y,
                              i8* __restrict__ xq, float* __restrict__ xd, float* __restrict__ xs, float* d_ss) {
    const int m = blockIdx.x;
    float* xr = x + (i64)m * K;
    float* yr = y + (i64)m * K;
    float ss_y = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        const float v = yr[i];
        ss_y += v * v;
    }
    const float ry = rsqrtf(block_sum(ss_y) / (float)K + post_eps);
    float ss_x = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        const float xv = xr[i] + yr[i] * ry * w_post[i];
        xr[i] = xv;
        if (zero_y) yr[i] = 0.f;
        ss_x += xv * xv;
    }
    if (d_ss && m == 0 && threadIdx.x == 0) *d_ss = 0.f;
    if (!w_next) return;
    const float rx = rsqrtf(block_sum(ss_x) / (float)K + next_eps);
    for (int i0 = 0; i0 < K; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const bool ok = i < K;
        const float v = ok ? xr[i] * rx * w_next[i] : 0.f;
        const float a = warp_max(fabsf(v));
        const float d = a / 127.f;
        const float id = d > 0.f ? 1.f / d : 0.f;
        const int q = ok ? __float2int_rn(v * id) : 0;
        if (ok) xq[(i64)m * K + i] = (i8)q;
        int qs = q;
        for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffff, qs, o);
        if (ok && (threadIdx.x & 31) == 0) {
            const i64 bi = (i64)m * (K / 32) + (i >> 5);
            xd[bi] = d;
            xs[bi] = d * (float)qs;
        }
    }
}

// Fused post-norm residual add + optional zero of y + next-norm (with optional Hadamard-32) -> q8/xd/xs.
KERNEL llm_rms_norm_add_q8_xs_had(float* __restrict__ x, float* __restrict__ y, const float* __restrict__ w_post,
                                  const float* __restrict__ w_next, int K, float post_eps, float next_eps, int zero_y,
                                  int had_next, i8* __restrict__ xq, float* __restrict__ xd, float* __restrict__ xs,
                                  float* d_ss) {
    const int m = blockIdx.x;
    float* xr = x + (i64)m * K;
    float* yr = y + (i64)m * K;
    float ss_y = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        const float v = yr[i];
        ss_y += v * v;
    }
    const float ry = rsqrtf(block_sum(ss_y) / (float)K + post_eps);
    float ss_x = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        const float xv = xr[i] + yr[i] * ry * w_post[i];
        xr[i] = xv;
        if (zero_y) yr[i] = 0.f;
        ss_x += xv * xv;
    }
    if (d_ss && m == 0 && threadIdx.x == 0) *d_ss = 0.f;
    if (!w_next) return;
    const float rx = rsqrtf(block_sum(ss_x) / (float)K + next_eps);
    for (int i0 = 0; i0 < K; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const bool ok = i < K;
        float v = ok ? xr[i] * rx * w_next[i] : 0.f;
        if (had_next) v = fwht32(v);
        const float a = warp_max(fabsf(v));
        const float d = a / 127.f;
        const float id = d > 0.f ? 1.f / d : 0.f;
        const int q = ok ? __float2int_rn(v * id) : 0;
        if (ok) xq[(i64)m * K + i] = (i8)q;
        int qs = q;
        for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffff, qs, o);
        if (ok && (threadIdx.x & 31) == 0) {
            const i64 bi = (i64)m * (K / 32) + (i >> 5);
            xd[bi] = d;
            xs[bi] = d * (float)qs;
        }
    }
}

// Fused decode attention merge + optional sigmoid gate -> q8/xd/xs. grid (H, M, 1), block 128.
KERNEL llm_attn_merge_xs(const float* __restrict__ part, int nsplit_max, const int* __restrict__ dpos,
                         const float* __restrict__ agate, i8* __restrict__ xq, float* __restrict__ xd,
                         float* __restrict__ xs) {
    const int D = 128;
    const int h = blockIdx.x, row = blockIdx.y, t = threadIdx.x, H = gridDim.x;
    (void)dpos;
    const float* pp = part + ((i64)row * H + h) * nsplit_max * (D + 2);
    float M = NEG_INF;
    for (int s = 0; s < nsplit_max; ++s) {
        const float* p = pp + (i64)s * (D + 2);
        if (p[1] > 0.f) M = fmaxf(M, p[0]);
    }
    float num = 0.f, den = 0.f;
    for (int s = 0; s < nsplit_max; ++s) {
        const float* p = pp + (i64)s * (D + 2);
        if (p[1] > 0.f) {
            const float w = __expf(p[0] - M);
            den += w * p[1];
            num += w * p[2 + t];
        }
    }
    const i64 idx = (i64)row * H * D + h * D + t;
    float v = num / den;
    if (agate) v /= (1.f + __expf(-agate[idx]));
    const float a = warp_max(fabsf(v));
    const float d = a / 127.f, id = d > 0.f ? 1.f / d : 0.f;
    const int q = __float2int_rn(v * id);
    xq[idx] = (i8)q;
    int qs = q;
    for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffff, qs, o);
    if ((t & 31) == 0) {
        const i64 bi = idx >> 5;
        xd[bi] = d;
        if (xs) xs[bi] = d * (float)qs;
    }
}

__device__ __forceinline__ int attn_active_nsp(int pos0, int M, int sw, int nsp) {
    const int L_max = pos0 + M;
    const int min_k = (sw > 0 && pos0 + 1 > sw) ? (pos0 + 1 - sw) : 0;
    const int n_valid = L_max - min_k;
    return min(nsp, max(1, (n_valid + 127) >> 7));
}

// Fused decode attention merge + optional sigmoid gate + optional Hadamard-32 -> q8/xd/xs.
KERNEL llm_attn_merge_xs_had(const float* __restrict__ part, int nsplit_max, const int* __restrict__ dpos,
                             int sw, const float* __restrict__ agate, int had, i8* __restrict__ xq,
                             float* __restrict__ xd, float* __restrict__ xs) {
    const int D = 128;
    const int h = blockIdx.x, row = blockIdx.y, t = threadIdx.x, H = gridDim.x;
    const int active_nsp = attn_active_nsp(*dpos, gridDim.y, sw, nsplit_max);
    const float* pp = part + ((i64)row * H + h) * nsplit_max * (D + 2);
    float M = NEG_INF;
    for (int s = 0; s < active_nsp; ++s) {
        const float* p = pp + (i64)s * (D + 2);
        if (p[1] > 0.f) M = fmaxf(M, p[0]);
    }
    float num = 0.f, den = 0.f;
    for (int s = 0; s < active_nsp; ++s) {
        const float* p = pp + (i64)s * (D + 2);
        if (p[1] > 0.f) {
            const float w = __expf(p[0] - M);
            den += w * p[1];
            num += w * p[2 + t];
        }
    }
    const i64 idx = (i64)row * H * D + h * D + t;
    float v = num / den;
    if (agate) v /= (1.f + __expf(-agate[idx]));
    if (had) v = fwht32(v);
    const float a = warp_max(fabsf(v));
    const float d = a / 127.f, id = d > 0.f ? 1.f / d : 0.f;
    const int q = __float2int_rn(v * id);
    xq[idx] = (i8)q;
    int qs = q;
    for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffff, qs, o);
    if ((t & 31) == 0) {
        const i64 bi = idx >> 5;
        xd[bi] = d;
        if (xs) xs[bi] = d * (float)qs;
    }
}

// Attention output sigmoid gate -> q8: v = a[m, i] * sigmoid(g[m, i]). grid (ceil(K/256), M), block 256.
KERNEL llm_mul_sigm_q8(const float* a, const float* g, int K, i8* xq, float* xd) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool ok = i < K;
    const i64 idx = (i64)m * K + i;
    const float v = ok ? a[idx] / (1.f + __expf(-g[idx])) : 0.f;
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.f;
    const float id = d > 0.f ? 1.f / d : 0.f;
    if (ok) xq[idx] = (i8)__float2int_rn(v * id);
    if (ok && (threadIdx.x & 31) == 0) xd[(i64)m * (K / 32) + i / 32] = d;
}

// In-place fp16 attention output sigmoid gate: a[i] *= sigmoid(g[i]).
KERNEL llm_mul_sigm_h(__half* a, const __half* g, i64 n) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float av = __half2float(a[i]);
        const float gv = __half2float(g[i]);
        a[i] = __float2half(av / (1.f + __expf(-gv)));
    }
}

// Logit multiplier and optional tanh softcap: y = cap * tanh((x * scale) / cap).
KERNEL llm_logit_scale_softcap(float* logits, i64 n, float scale, float cap) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = logits[i] * scale;
        if (cap > 0.f) v = cap * tanhf(v / cap);
        logits[i] = v;
    }
}

// Graph-safe zero fill for fp32 scratch buffers.
KERNEL llm_zero_f32(float* p, i64 n) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = 0.f;
}

// Per-head Q/K RMSNorm in-place on fused qkv buffer (Qwen3 / Gemma 3 / OLMo 2).
// grid (M, H + Hk, 1), block D (128).
KERNEL llm_qk_norm(float* yf, __half* yh, const float* qw, const float* kw,
                   int H, int Hk, int D, int Dsrc, int stride, float eps) {
    const int m = blockIdx.x, head = blockIdx.y, t = threadIdx.x;
    const bool is_q = head < H;
    const int col = is_q ? (head * D) : (H * D + (head - H) * D);
    const i64 idx = (i64)m * stride + col + t;
    const float v = (t < Dsrc) ? (yf ? yf[idx] : __half2float(yh[idx])) : 0.f;
    const float r = rsqrtf(block_sum(v * v) / (float)Dsrc + eps);
    if (t < Dsrc) {
        const float w = is_q ? qw[t] : kw[t];
        const float o = v * r * w;
        if (yf) yf[idx] = o;
        else yh[idx] = __float2half(o);
    }
}

// ---------------------------------------------------------------- decode GEMV (dp4a)

__device__ __forceinline__ int ldi(const i8* p) { return *reinterpret_cast<const int*>(p); }

template <int B>
__device__ __forceinline__ void dot_q4k(const u8* row, int nblk, const i8* xq, const float* xd, int K, int lane, float* acc) {
    const int t8 = lane & 7, j = t8 >> 1, h16 = (t8 & 1) * 16;
#pragma unroll 2
    for (int blk = lane >> 3; blk < nblk; blk += 4) {
        const u8* b = row + (i64)blk * 144;
        const uint4 hdr = *reinterpret_cast<const uint4*>(b);
        const uint4 q = *reinterpret_cast<const uint4*>(b + 16 + j * 32 + h16);
        const u8* sc = reinterpret_cast<const u8*>(&hdr) + 4;
        int s0, m0, s1, m1;
        scale_min_k4(2 * j, sc, s0, m0);
        scale_min_k4(2 * j + 1, sc, s1, m1);
        const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
        const float d = __low2float(dd), dmin = __high2float(dd);
        const int qq[4] = {(int)q.x, (int)q.y, (int)q.z, (int)q.w};
#pragma unroll
        for (int c = 0; c < B; ++c) {
            const i8* xc = xq + (i64)c * K + blk * 256 + j * 64 + h16;
            const int4 xl = *reinterpret_cast<const int4*>(xc);
            const int4 xh = *reinterpret_cast<const int4*>(xc + 32);
            const int xlv[4] = {xl.x, xl.y, xl.z, xl.w}, xhv[4] = {xh.x, xh.y, xh.z, xh.w};
            int sl = 0, sh = 0, ul = 0, uh = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sl = __dp4a(qq[i] & 0x0F0F0F0F, xlv[i], sl);
                sh = __dp4a((qq[i] >> 4) & 0x0F0F0F0F, xhv[i], sh);
                ul = __dp4a(0x01010101, xlv[i], ul);
                uh = __dp4a(0x01010101, xhv[i], uh);
            }
            const float* xdc = xd + (i64)c * (K / 32) + blk * 8 + 2 * j;
            acc[c] += xdc[0] * (d * s0 * sl - dmin * m0 * ul) + xdc[1] * (d * s1 * sh - dmin * m1 * uh);
        }
    }
}

template <int B>
__device__ __forceinline__ void dot_q5k(const u8* row, int nblk, const i8* xq, const float* xd, int K, int lane, float* acc) {
    const int t8 = lane & 7, j = t8 >> 1, h16 = (t8 & 1) * 16;
    for (int blk = lane >> 3; blk < nblk; blk += 4) {
        const u8* b = row + (i64)blk * 176;
        const uint4 hdr = *reinterpret_cast<const uint4*>(b);
        const uint4 qh = *reinterpret_cast<const uint4*>(b + 16 + h16);
        const uint4 q = *reinterpret_cast<const uint4*>(b + 48 + j * 32 + h16);
        const u8* sc = reinterpret_cast<const u8*>(&hdr) + 4;
        int s0, m0, s1, m1;
        scale_min_k4(2 * j, sc, s0, m0);
        scale_min_k4(2 * j + 1, sc, s1, m1);
        const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
        const float d = __low2float(dd), dmin = __high2float(dd);
        const int qq[4] = {(int)q.x, (int)q.y, (int)q.z, (int)q.w};
        const int hh[4] = {(int)qh.x, (int)qh.y, (int)qh.z, (int)qh.w};
        int lo[4], hi[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            lo[i] = (qq[i] & 0x0F0F0F0F) | (((hh[i] >> (2 * j)) & 0x01010101) << 4);
            hi[i] = ((qq[i] >> 4) & 0x0F0F0F0F) | (((hh[i] >> (2 * j + 1)) & 0x01010101) << 4);
        }
#pragma unroll
        for (int c = 0; c < B; ++c) {
            const i8* xc = xq + (i64)c * K + blk * 256 + j * 64 + h16;
            const int4 xl = *reinterpret_cast<const int4*>(xc);
            const int4 xh = *reinterpret_cast<const int4*>(xc + 32);
            const int xlv[4] = {xl.x, xl.y, xl.z, xl.w}, xhv[4] = {xh.x, xh.y, xh.z, xh.w};
            int sl = 0, sh = 0, ul = 0, uh = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sl = __dp4a(lo[i], xlv[i], sl);
                sh = __dp4a(hi[i], xhv[i], sh);
                ul = __dp4a(0x01010101, xlv[i], ul);
                uh = __dp4a(0x01010101, xhv[i], uh);
            }
            const float* xdc = xd + (i64)c * (K / 32) + blk * 8 + 2 * j;
            acc[c] += xdc[0] * (d * s0 * sl - dmin * m0 * ul) + xdc[1] * (d * s1 * sh - dmin * m1 * uh);
        }
    }
}

template <int B>
__device__ __forceinline__ void dot_q6k(const u8* row, int nblk, const i8* xq, const float* xd, int K, int lane, float* acc) {
    const int t8 = lane & 7, n = t8 >> 2, l0 = (t8 & 3) * 8;
    for (int blk = lane >> 3; blk < nblk; blk += 4) {
        const u8* b = row + (i64)blk * 216;
        const uint2 qa = *reinterpret_cast<const uint2*>(b + n * 64 + l0);
        const uint2 qb = *reinterpret_cast<const uint2*>(b + n * 64 + 32 + l0);
        const uint2 qh = *reinterpret_cast<const uint2*>(b + 128 + n * 32 + l0);
        const i8* sc = reinterpret_cast<const i8*>(b + 192) + n * 8 + (l0 >> 4);
        const float d = h2f(b + 208);
        const int ua[2] = {(int)qa.x, (int)qa.y}, ub[2] = {(int)qb.x, (int)qb.y}, uh[2] = {(int)qh.x, (int)qh.y};
        int u[4][2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u[0][i] = (ua[i] & 0x0F0F0F0F) | ((uh[i] & 0x03030303) << 4);
            u[1][i] = (ub[i] & 0x0F0F0F0F) | (((uh[i] >> 2) & 0x03030303) << 4);
            u[2][i] = ((ua[i] >> 4) & 0x0F0F0F0F) | (((uh[i] >> 4) & 0x03030303) << 4);
            u[3][i] = ((ub[i] >> 4) & 0x0F0F0F0F) | (((uh[i] >> 6) & 0x03030303) << 4);
        }
#pragma unroll
        for (int c = 0; c < B; ++c) {
            const i8* xc = xq + (i64)c * K + blk * 256 + n * 128 + l0;
            const float* xdc = xd + (i64)c * (K / 32) + blk * 8 + n * 4;
            float s = 0.f;
#pragma unroll
            for (int qd = 0; qd < 4; ++qd) {
                const int2 xv = *reinterpret_cast<const int2*>(xc + qd * 32);
                int su = __dp4a(u[qd][0], xv.x, 0);
                su = __dp4a(u[qd][1], xv.y, su);
                int sx = __dp4a(0x01010101, xv.x, 0);
                sx = __dp4a(0x01010101, xv.y, sx);
                s += xdc[qd] * (float)sc[qd * 2] * (float)(su - 32 * sx);
            }
            acc[c] += d * s;
        }
    }
}

template <int B>
__device__ __forceinline__ void dot_q8_0(const u8* row, int nblk, const i8* xq, const float* xd, int K, int lane, float* acc) {
    const int t4 = lane & 3;
    for (int blk = lane >> 2; blk < nblk; blk += 8) {
        const u8* b = row + (i64)blk * 36;
        const float d = h2f(b);
        const int q0 = *reinterpret_cast<const int*>(b + 4 + t4 * 8);
        const int q1 = *reinterpret_cast<const int*>(b + 8 + t4 * 8);
#pragma unroll
        for (int c = 0; c < B; ++c) {
            const i8* xc = xq + (i64)c * K + blk * 32 + t4 * 8;
            const int2 xv = *reinterpret_cast<const int2*>(xc);
            int s = __dp4a(q0, xv.x, 0);
            s = __dp4a(q1, xv.y, s);
            acc[c] += d * xd[(i64)c * (K / 32) + blk] * s;
        }
    }
}

template <int B>
__device__ __forceinline__ void dot_q4_0(const u8* row, int nblk, const i8* xq, const float* xd, int K, int lane, float* acc) {
    const int t4 = lane & 3;
    for (int blk = lane >> 2; blk < nblk; blk += 8) {
        const u8* b = row + (i64)blk * 20;
        const float d = h2f(b);
        const int q = *reinterpret_cast<const int*>(b + 4 + t4 * 4);
#pragma unroll
        for (int c = 0; c < B; ++c) {
            const i8* xc = xq + (i64)c * K + blk * 32 + t4 * 4;
            const int xl = ldi(xc), xh = ldi(xc + 16);
            int s = __dp4a(q & 0x0F0F0F0F, xl, 0);
            s = __dp4a((q >> 4) & 0x0F0F0F0F, xh, s);
            int sx = __dp4a(0x01010101, xl, 0);
            sx = __dp4a(0x01010101, xh, sx);
            acc[c] += d * xd[(i64)c * (K / 32) + blk] * (float)(s - 8 * sx);
        }
    }
}

template <int B>
__device__ __forceinline__ void dot_lq4_64(const u8* row, int nblk, const i8* xq, const float* xd, int K, int lane, float* acc) {
    const int t16 = lane & 15;
    const int p = t16 >> 2;
    const int q16 = t16 & 3;
    const int h32 = q16 >> 1;
    const int l0 = q16 * 16;
#pragma unroll 2
    for (int blk = lane >> 4; blk < nblk; blk += 2) {
        const u8* b = row + (i64)blk * 272;
        const uint4 hdr = *reinterpret_cast<const uint4*>(b);
        const uint4 q = *reinterpret_cast<const uint4*>(b + 16 + p * 64 + l0);
        const u8* sc = reinterpret_cast<const u8*>(&hdr) + 4;
        int s0, m0, s1, m1;
        scale_min_k4(2 * p, sc, s0, m0);
        scale_min_k4(2 * p + 1, sc, s1, m1);
        const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
        const float d = __low2float(dd), dmin = __high2float(dd);
        const int qq[4] = {(int)q.x, (int)q.y, (int)q.z, (int)q.w};
#pragma unroll
        for (int c = 0; c < B; ++c) {
            const i8* xc = xq + (i64)c * K + blk * 512 + p * 128 + l0;
            const int4 xl = *reinterpret_cast<const int4*>(xc);
            const int4 xh = *reinterpret_cast<const int4*>(xc + 64);
            const int xlv[4] = {xl.x, xl.y, xl.z, xl.w}, xhv[4] = {xh.x, xh.y, xh.z, xh.w};
            int sl = 0, sh = 0, ul = 0, uh = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sl = __dp4a(qq[i] & 0x0F0F0F0F, xlv[i], sl);
                sh = __dp4a((qq[i] >> 4) & 0x0F0F0F0F, xhv[i], sh);
                ul = __dp4a(0x01010101, xlv[i], ul);
                uh = __dp4a(0x01010101, xhv[i], uh);
            }
            const float* xdc = xd + (i64)c * (K / 32) + blk * 16 + 4 * p;
            acc[c] += xdc[h32] * (d * s0 * sl - dmin * m0 * ul)
                    + xdc[2 + h32] * (d * s1 * sh - dmin * m1 * uh);
        }
    }
}

// y[c, row] (+)= W[row, :] . x[c, :] for B activation columns. The output rows are the
// concatenation of up to three weight matrices (fused Q|K|V, gate|up), each with its own type.
// blockDim 128 = 4 warps, one row per warp.
template <int B>
__device__ void gemv_impl(const u8* w0, int t0, int n0, const u8* w1, int t1, int n1, const u8* w2, int t2, int n2,
                          const i8* xq, const float* xd, float* y, int K, int ldy, int accumulate) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    const int orow = row;
    if (row >= n0 + n1 + n2) return;
    const u8* w;
    int type;
    if (row < n0) {
        w = w0; type = t0;
    } else if (row < n0 + n1) {
        w = w1; type = t1; row -= n0;
    } else {
        w = w2; type = t2; row -= n0 + n1;
    }
    const u8* r = w + (i64)row * row_bytes(type, K);
    float acc[B];
#pragma unroll
    for (int c = 0; c < B; ++c) acc[c] = 0.f;
    switch (type) {
        case 0: dot_q4k<B>(r, K / 256, xq, xd, K, lane, acc); break;
        case 1: dot_q5k<B>(r, K / 256, xq, xd, K, lane, acc); break;
        case 2: dot_q6k<B>(r, K / 256, xq, xd, K, lane, acc); break;
        case 3: dot_q8_0<B>(r, K / 32, xq, xd, K, lane, acc); break;
        case 5: dot_lq4_64<B>(r, K / 512, xq, xd, K, lane, acc); break;
        default: dot_q4_0<B>(r, K / 32, xq, xd, K, lane, acc); break;
    }
#pragma unroll
    for (int c = 0; c < B; ++c) {
        float v = warp_sum(acc[c]);
        if (lane == 0) {
            float* o = y + (i64)c * ldy + orow;
            *o = accumulate ? *o + v : v;
        }
    }
}

#define GEMV_ARGS const u8* w0, int t0, int n0, const u8* w1, int t1, int n1, const u8* w2, int t2, int n2, \
    const i8* xq, const float* xd, float* y, int K, int ldy, int accumulate
#define GEMV_PASS w0, t0, n0, w1, t1, n1, w2, t2, n2, xq, xd, y, K, ldy, accumulate
KERNEL llm_gemv1(GEMV_ARGS) { gemv_impl<1>(GEMV_PASS); }
KERNEL llm_gemv2(GEMV_ARGS) { gemv_impl<2>(GEMV_PASS); }
KERNEL llm_gemv4(GEMV_ARGS) { gemv_impl<4>(GEMV_PASS); }
KERNEL llm_gemv8(GEMV_ARGS) { gemv_impl<8>(GEMV_PASS); }

// ---------------------------------------------------------------- RoPE + KV cache write

// One block per (row, head) over the fused qkv rows. Q heads are rotated into qf (fp32) or qh
// (fp16); K heads rotated and V heads copied into the KV cache at position pos0 + row.
// mode 0 = normal (adjacent pairs, llama), 1 = neox (halves). blockDim = D/2.
// kv8: 0 = fp16 cache (kc/vc); 1 = int8, 2 = int4 (two per byte, low nibble first, value+8),
// both with an fp16 scale per 32 values (kq/ks, vq/vs).
KERNEL llm_rope_kv(const float* qkvf, const __half* qkvh, int M, int H, int Hk, int D, int n_rot, int mode,
                   const float* inv_freq, float mscale, int pos0, const int* dpos,
                   float* qf, __half* qh, int kv8, __half* kc, __half* vc, i8* kq, __half* ks, i8* vq, __half* vs,
                   int kv_ring) {
    __shared__ float sv[512];
    const int m = blockIdx.x, head = blockIdx.y, t = threadIdx.x;
    const int p0 = dpos ? *dpos : pos0;
    const int pos = p0 + m;
    const int qd = H * D, kvd = Hk * D, S = qd + 2 * kvd;
    int col;
    if (head < H) col = head * D;
    else if (head < H + Hk) col = qd + (head - H) * D;
    else col = qd + kvd + (head - H - Hk) * D;
    const i64 base = (i64)m * S + col;
    const bool rot = head < H + Hk;
    // load pair (a, b)
    int ia, ib;
    if (mode == 0) { ia = 2 * t; ib = 2 * t + 1; }
    else { ia = (t < n_rot / 2) ? t : (t - n_rot / 2) + n_rot; ib = ia + ((t < n_rot / 2) ? n_rot / 2 : 1); }
    // neox: pairs (t, t + n_rot/2) for t < n_rot/2; dims >= n_rot are copied (handled by the generic path)
    float a, bb;
    if (mode == 0 || t < n_rot / 2) {
        a = qkvf ? qkvf[base + ia] : __half2float(qkvh[base + ia]);
        bb = qkvf ? qkvf[base + ib] : __half2float(qkvh[base + ib]);
    } else {
        // neox tail: t covers dims n_rot + 2*(t - n_rot/2) .. +1, unrotated
        ia = n_rot + 2 * (t - n_rot / 2);
        ib = ia + 1;
        a = ia < D ? (qkvf ? qkvf[base + ia] : __half2float(qkvh[base + ia])) : 0.f;
        bb = ib < D ? (qkvf ? qkvf[base + ib] : __half2float(qkvh[base + ib])) : 0.f;
    }
    const int fi = (mode == 0) ? t : t;  // frequency index of the pair
    if (rot && ((mode == 0 && 2 * t < n_rot) || (mode == 1 && t < n_rot / 2))) {
        float s, c;
        sincosf((float)pos * inv_freq[fi], &s, &c);
        s *= mscale;
        c *= mscale;
        float ra = a * c - bb * s, rb = a * s + bb * c;
        a = ra;
        bb = rb;
    }
    if (ia < D) sv[ia] = a;
    if (ib < D) sv[ib] = bb;
    __syncthreads();
    if (head < H) {
        const i64 o = (i64)m * qd + head * D;
        for (int i = t; i < D; i += blockDim.x) {
            if (qf) qf[o + i] = sv[i];
            else qh[o + i] = __float2half(sv[i]);
        }
        return;
    }
    const int kh = (head < H + Hk) ? head - H : head - H - Hk;
    const int slot = (kv_ring > 0) ? (pos % kv_ring) : pos;
    const i64 o = (i64)slot * kvd + kh * D;
    if (!kv8) {
        __half* dst = (head < H + Hk) ? kc : vc;
        for (int i = t; i < D; i += blockDim.x) dst[o + i] = __float2half(sv[i]);
    } else {
        i8* dq = (head < H + Hk) ? kq : vq;
        __half* ds = (head < H + Hk) ? ks : vs;
        // thread t quantizes elements 2t, 2t+1; 16 threads per group of 32
        float v0 = sv[2 * t], v1 = sv[2 * t + 1];
        float amax = fmaxf(fabsf(v0), fabsf(v1));
        for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        if (kv8 == 1) {
            float d = amax / 127.f, id = d > 0.f ? 1.f / d : 0.f;
            dq[o + 2 * t] = (i8)__float2int_rn(v0 * id);
            dq[o + 2 * t + 1] = (i8)__float2int_rn(v1 * id);
            if ((t & 15) == 0) ds[(o + 2 * t) / 32] = __float2half(d);
        } else {
            float d = amax / 7.f, id = d > 0.f ? 1.f / d : 0.f;
            int a = min(max(__float2int_rn(v0 * id), -8), 7) + 8;
            int b = min(max(__float2int_rn(v1 * id), -8), 7) + 8;
            reinterpret_cast<u8*>(dq)[(o + 2 * t) / 2] = (u8)(a | (b << 4));
            if ((t & 15) == 0) ds[(o + 2 * t) / 32] = __float2half(d);
        }
    }
}

// quantized KV rows [n values] -> fp16 (prefill attention over a q8 / q4 cache); mode as kv8
KERNEL llm_kv_deq(const i8* q, const __half* s, __half* out, i64 n, int mode) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = (mode == 1) ? (float)q[i] : (float)(((reinterpret_cast<const u8*>(q)[i >> 1] >> ((i & 1) * 4)) & 15) - 8);
    out[i] = __float2half(v * __half2float(s[i / 32]));
}

// Linearize [k_start .. k_start + n_pos) from a ring KV cache into contiguous fp16 [n_pos, kvd].
// mode: 0 = fp16 (kc), 1 = q8 (kq, ks), 2 = q4 (kq, ks).
KERNEL llm_kv_deq_ring(const __half* kc, const i8* q, const __half* s, __half* out,
                       int k_start, int n_pos, int kvd, int kv_ring, int mode) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    const i64 total = (i64)n_pos * kvd;
    if (i >= total) return;
    const int r = (int)(i / kvd);
    const int c = (int)(i % kvd);
    const int pos = k_start + r;
    const int slot = (kv_ring > 0) ? (pos % kv_ring) : pos;
    const i64 src = (i64)slot * kvd + c;
    if (mode == 0) {
        out[i] = kc[src];
    } else {
        const float v = (mode == 1)
            ? (float)q[src]
            : (float)(((reinterpret_cast<const u8*>(q)[src >> 1] >> ((src & 1) * 4)) & 15) - 8);
        out[i] = __float2half(v * __half2float(s[src >> 5]));
    }
}

// ---------------------------------------------------------------- decode attention (split-K)

#define DEC_C 64
// grid (H, nsplit, M), 128 threads. Each split loops over its slice of [min_k, L) in DEC_C tiles
// with online softmax so nsplit stays fixed (32) regardless of context length. Supports ring KV.
KERNEL llm_attn_dec(const float* q, const __half* kc, const __half* vc, const i8* kq, const __half* ks,
                    const i8* vq, const __half* vs, int kv8, int H, int Hk, const int* dpos, float scale,
                    int sw, int kv_ring, float* part) {
    const int D = 128;
    const int h = blockIdx.x, sp = blockIdx.y, row = blockIdx.z, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int L = *dpos + row + 1;
    q += (i64)row * H * D;
    const int min_k = (sw > 0 && L > sw) ? (L - sw) : 0;
    const int n_valid = L - min_k;
    const int nsp = gridDim.y;
    const int active_nsp = attn_active_nsp(*dpos, gridDim.z, sw, nsp);
    if (sp >= active_nsp) return;
    const int start = min_k + (int)(((i64)n_valid * sp) / active_nsp);
    const int end = min_k + (int)(((i64)n_valid * (sp + 1)) / active_nsp);
    float* pp = part + (((i64)row * H + h) * nsp + sp) * (D + 2);
    if (start >= end) {
        pp[2 + t] = 0.f;
        if (t == 0) { pp[0] = NEG_INF; pp[1] = 0.f; }
        return;
    }
    const int kh = h / (H / Hk), kvd = Hk * D;
    __shared__ float sc[DEC_C];
    const int g8 = lane & 7, sub = lane >> 3;
    float qr[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) qr[i] = q[(i64)h * D + g8 * 16 + i] * scale;

    float run_m = NEG_INF, run_l = 0.f, run_acc = 0.f;
    for (int p0 = start; p0 < end; p0 += DEC_C) {
        const int pn = min(DEC_C, end - p0);
        for (int base = warp * 4; base < pn; base += 16) {
            const int pi = base + sub;
            const int p = p0 + min(pi, pn - 1);
            const int slot = (kv_ring > 0) ? (p % kv_ring) : p;
            const i64 o = (i64)slot * kvd + kh * D + g8 * 16;
            float s = 0.f;
            if (!kv8) {
                const uint4* kp = reinterpret_cast<const uint4*>(kc + o);
                uint4 k0 = kp[0], k1 = kp[1];
                const __half2* a = reinterpret_cast<const __half2*>(&k0);
                const __half2* b = reinterpret_cast<const __half2*>(&k1);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fa = __half22float2(a[i]), fb = __half22float2(b[i]);
                    s += qr[2 * i] * fa.x + qr[2 * i + 1] * fa.y + qr[8 + 2 * i] * fb.x + qr[8 + 2 * i + 1] * fb.y;
                }
            } else if (kv8 == 1) {
                const uint4 kv = *reinterpret_cast<const uint4*>(kq + o);
                const i8* kb = reinterpret_cast<const i8*>(&kv);
                float ss = 0.f;
#pragma unroll
                for (int i = 0; i < 16; ++i) ss += qr[i] * (float)kb[i];
                s = ss * __half2float(ks[o / 32]);
            } else {
                const uint2 kv = *reinterpret_cast<const uint2*>(reinterpret_cast<const u8*>(kq) + o / 2);
                const u8* kb = reinterpret_cast<const u8*>(&kv);
                float ss = 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) ss += qr[2 * i] * (float)((kb[i] & 15) - 8) + qr[2 * i + 1] * (float)((kb[i] >> 4) - 8);
                s = ss * __half2float(ks[o / 32]);
            }
            s += __shfl_xor_sync(0xffffffff, s, 1);
            s += __shfl_xor_sync(0xffffffff, s, 2);
            s += __shfl_xor_sync(0xffffffff, s, 4);
            if (g8 == 0 && pi < pn) sc[pi] = s;
        }
        __syncthreads();
        float mx = NEG_INF;
        for (int i = t; i < pn; i += blockDim.x) mx = fmaxf(mx, sc[i]);
        mx = block_max(mx);
        float sum = 0.f;
        for (int i = t; i < pn; i += blockDim.x) {
            float e = __expf(sc[i] - mx);
            sc[i] = e;
            sum += e;
        }
        sum = block_sum(sum);
        float acc = 0.f;
        if (kv_ring == 0) {
            if (!kv8) {
                const __half* vp = vc + (i64)p0 * kvd + kh * D + t;
                for (int i = 0; i < pn; ++i) acc += sc[i] * __half2float(vp[(i64)i * kvd]);
            } else if (kv8 == 1) {
                const i8* vp = vq + (i64)p0 * kvd + kh * D + t;
                const __half* sp2 = vs + ((i64)p0 * kvd + kh * D + t) / 32;
                for (int i = 0; i < pn; ++i) acc += sc[i] * (float)vp[(i64)i * kvd] * __half2float(sp2[(i64)i * (kvd / 32)]);
            } else {
                const u8* vp = reinterpret_cast<const u8*>(vq) + ((i64)p0 * kvd + kh * D + t) / 2;
                const int sh = (t & 1) * 4;
                const __half* sp2 = vs + ((i64)p0 * kvd + kh * D + t) / 32;
                for (int i = 0; i < pn; ++i)
                    acc += sc[i] * (float)(((vp[(i64)i * (kvd / 2)] >> sh) & 15) - 8) * __half2float(sp2[(i64)i * (kvd / 32)]);
            }
        } else {
            const int sh = (t & 1) * 4;
            for (int i = 0; i < pn; ++i) {
                const int slot = (p0 + i) % kv_ring;
                const i64 vo = (i64)slot * kvd + kh * D + t;
                if (!kv8) {
                    acc += sc[i] * __half2float(vc[vo]);
                } else if (kv8 == 1) {
                    acc += sc[i] * (float)vq[vo] * __half2float(vs[vo >> 5]);
                } else {
                    const u8 b = reinterpret_cast<const u8*>(vq)[vo >> 1];
                    acc += sc[i] * (float)(((b >> sh) & 15) - 8) * __half2float(vs[vo >> 5]);
                }
            }
        }
        const float new_m = fmaxf(run_m, mx);
        const float alpha = (run_l > 0.f) ? __expf(run_m - new_m) : 0.f;
        const float beta = __expf(mx - new_m);
        run_acc = run_acc * alpha + acc * beta;
        run_l = run_l * alpha + sum * beta;
        run_m = new_m;
        __syncthreads();
    }
    pp[2 + t] = run_acc;
    if (t == 0) {
        pp[0] = run_m;
        pp[1] = run_l;
    }
}

// Batched split-K decode attention for M <= BM query tokens: reads K and V once across all M
// tokens instead of M times. Compile-time BM unrolls keep all accumulators in registers (zero spills).
// grid (H, nsplit, 1), block 128.
template <int BM>
__device__ void attn_dec_m_impl(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
                                const i8* __restrict__ kq, const __half* __restrict__ ks,
                                const i8* __restrict__ vq, const __half* __restrict__ vs,
                                int kv8, int H, int Hk, const int* __restrict__ dpos, int M, float scale,
                                int sw, int kv_ring, float* __restrict__ part) {
    const int D = 128;
    const int h = blockIdx.x, sp = blockIdx.y, nsp = gridDim.y, t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31, g8 = lane & 7, sub = lane >> 3;
    const int pos0 = *dpos;
    const int L_max = pos0 + M;
    const int min_k = (sw > 0 && pos0 + 1 > sw) ? (pos0 + 1 - sw) : 0;
    const int n_valid = L_max - min_k;
    const int active_nsp = attn_active_nsp(pos0, M, sw, nsp);
    if (sp >= active_nsp) return;
    const int start = min_k + (int)(((i64)n_valid * sp) / active_nsp);
    const int end = min_k + (int)(((i64)n_valid * (sp + 1)) / active_nsp);
    if (start >= end) {
        for (int m = 0; m < M; ++m) {
            float* pp = part + (((i64)m * H + h) * nsp + sp) * (D + 2);
            pp[2 + t] = 0.f;
            if (t == 0) { pp[0] = NEG_INF; pp[1] = 0.f; }
        }
        return;
    }

    const int kh = h / (H / Hk), kvd = Hk * D;
    __shared__ float qs[BM][128];
    __shared__ float sc[BM][16];
    __shared__ float sm_m[BM], sm_l[BM], sm_a[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        qs[m][t] = (m < M) ? (q[((i64)m * H + h) * D + t] * scale) : 0.f;
    }
    if (t < BM) {
        sm_m[t] = NEG_INF;
        sm_l[t] = 0.f;
    }
    __syncthreads();

    float run_acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) run_acc[m] = 0.f;
    const int pi = warp * 4 + sub;
    const int sh4 = (t & 1) * 4;
    int slot0 = (kv_ring > 0) ? (start % kv_ring) : start;

    for (int p0 = start; p0 < end; p0 += 16) {
        const int pn = min(16, end - p0);
        {
            const int di = min(pi, pn - 1);
            const int p = p0 + di;
            int slot = slot0 + di;
            if (kv_ring > 0 && slot >= kv_ring) slot -= kv_ring;
            const i64 o = (i64)slot * kvd + kh * D + g8 * 16;
            float kr[16];
            if (!kv8) {
                const uint4* kp = reinterpret_cast<const uint4*>(kc + o);
                const uint4 k0 = kp[0], k1 = kp[1];
                const __half2* a = reinterpret_cast<const __half2*>(&k0);
                const __half2* b = reinterpret_cast<const __half2*>(&k1);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 fa = __half22float2(a[i]), fb = __half22float2(b[i]);
                    kr[2 * i] = fa.x; kr[2 * i + 1] = fa.y;
                    kr[8 + 2 * i] = fb.x; kr[8 + 2 * i + 1] = fb.y;
                }
            } else if (kv8 == 1) {
                const uint4 kv = *reinterpret_cast<const uint4*>(kq + o);
                const i8* kb = reinterpret_cast<const i8*>(&kv);
                const float sck = __half2float(ks[o >> 5]);
#pragma unroll
                for (int i = 0; i < 16; ++i) kr[i] = (float)kb[i] * sck;
            } else {
                const uint2 kv = *reinterpret_cast<const uint2*>(reinterpret_cast<const u8*>(kq) + (o >> 1));
                const u8* kb = reinterpret_cast<const u8*>(&kv);
                const float sck = __half2float(ks[o >> 5]);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    kr[2 * i] = (float)((kb[i] & 15) - 8) * sck;
                    kr[2 * i + 1] = (float)((kb[i] >> 4) - 8) * sck;
                }
            }
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const float* qm = &qs[m][g8 * 16];
                float s = 0.f;
#pragma unroll
                for (int i = 0; i < 16; ++i) s = fmaf(kr[i], qm[i], s);
                s += __shfl_xor_sync(0xffffffff, s, 1);
                s += __shfl_xor_sync(0xffffffff, s, 2);
                s += __shfl_xor_sync(0xffffffff, s, 4);
                if (g8 == 0 && pi < pn) {
                    const int lim = pos0 + m;
                    const int lo = (sw > 0 && lim + 1 > sw) ? (lim + 1 - sw) : 0;
                    sc[m][pi] = (m < M && p >= lo && p <= lim) ? s : NEG_INF;
                }
            }
        }
        __syncthreads();

        if (t < BM) {
            float mx = NEG_INF;
            for (int i = 0; i < pn; ++i) mx = fmaxf(mx, sc[t][i]);
            if (mx > NEG_INF) {
                const float old_m = sm_m[t], old_l = sm_l[t];
                const float nm = fmaxf(old_m, mx);
                const float a = (old_l > 0.f) ? __expf(old_m - nm) : 0.f;
                float sum = 0.f;
                for (int i = 0; i < pn; ++i) {
                    const float e = (sc[t][i] > NEG_INF) ? __expf(sc[t][i] - nm) : 0.f;
                    sc[t][i] = e;
                    sum += e;
                }
                sm_a[t] = a;
                sm_l[t] = old_l * a + sum;
                sm_m[t] = nm;
            } else {
                for (int i = 0; i < pn; ++i) sc[t][i] = 0.f;
                sm_a[t] = 1.f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int m = 0; m < BM; ++m) run_acc[m] *= sm_a[m];

        int vslot = slot0;
        for (int i = 0; i < pn; ++i) {
            const i64 vo = (i64)vslot * kvd + kh * D + t;
            float vv;
            if (!kv8) {
                vv = __half2float(vc[vo]);
            } else if (kv8 == 1) {
                vv = (float)vq[vo] * __half2float(vs[vo >> 5]);
            } else {
                const u8 b = reinterpret_cast<const u8*>(vq)[vo >> 1];
                vv = (float)(((b >> sh4) & 15) - 8) * __half2float(vs[vo >> 5]);
            }
#pragma unroll
            for (int m = 0; m < BM; ++m) run_acc[m] = fmaf(sc[m][i], vv, run_acc[m]);
            if (kv_ring > 0) { if (++vslot == kv_ring) vslot = 0; }
            else { ++vslot; }
        }
        slot0 += pn;
        if (kv_ring > 0 && slot0 >= kv_ring) slot0 -= kv_ring;
        __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float* pp = part + (((i64)m * H + h) * nsp + sp) * (D + 2);
            pp[2 + t] = run_acc[m];
            if (t == 0) {
                pp[0] = sm_m[m];
                pp[1] = sm_l[m];
            }
        }
    }
}

KERNEL llm_attn_dec_m8(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
                       const i8* __restrict__ kq, const __half* __restrict__ ks,
                       const i8* __restrict__ vq, const __half* __restrict__ vs,
                       int kv8, int H, int Hk, const int* __restrict__ dpos, int M, float scale,
                       int sw, int kv_ring, float* __restrict__ part) {
    attn_dec_m_impl<8>(q, kc, vc, kq, ks, vq, vs, kv8, H, Hk, dpos, M, scale, sw, kv_ring, part);
}

KERNEL llm_attn_dec_m16(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
                        const i8* __restrict__ kq, const __half* __restrict__ ks,
                        const i8* __restrict__ vq, const __half* __restrict__ vs,
                        int kv8, int H, int Hk, const int* __restrict__ dpos, int M, float scale,
                        int sw, int kv_ring, float* __restrict__ part) {
    attn_dec_m_impl<16>(q, kc, vc, kq, ks, vq, vs, kv8, H, Hk, dpos, M, scale, sw, kv_ring, part);
}

// Merge the splits of each head; write the attention output as q8 (xq [H*D], xd [H*D/32]) and
// optionally fp32 (outf). grid H, 128 threads.
KERNEL llm_attn_merge(const float* part, int nsplit_max, const int* dpos, i8* xq, float* xd, float* outf) {
    const int D = 128;
    const int h = blockIdx.x, row = blockIdx.y, t = threadIdx.x, H = gridDim.x;
    (void)dpos;
    const float* pp = part + ((i64)row * H + h) * nsplit_max * (D + 2);
    xq += (i64)row * H * D;
    xd += (i64)row * H * D / 32;
    if (outf) outf += (i64)row * H * D;
    float M = NEG_INF;
    for (int s = 0; s < nsplit_max; ++s) {
        const float* p = pp + (i64)s * (D + 2);
        if (p[1] > 0.f) M = fmaxf(M, p[0]);
    }
    float num = 0.f, den = 0.f;
    for (int s = 0; s < nsplit_max; ++s) {
        const float* p = pp + (i64)s * (D + 2);
        if (p[1] > 0.f) {
            const float w = __expf(p[0] - M);
            den += w * p[1];
            num += w * p[2 + t];
        }
    }
    float v = num / den;
    if (outf) outf[h * D + t] = v;
    float a = warp_max(fabsf(v));
    float d = a / 127.f, id = d > 0.f ? 1.f / d : 0.f;
    xq[h * D + t] = (i8)__float2int_rn(v * id);
    if ((t & 31) == 0) xd[(h * D + t) / 32] = d;
}

// ---------------------------------------------------------------- prefill flash attention (fp16 mma)

__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(void* s, const void* g, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(s)), "l"(g), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }
__device__ __forceinline__ void ldsm_x4(u32* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(u32* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma_h(float* c, const u32* a, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 pack_h(float lo, float hi) {
    __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<u32*>(&v);
}

template <int D>
__device__ __forceinline__ void load_tile_h(__half* s, const __half* g, int row0, int nrows, int rs, int tid) {
    constexpr int CPR = D / 8, LD = D + 8;
#pragma unroll
    for (int i = tid; i < 64 * CPR; i += 128) {
        int r = i / CPR, c = (i % CPR) * 8;
        int gr = row0 + r;
        int ok = gr < nrows;
        const __half* src = g + (i64)(ok ? gr : 0) * rs + c;
        cp_async16(&s[r * LD + c], src, ok ? 16 : 0);
    }
}

// Causal attention for a chunk of M queries at absolute positions pos0..pos0+M-1 against keys
// 0..pos0+M-1 of the cache. Q/O [M, H*D] fp16 (row strides q_rs/o_rs), K/V [Nk, Hk*D] fp16.
// grid (ceil(M/64), H), 128 threads, smem 2*64*(D+8)*2 bytes.
KERNEL llm_flash(const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V,
                 __half* __restrict__ O, int M, int pos0, int H, int Hk, int q_rs, int kv_rs, int o_rs,
                 float scale_log2, int sw) {
    constexpr int D = 128, BN = 64, LD = D + 8, KT = D / 16;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* sK = reinterpret_cast<__half*>(smem_raw);
    __half* sV = sK + BN * LD;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int h = blockIdx.y, kvh = h / (H / Hk);
    const int q0 = blockIdx.x * 64;
    const int Nk = pos0 + M;
    const __half* Qp = Q + (i64)h * D;
    const __half* Kp = K + (i64)kvh * D;
    const __half* Vp = V + (i64)kvh * D;
    __half* Op = O + (i64)h * D;

    load_tile_h<D>(sK, Qp, q0, M, q_rs, tid);
    cp_commit();
    cp_wait0();
    __syncthreads();
    u32 qf[KT][4];
#pragma unroll
    for (int kk = 0; kk < KT; ++kk) ldsm_x4(qf[kk], &sK[(warp * 16 + (lane & 15)) * LD + kk * 16 + (lane >> 4) * 8]);
    __syncthreads();

    float o[D / 8][4];
#pragma unroll
    for (int i = 0; i < D / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;
    const int row0 = q0 + warp * 16 + (lane >> 2), row1 = row0 + 8;  // local query rows
    const int ap0 = pos0 + row0, ap1 = pos0 + row1;                  // absolute positions

    int n_tiles = (Nk + BN - 1) / BN;
    n_tiles = min(n_tiles, (pos0 + q0 + 63) / BN + 1);

    load_tile_h<D>(sK, Kp, 0, Nk, kv_rs, tid);
    cp_commit();
    for (int j = 0; j < n_tiles; ++j) {
        cp_wait0();
        __syncthreads();
        load_tile_h<D>(sV, Vp, j * BN, Nk, kv_rs, tid);
        cp_commit();

        float s[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < KT; ++kk) {
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                u32 kb[4];
                ldsm_x4(kb, &sK[(np * 16 + (lane & 7) + (lane >> 4) * 8) * LD + kk * 16 + ((lane >> 3) & 1) * 8]);
                mma_h(s[2 * np], qf[kk], kb[0], kb[1]);
                mma_h(s[2 * np + 1], qf[kk], kb[2], kb[3]);
            }
        }
        cp_wait0();
        __syncthreads();
        if (j + 1 < n_tiles) {
            load_tile_h<D>(sK, Kp, (j + 1) * BN, Nk, kv_rs, tid);
            cp_commit();
        }

        const int kbase = j * BN;
        if (kbase + BN > Nk || kbase + BN - 1 > pos0 + q0 || (sw > 0 && kbase < pos0 + q0 + 63 - sw + 1)) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    int key = kbase + nt * 8 + 2 * (lane & 3) + (e & 1);
                    int ap = (e < 2) ? ap0 : ap1;
                    if (key >= Nk || key > ap || (sw > 0 && ap - key >= sw)) s[nt][e] = NEG_INF;
                }
        }

        float mx0 = m0, mx1 = m1;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] *= scale_log2; s[nt][1] *= scale_log2; s[nt][2] *= scale_log2; s[nt][3] *= scale_log2;
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        const float r0 = (mx0 == NEG_INF) ? 0.f : mx0, r1 = (mx1 == NEG_INF) ? 0.f : mx1;
        const float a0 = exp2f(m0 - r0), a1 = exp2f(m1 - r1);
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - r0); s[nt][1] = exp2f(s[nt][1] - r0);
            s[nt][2] = exp2f(s[nt][2] - r1); s[nt][3] = exp2f(s[nt][3] - r1);
            ps0 += s[nt][0] + s[nt][1];
            ps1 += s[nt][2] + s[nt][3];
        }
        l0 = l0 * a0 + ps0;
        l1 = l1 * a1 + ps1;
        m0 = mx0; m1 = mx1;
#pragma unroll
        for (int i = 0; i < D / 8; ++i) { o[i][0] *= a0; o[i][1] *= a0; o[i][2] *= a1; o[i][3] *= a1; }

#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            u32 pa[4];
            pa[0] = pack_h(s[2 * kk][0], s[2 * kk][1]);
            pa[1] = pack_h(s[2 * kk][2], s[2 * kk][3]);
            pa[2] = pack_h(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            pa[3] = pack_h(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
            for (int dp = 0; dp < D / 16; ++dp) {
                u32 vb[4];
                ldsm_x4_t(vb, &sV[(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LD + dp * 16 + (lane >> 4) * 8]);
                mma_h(o[2 * dp], pa, vb[0], vb[1]);
                mma_h(o[2 * dp + 1], pa, vb[2], vb[3]);
            }
        }
    }

    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    const float i0 = 1.f / l0, i1 = 1.f / l1;
#pragma unroll
    for (int dt = 0; dt < D / 8; ++dt) {
        int col = dt * 8 + 2 * (lane & 3);
        if (row0 < M) *reinterpret_cast<__half2*>(&Op[(i64)row0 * o_rs + col]) = __floats2half2_rn(o[dt][0] * i0, o[dt][1] * i0);
        if (row1 < M) *reinterpret_cast<__half2*>(&Op[(i64)row1 * o_rs + col]) = __floats2half2_rn(o[dt][2] * i1, o[dt][3] * i1);
    }
}

// FP16-native Q4 (8 nibbles in u32) -> 8 halfs in uint4 via exact IEEE-754 exponent trick:
// 0x6400 | nibble = (half)(1024 + nibble); subtract 0x6408 (1032.0h) -> exact (nibble - 8), then multiply by scale.
__device__ __forceinline__ uint4 unpack_q4_8_h(u32 qv, __half2 sc2) {
    const __half2 c1032 = __halves2half2(__ushort_as_half(0x6408), __ushort_as_half(0x6408));
    const u32 u0 = 0x64006400u | (qv & 0x0000000fu) | ((qv & 0x000000f0u) << 12);
    const u32 u1 = 0x64006400u | ((qv >> 8) & 0x0000000fu) | ((qv & 0x0000f000u) << 4);
    const u32 u2 = 0x64006400u | ((qv >> 16) & 0x0000000fu) | ((qv & 0x00f00000u) >> 4);
    const u32 u3 = 0x64006400u | ((qv >> 24) & 0x0000000fu) | ((qv & 0xf0000000u) >> 12);
    uint4 out;
    __half2* oh = reinterpret_cast<__half2*>(&out);
    oh[0] = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u0), c1032), sc2);
    oh[1] = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u1), c1032), sc2);
    oh[2] = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u2), c1032), sc2);
    oh[3] = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u3), c1032), sc2);
    return out;
}

__device__ __forceinline__ uint4 unpack_q8_8_h(uint2 qv, float sc) {
    const i8* qb = reinterpret_cast<const i8*>(&qv);
    uint4 out;
    __half2* oh = reinterpret_cast<__half2*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        oh[j] = __floats2half2_rn((float)qb[2 * j] * sc, (float)qb[2 * j + 1] * sc);
    }
    return out;
}

template <int KV8> struct KvPrefetch;

template <> struct KvPrefetch<2> {
    uint4 q4;
    __half sc;
    __device__ __forceinline__ void load(
        const __half*, const i8* q_p, const __half* sc_p,
        int slot0, int pn, int kvd, int kh, int kv_ring, int tr, int tc0) {
        if (tr < pn) {
            int slot = slot0 + tr;
            if (kv_ring > 0 && slot >= kv_ring) slot -= kv_ring;
            const i64 o = (i64)slot * kvd + kh * 128 + tc0;
            q4 = *reinterpret_cast<const uint4*>(reinterpret_cast<const u8*>(q_p) + (o >> 1));
            sc = sc_p[o >> 5];
        }
    }
    __device__ __forceinline__ void unpack_to(__half* __restrict__ s, int pn, int tr, int tc0) const {
        constexpr int LD = 136;
        uint4* dst = reinterpret_cast<uint4*>(&s[tr * LD + tc0]);
        if (tr < pn) {
            const __half2 sc2 = __half2half2(sc);
            dst[0] = unpack_q4_8_h(q4.x, sc2);
            dst[1] = unpack_q4_8_h(q4.y, sc2);
            dst[2] = unpack_q4_8_h(q4.z, sc2);
            dst[3] = unpack_q4_8_h(q4.w, sc2);
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
        }
    }
};

template <> struct KvPrefetch<1> {
    uint4 q0, q1;
    __half sc;
    __device__ __forceinline__ void load(
        const __half*, const i8* q_p, const __half* sc_p,
        int slot0, int pn, int kvd, int kh, int kv_ring, int tr, int tc0) {
        if (tr < pn) {
            int slot = slot0 + tr;
            if (kv_ring > 0 && slot >= kv_ring) slot -= kv_ring;
            const i64 o = (i64)slot * kvd + kh * 128 + tc0;
            q0 = *reinterpret_cast<const uint4*>(q_p + o);
            q1 = *reinterpret_cast<const uint4*>(q_p + o + 16);
            sc = sc_p[o >> 5];
        }
    }
    __device__ __forceinline__ void unpack_to(__half* __restrict__ s, int pn, int tr, int tc0) const {
        constexpr int LD = 136;
        uint4* dst = reinterpret_cast<uint4*>(&s[tr * LD + tc0]);
        if (tr < pn) {
            const float fsc = __half2float(sc);
            dst[0] = unpack_q8_8_h(make_uint2(q0.x, q0.y), fsc);
            dst[1] = unpack_q8_8_h(make_uint2(q0.z, q0.w), fsc);
            dst[2] = unpack_q8_8_h(make_uint2(q1.x, q1.y), fsc);
            dst[3] = unpack_q8_8_h(make_uint2(q1.z, q1.w), fsc);
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
        }
    }
};

template <> struct KvPrefetch<0> {
    uint4 v0, v1, v2, v3;
    __device__ __forceinline__ void load(
        const __half* f16_p, const i8*, const __half*,
        int slot0, int pn, int kvd, int kh, int kv_ring, int tr, int tc0) {
        if (tr < pn) {
            int slot = slot0 + tr;
            if (kv_ring > 0 && slot >= kv_ring) slot -= kv_ring;
            const i64 o = (i64)slot * kvd + kh * 128 + tc0;
            const uint4* src = reinterpret_cast<const uint4*>(f16_p + o);
            v0 = src[0]; v1 = src[1]; v2 = src[2]; v3 = src[3];
        }
    }
    __device__ __forceinline__ void unpack_to(__half* __restrict__ s, int pn, int tr, int tc0) const {
        constexpr int LD = 136;
        uint4* dst = reinterpret_cast<uint4*>(&s[tr * LD + tc0]);
        if (tr < pn) {
            dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
        }
    }
};

template <int KV8>
__device__ __forceinline__ void attn_dec_gqa_tc_impl(
    const float* __restrict__ q,
    const __half* __restrict__ kc, const __half* __restrict__ vc,
    const i8* __restrict__ kq, const __half* __restrict__ ks,
    const i8* __restrict__ vq, const __half* __restrict__ vs,
    int H, int Hk, const int* __restrict__ dpos, int M,
    float scale_log2, int sw, int kv_ring, float* __restrict__ part) {
    constexpr int D = 128, BN = 64, LD = D + 8, KT = D / 16;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* sK = reinterpret_cast<__half*>(smem_raw);
    __half* sV = sK + BN * LD;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qt = blockIdx.x, sp = blockIdx.y, kh = blockIdx.z;
    const int nsp = gridDim.y;
    const int G = H / Hk;
    const int nq = G * M;
    const int q0 = qt * 128;

    const int pos0 = *dpos;
    const int L_max = pos0 + M;
    const int min_k = (sw > 0 && pos0 + 1 > sw) ? (pos0 + 1 - sw) : 0;
    const int n_valid = L_max - min_k;
    const int active_nsp = attn_active_nsp(pos0, M, sw, nsp);
    if (sp >= active_nsp) return;

    const int start = min_k + (int)(((i64)n_valid * sp) / active_nsp);
    const int end = min_k + (int)(((i64)n_valid * (sp + 1)) / active_nsp);
    if (start >= end) {
        const int r0 = q0 + warp * 16 + (lane >> 2);
        const int r1 = r0 + 8;
        if (r0 < nq) {
            const int m = r0 / G, h = kh * G + (r0 - m * G);
            float* pp = part + (((i64)m * H + h) * nsp + sp) * (D + 2);
            if ((lane & 3) == 0) { pp[0] = NEG_INF; pp[1] = 0.f; }
            for (int dt = 0; dt < D / 8; ++dt) {
                int col = dt * 8 + 2 * (lane & 3);
                pp[2 + col] = 0.f; pp[2 + col + 1] = 0.f;
            }
        }
        if (r1 < nq) {
            const int m = r1 / G, h = kh * G + (r1 - m * G);
            float* pp = part + (((i64)m * H + h) * nsp + sp) * (D + 2);
            if ((lane & 3) == 0) { pp[0] = NEG_INF; pp[1] = 0.f; }
            for (int dt = 0; dt < D / 8; ++dt) {
                int col = dt * 8 + 2 * (lane & 3);
                pp[2 + col] = 0.f; pp[2 + col + 1] = 0.f;
            }
        }
        return;
    }

    // Load 128 query rows into sK+sV (128 * LD halfs contiguous) -> FP16 register fragments qf
#pragma unroll
    for (int i = tid; i < 128 * 16; i += 256) {
        const int r = i >> 4;
        const int c = (i & 15) << 3;
        const int q_idx = q0 + r;
        uint4 out_v;
        if (q_idx < nq) {
            const int m = q_idx / G;
            const int h = kh * G + (q_idx - m * G);
            const float* qp = q + ((i64)m * H + h) * D + c;
            const float4 q0v = *reinterpret_cast<const float4*>(qp);
            const float4 q1v = *reinterpret_cast<const float4*>(qp + 4);
            __half2* oh = reinterpret_cast<__half2*>(&out_v);
            oh[0] = __floats2half2_rn(q0v.x, q0v.y);
            oh[1] = __floats2half2_rn(q0v.z, q0v.w);
            oh[2] = __floats2half2_rn(q1v.x, q1v.y);
            oh[3] = __floats2half2_rn(q1v.z, q1v.w);
        } else {
            out_v = make_uint4(0u, 0u, 0u, 0u);
        }
        *reinterpret_cast<uint4*>(&sK[r * LD + c]) = out_v;
    }
    __syncthreads();

    u32 qf[KT][4];
#pragma unroll
    for (int kk = 0; kk < KT; ++kk) {
        ldsm_x4(qf[kk], &sK[(warp * 16 + (lane & 15)) * LD + kk * 16 + (lane >> 4) * 8]);
    }
    __syncthreads();

    float o[D / 8][4];
#pragma unroll
    for (int i = 0; i < D / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;

    const int q_idx0 = q0 + warp * 16 + (lane >> 2);
    const int q_idx1 = q_idx0 + 8;
    const int m_tok0 = (q_idx0 < nq) ? (q_idx0 / G) : -1;
    const int m_tok1 = (q_idx1 < nq) ? (q_idx1 / G) : -1;
    const int ap0 = (m_tok0 >= 0) ? (pos0 + m_tok0) : -1;
    const int ap1 = (m_tok1 >= 0) ? (pos0 + m_tok1) : -1;
    const int kvd = Hk * D;
    const int tr = tid >> 2;
    const int tc0 = (tid & 3) << 5;

    int slot_k = (kv_ring > 0) ? (start % kv_ring) : start;
    int pn = min(BN, end - start);
    KvPrefetch<KV8> pf;
    pf.load(kc, kq, ks, slot_k, pn, kvd, kh, kv_ring, tr, tc0);
    pf.unpack_to(sK, pn, tr, tc0);
    pf.load(vc, vq, vs, slot_k, pn, kvd, kh, kv_ring, tr, tc0);
    __syncthreads();

    for (int kbase = start; kbase < end; kbase += BN) {
        float s[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < KT; ++kk) {
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                u32 kb[4];
                ldsm_x4(kb, &sK[(np * 16 + (lane & 7) + (lane >> 4) * 8) * LD + kk * 16 + ((lane >> 3) & 1) * 8]);
                mma_h(s[2 * np], qf[kk], kb[0], kb[1]);
                mma_h(s[2 * np + 1], qf[kk], kb[2], kb[3]);
            }
        }

        const bool need_mask = (pn < BN) || (kbase + BN - 1 > pos0) || (sw > 0 && kbase < pos0 + M - sw);
        if (need_mask) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int key = kbase + nt * 8 + 2 * (lane & 3) + (e & 1);
                    const int ap = (e < 2) ? ap0 : ap1;
                    if (key >= end || ap < 0 || key > ap || (sw > 0 && ap - key >= sw)) s[nt][e] = NEG_INF;
                }
            }
        }

        float mx0 = m0, mx1 = m1;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] *= scale_log2; s[nt][1] *= scale_log2; s[nt][2] *= scale_log2; s[nt][3] *= scale_log2;
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        const float r0 = (mx0 == NEG_INF) ? 0.f : mx0, r1 = (mx1 == NEG_INF) ? 0.f : mx1;
        const float a0 = (m0 == NEG_INF) ? 0.f : exp2f(m0 - r0);
        const float a1 = (m1 == NEG_INF) ? 0.f : exp2f(m1 - r1);
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - r0);
            s[nt][1] = exp2f(s[nt][1] - r0);
            s[nt][2] = exp2f(s[nt][2] - r1);
            s[nt][3] = exp2f(s[nt][3] - r1);
            ps0 += s[nt][0] + s[nt][1];
            ps1 += s[nt][2] + s[nt][3];
        }
        l0 = l0 * a0 + ps0;
        l1 = l1 * a1 + ps1;
        m0 = mx0; m1 = mx1;
#pragma unroll
        for (int i = 0; i < D / 8; ++i) { o[i][0] *= a0; o[i][1] *= a0; o[i][2] *= a1; o[i][3] *= a1; }

        // Unpack prefetched V(kbase) -> sV and issue prefetch for K(kbase + BN) before P@V MMA
        pf.unpack_to(sV, pn, tr, tc0);
        const int knext = kbase + BN;
        int slot_next = slot_k + pn;
        if (kv_ring > 0 && slot_next >= kv_ring) slot_next -= kv_ring;
        const int pn_next = (knext < end) ? min(BN, end - knext) : 0;
        if (knext < end) {
            pf.load(kc, kq, ks, slot_next, pn_next, kvd, kh, kv_ring, tr, tc0);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            u32 pa[4];
            pa[0] = pack_h(s[2 * kk][0], s[2 * kk][1]);
            pa[1] = pack_h(s[2 * kk][2], s[2 * kk][3]);
            pa[2] = pack_h(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            pa[3] = pack_h(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
            for (int dp = 0; dp < D / 16; ++dp) {
                u32 vb[4];
                ldsm_x4_t(vb, &sV[(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LD + dp * 16 + (lane >> 4) * 8]);
                mma_h(o[2 * dp], pa, vb[0], vb[1]);
                mma_h(o[2 * dp + 1], pa, vb[2], vb[3]);
            }
        }

        if (knext < end) {
            pf.unpack_to(sK, pn_next, tr, tc0);
            pf.load(vc, vq, vs, slot_next, pn_next, kvd, kh, kv_ring, tr, tc0);
            slot_k = slot_next;
            pn = pn_next;
            __syncthreads();
        }
    }

    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);

    constexpr float LN2 = 0.69314718056f;
    if (q_idx0 < nq) {
        const int m = q_idx0 / G, h = kh * G + (q_idx0 - m * G);
        float* pp = part + (((i64)m * H + h) * nsp + sp) * (D + 2);
        if ((lane & 3) == 0) {
            pp[0] = (m0 == NEG_INF) ? NEG_INF : (m0 * LN2);
            pp[1] = l0;
        }
#pragma unroll
        for (int dt = 0; dt < D / 8; ++dt) {
            const int col = dt * 8 + 2 * (lane & 3);
            pp[2 + col] = o[dt][0];
            pp[2 + col + 1] = o[dt][1];
        }
    }
    if (q_idx1 < nq) {
        const int m = q_idx1 / G, h = kh * G + (q_idx1 - m * G);
        float* pp = part + (((i64)m * H + h) * nsp + sp) * (D + 2);
        if ((lane & 3) == 0) {
            pp[0] = (m1 == NEG_INF) ? NEG_INF : (m1 * LN2);
            pp[1] = l1;
        }
#pragma unroll
        for (int dt = 0; dt < D / 8; ++dt) {
            const int col = dt * 8 + 2 * (lane & 3);
            pp[2 + col] = o[dt][2];
            pp[2 + col + 1] = o[dt][3];
        }
    }
}

// GQA-grouped Tensor Core split-K verify/decode attention (D = 128, M <= 16).
// 256 threads/CTA (8 warps = 128 queries/CTA), FP16-native Q4 dequant, register-pipelined K/V loads.
// grid (ceil(G*M/128), nsplit, Hk), block 256, smem 2 * 64 * 136 * 2 = 34,816 bytes.
KERNEL llm_attn_dec_gqa_tc(
    const float* __restrict__ q,
    const __half* __restrict__ kc, const __half* __restrict__ vc,
    const i8* __restrict__ kq, const __half* __restrict__ ks,
    const i8* __restrict__ vq, const __half* __restrict__ vs,
    int kv8, int H, int Hk, const int* __restrict__ dpos, int M,
    float scale_log2, int sw, int kv_ring, float* __restrict__ part) {
    if (kv8 == 2) {
        attn_dec_gqa_tc_impl<2>(q, kc, vc, kq, ks, vq, vs, H, Hk, dpos, M, scale_log2, sw, kv_ring, part);
    } else if (kv8 == 1) {
        attn_dec_gqa_tc_impl<1>(q, kc, vc, kq, ks, vq, vs, H, Hk, dpos, M, scale_log2, sw, kv_ring, part);
    } else {
        attn_dec_gqa_tc_impl<0>(q, kc, vc, kq, ks, vq, vs, H, Hk, dpos, M, scale_log2, sw, kv_ring, part);
    }
}

// fp32 -> fp16 rows
KERNEL llm_f2h(const float* x, __half* y, i64 n) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

// read-bandwidth probe (kbench): sums n uint4 words, grid-stride
KERNEL llm_readbw(const uint4* p, i64 n, u32* out) {
    u32 acc = 0;
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) {
        uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) out[0] = acc;
}

// y[m, c] += b[c] for M rows of S columns, fp32 (yf) or fp16 (yh): the q|k|v biases.
KERNEL llm_add_bias(float* yf, __half* yh, const float* b, int M, int S) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (i64)M * S) return;
    const float v = b[i % S];
    if (yf) yf[i] += v;
    else yh[i] = __float2half(__half2float(yh[i]) + v);
}

// qwen4 (qwen4exp), src/llm/qwen4.rs
// Activations fp32; a vector that feeds a GEMV is also quantized to q8 (xq, xd per 32).

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return x > 20.f ? x : log1pf(__expf(x)); }

// one warp's 32 consecutive values (index i, i % 32 == lane) -> one int8 block
__device__ __forceinline__ void q8_put(float v, bool ok, i64 i, i8* xq, float* xd) {
    const float a = warp_max(fabsf(ok ? v : 0.f));
    const float d = a / 127.f;
    const float id = d > 0.f ? 1.f / d : 0.f;
    if (ok) xq[i] = (i8)__float2int_rn(v * id);
    if (ok && (threadIdx.x & 31) == 0) xd[i / 32] = d;
}

// Hyper-connection mixer, step 1: RMSNorm of each stream s of x [hc, D] times w [hc, D] -> xn
// (fp32) and its q8. grid hc, blockDim 256.
KERNEL q4_hc_norm(const float* x, const float* w, int D, float eps, float* xn, i8* xq, float* xd) {
    const i64 base = (i64)blockIdx.x * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += x[base + i] * x[base + i];
    const float r = rsqrtf(block_sum(ss) / D + eps);
    for (int i0 = 0; i0 < D; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const bool ok = i < D;
        const float v = ok ? x[base + i] * r * w[base + i] : 0.f;
        if (ok) xn[base + i] = v;
        q8_put(v, ok, base + i, xq, xd);
    }
}

// step 2: li = W_down|inject . xn: lo = silu(li[:nlo] / hc) as q8, inject[s] = li[nlo + s] / hc.
// one block of 256.
KERNEL q4_hc_lo(const float* li, int nlo, int hc, float scale, i8* xq, float* xd, float* inject) {
    for (int i0 = 0; i0 < nlo; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const bool ok = i < nlo;
        q8_put(ok ? silu(li[i] * scale) : 0.f, ok, i, xq, xd);
    }
    if (inject && threadIdx.x < hc) inject[threadIdx.x] = li[nlo + threadIdx.x] * scale;
}

// step 3: mixed[i] = mean_s xn[s, i] * sigmoid(gate[s, i]) (fp32 and q8). grid D/256.
KERNEL q4_hc_mix(const float* xn, const float* gate, int D, int hc, float* mixed, i8* xq, float* xd) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool ok = i < D;
    float v = 0.f;
    if (ok) {
        for (int s = 0; s < hc; ++s) v += xn[(i64)s * D + i] * sigm(gate[(i64)s * D + i]);
        v /= hc;
        mixed[i] = v;
    }
    q8_put(v, ok, i, xq, xd);
}

// res[s, i] += out[i] * 2 sigmoid(inject[s]). grid (D/256, hc).
KERNEL q4_hc_combine(float* res, const float* out, const float* inject, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    res[(i64)blockIdx.y * D + i] += out[i] * 2.f * sigm(inject[blockIdx.y]);
}

// Gated DeltaNet causal conv (kernel 4) of the q|k|v projection x [C]: state [3, C] holds the
// last three inputs (oldest first), w [C, 4]; out = silu(conv). One thread per channel.
KERNEL q4_gdn_conv(const float* x, float* state, const float* w, int C, float* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float s0 = state[c], s1 = state[C + c], s2 = state[2 * C + c], xc = x[c];
    const float* wc = w + (i64)c * 4;
    out[c] = silu(wc[0] * s0 + wc[1] * s1 + wc[2] * s2 + wc[3] * xc);
    state[c] = s1;
    state[C + c] = s2;
    state[2 * C + c] = xc;
}

// One Gated DeltaNet step for value head h (grid nv, blockDim S = 128). qkv = the conv output
// [q (nk*S) | k (nk*S) | v (nv*S)]; q, k get the L2 norm here; value head h reads key head
// h % nk. ba = [beta (nv) | alpha (nv)]. state[h] is S^T (row j = column j of S).
//   S *= exp(softplus(alpha + dt) * a); d = (v - S^T k) beta; S += k d^T; o = S^T q / sqrt(S)
KERNEL q4_gdn_step(const float* qkv, const float* ba, const float* dt_bias, const float* ssm_a, float* state, float* out,
                   int nk, int nv, int S, float eps) {
    const int h = blockIdx.x, kh = h % nk, t = threadIdx.x;
    __shared__ float q[128], k[128], v[128];
    const float qv = qkv[kh * S + t], kv = qkv[nk * S + kh * S + t];
    const float qs = block_sum(qv * qv);
    const float ks = block_sum(kv * kv);
    q[t] = qv * rsqrtf(qs + eps);
    k[t] = kv * rsqrtf(ks + eps);
    v[t] = qkv[2 * nk * S + h * S + t];
    __syncthreads();
    const float decay = __expf(softplus(ba[nv + h] + dt_bias[h]) * ssm_a[h]);
    const float beta = sigm(ba[h]);
    const float scale = rsqrtf((float)S);
    const int warp = t >> 5, lane = t & 31, nw = blockDim.x >> 5;
    float* st = state + (i64)h * S * S;
    for (int j = warp; j < S; j += nw) {
        float* row = st + (i64)j * S;
        float sv[4];
        float dk = 0.f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = lane + 32 * u;
            sv[u] = row[i] * decay;
            dk += sv[u] * k[i];
        }
        dk = warp_sum(dk);
        const float delta = (v[j] - dk) * beta;
        float o = 0.f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = lane + 32 * u;
            sv[u] += k[i] * delta;
            row[i] = sv[u];
            o += sv[u] * q[i];
        }
        o = warp_sum(o);
        if (lane == 0) out[h * S + j] = o * scale;
    }
}

// The DeltaNet output norm: per value head RMSNorm(o) * w * sigmoid(z) -> q8. grid nv, block S.
KERNEL q4_gated_norm(const float* o, const float* z, const float* w, int S, float eps, i8* xq, float* xd) {
    const i64 i = (i64)blockIdx.x * S + threadIdx.x;
    const float x = o[i];
    const float r = rsqrtf(block_sum(x * x) / S + eps);
    q8_put(x * r * w[threadIdx.x] * sigm(z[i]), true, i, xq, xd);
}

// Qwen3.5 / Qwen3.8 DeltaNet output norm: per value head RMSNorm(o) * w * silu(z) -> q8. grid nv, block S.
KERNEL q35_gated_norm(const float* o, const float* z, const float* w, int S, float eps, i8* xq, float* xd) {
    const i64 i = (i64)blockIdx.x * S + threadIdx.x;
    const float x = o[i];
    const float r = rsqrtf(block_sum(x * x) / S + eps);
    q8_put(x * r * w[threadIdx.x] * silu(z[i]), true, i, xq, xd);
}

// Full attention q / k: per head RMSNorm * w, then NEOX rope on the first n_rot dims at pos.
// Blocks 0..nh-1: q heads of qf (each head 2*hd wide: q | gate) -> q (fp32 [nh, hd]);
// blocks nh..nh+nkv-1: k heads of k [nkv, hd] -> kc, and v -> vc, at cache row pos. block hd.
KERNEL q4_qk_rope(const float* qf, const float* k, const float* v, const float* qw, const float* kw, int nh, int nkv, int hd,
                  int n_rot, float base, float eps, int pos, float* q, __half* kc, __half* vc) {
    const int b = blockIdx.x, t = threadIdx.x;
    const bool isq = b < nh;
    const float x = isq ? qf[(i64)b * 2 * hd + t] : k[(i64)(b - nh) * hd + t];
    const float r = rsqrtf(block_sum(x * x) / hd + eps);
    __shared__ float sh[512];
    const float y = x * r * (isq ? qw[t] : kw[t]);
    sh[t] = y;
    __syncthreads();
    float o = y;
    const int half = n_rot / 2;
    if (t < n_rot) {
        const int i = t < half ? t : t - half;
        const float th = (float)pos * powf(base, -2.f * i / n_rot);
        float sn, cs;
        __sincosf(th, &sn, &cs);
        o = t < half ? sh[t] * cs - sh[t + half] * sn : sh[t - half] * sn + sh[t] * cs;
    }
    if (isq) {
        q[(i64)b * hd + t] = o;
    } else {
        const i64 c = ((i64)pos * nkv + (b - nh)) * hd + t;
        kc[c] = __float2half(o);
        vc[c] = __float2half(v[(i64)(b - nh) * hd + t]);
    }
}

// Decode attention of one token over cache rows 0..n-1 (dense, causal), head h (grid nh,
// blockDim hd = 256): GQA head h reads kv head h / group. sc: scratch [nh, n] fp32. The output
// is gated by sigmoid(gate) (qf's second half per head) and quantized to q8.
KERNEL q4_attn_dec(const float* q, const __half* kc, const __half* vc, int n, int nkv, int hd, int group, float scale,
                   float* sc, const float* qf, i8* xq, float* xd) {
    const int h = blockIdx.x, kh = h / group, t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31, nw = blockDim.x >> 5;
    __shared__ float qs[256];
    qs[t] = q[(i64)h * hd + t] * scale;
    __syncthreads();
    float* s = sc + (i64)h * n;
    for (int p = warp; p < n; p += nw) {
        const __half* kr = kc + ((i64)p * nkv + kh) * hd;
        float d = 0.f;
        for (int i = lane; i < hd; i += 32) d += __half2float(kr[i]) * qs[i];
        d = warp_sum(d);
        if (lane == 0) s[p] = d;
    }
    __syncthreads();
    float m = NEG_INF;
    for (int p = t; p < n; p += blockDim.x) m = fmaxf(m, s[p]);
    m = block_max(m);
    float sum = 0.f;
    for (int p = t; p < n; p += blockDim.x) {
        const float e = __expf(s[p] - m);
        s[p] = e;
        sum += e;
    }
    sum = block_sum(sum);
    float acc = 0.f;
    for (int p = 0; p < n; ++p) acc += s[p] * __half2float(vc[((i64)p * nkv + kh) * hd + t]);
    const float o = acc / sum * sigm(qf[(i64)h * 2 * hd + hd + t]);
    q8_put(o, true, (i64)h * hd + t, xq, xd);
}

// llmrquant and qwen35 graph / q8-kv kernels

// qwen35 full-attention q/k norm, partial neox rope, and f16/q8 kv write using device dpos.
KERNEL q35_qk_rope_d(const float* qf, const float* k, const float* v, const float* qw, const float* kw,
                     int nh, int nkv, int hd, int n_rot, float base, float eps, const int* dpos,
                     float* q, int kv_q8, __half* kc, __half* vc, i8* kq, __half* ks, i8* vq, __half* vs) {
    const int pos = *dpos;
    const int b = blockIdx.x, t = threadIdx.x;
    const bool isq = b < nh;
    const float x = isq ? qf[(i64)b * 2 * hd + t] : k[(i64)(b - nh) * hd + t];
    const float r = rsqrtf(block_sum(x * x) / hd + eps);
    __shared__ float sh[512];
    const float y = x * r * (isq ? qw[t] : kw[t]);
    sh[t] = y;
    __syncthreads();
    float o = y;
    const int half = n_rot / 2;
    if (t < n_rot) {
        const int i = t < half ? t : t - half;
        const float th = (float)pos * powf(base, -2.f * i / n_rot);
        float sn, cs;
        __sincosf(th, &sn, &cs);
        o = t < half ? sh[t] * cs - sh[t + half] * sn : sh[t - half] * sn + sh[t] * cs;
    }
    if (isq) {
        q[(i64)b * hd + t] = o;
    } else {
        const i64 c = ((i64)pos * nkv + (b - nh)) * hd + t;
        const float vv = v[(i64)(b - nh) * hd + t];
        if (kv_q8 == 1) {
            const float ak = warp_max(fabsf(o));
            const float dk = ak / 127.f;
            const float idk = dk > 0.f ? 1.f / dk : 0.f;
            kq[c] = (i8)__float2int_rn(o * idk);
            if ((t & 31) == 0) ks[c >> 5] = __float2half(dk);
            const float av = warp_max(fabsf(vv));
            const float dv = av / 127.f;
            const float idv = dv > 0.f ? 1.f / dv : 0.f;
            vq[c] = (i8)__float2int_rn(vv * idv);
            if ((t & 31) == 0) vs[c >> 5] = __float2half(dv);
        } else if (kv_q8 == 2) {
            const float ak = warp_max(fabsf(o));
            const float dk = ak / 7.f;
            const float idk = dk > 0.f ? 1.f / dk : 0.f;
            const int qk = max(-8, min(7, __float2int_rn(o * idk))) + 8;
            const int qk_hi = __shfl_xor_sync(0xffffffff, qk, 1);
            if ((t & 1) == 0) reinterpret_cast<u8*>(kq)[c >> 1] = (u8)((qk & 15) | ((qk_hi & 15) << 4));
            if ((t & 31) == 0) ks[c >> 5] = __float2half(dk);
            const float av = warp_max(fabsf(vv));
            const float dv = av / 7.f;
            const float idv = dv > 0.f ? 1.f / dv : 0.f;
            const int qv = max(-8, min(7, __float2int_rn(vv * idv))) + 8;
            const int qv_hi = __shfl_xor_sync(0xffffffff, qv, 1);
            if ((t & 1) == 0) reinterpret_cast<u8*>(vq)[c >> 1] = (u8)((qv & 15) | ((qv_hi & 15) << 4));
            if ((t & 31) == 0) vs[c >> 5] = __float2half(dv);
        } else {
            kc[c] = __float2half(o);
            vc[c] = __float2half(vv);
        }
    }
}

// qwen35 decode attention over 0..*dpos (f16 or q8 kv, fixed stride cap).
KERNEL q35_attn_dec_d(const float* q, int kv_q8, const __half* kc, const __half* vc,
                      const i8* kq, const __half* ks, const i8* vq, const __half* vs,
                      const int* dpos, int cap, int nkv, int hd, int group, float scale,
                      float* sc, const float* qf, i8* xq, float* xd) {
    const int n = *dpos + 1;
    const int h = blockIdx.x, kh = h / group, t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31, nw = blockDim.x >> 5;
    __shared__ float qs[256];
    qs[t] = q[(i64)h * hd + t] * scale;
    __syncthreads();
    float* s = sc + (i64)h * cap;
    for (int p = warp; p < n; p += nw) {
        const i64 base = ((i64)p * nkv + kh) * hd;
        float d = 0.f;
        if (kv_q8) {
            for (int g32 = 0; g32 < hd / 32; ++g32) {
                const float sck = __half2float(ks[(base >> 5) + g32]);
                d += sck * (float)kq[base + g32 * 32 + lane] * qs[g32 * 32 + lane];
            }
        } else {
            const __half* kr = kc + base;
            for (int i = lane; i < hd; i += 32) d += __half2float(kr[i]) * qs[i];
        }
        d = warp_sum(d);
        if (lane == 0) s[p] = d;
    }
    __syncthreads();
    float m = NEG_INF;
    for (int p = t; p < n; p += blockDim.x) m = fmaxf(m, s[p]);
    m = block_max(m);
    float sum = 0.f;
    for (int p = t; p < n; p += blockDim.x) {
        const float e = __expf(s[p] - m);
        s[p] = e;
        sum += e;
    }
    sum = block_sum(sum);
    float acc = 0.f;
    if (kv_q8) {
        const int g32 = t >> 5;
        for (int p = 0; p < n; ++p) {
            const i64 base = ((i64)p * nkv + kh) * hd;
            acc += s[p] * (__half2float(vs[(base >> 5) + g32]) * (float)vq[base + t]);
        }
    } else {
        for (int p = 0; p < n; ++p) acc += s[p] * __half2float(vc[((i64)p * nkv + kh) * hd + t]);
    }
    const float o = acc / sum * sigm(qf[(i64)h * 2 * hd + hd + t]);
    q8_put(o, true, (i64)h * hd + t, xq, xd);
}

// swiglu activation h = silu(gate) * up, rms, and active counter reset. grid (1,1,1), block 1024.
KERNEL llmrq_silu_rms(const float* gu, int F, float* h_buf, float* d_rms, int* d_cnt) {
    float ss = 0.f;
    for (int i = threadIdx.x; i < F; i += blockDim.x) {
        const float v = silu(gu[i]) * gu[F + i];
        h_buf[i] = v;
        ss += v * v;
    }
    const float rms = sqrtf(block_sum(ss) / (float)F);
    if (threadIdx.x == 0) {
        *d_rms = rms;
        *d_cnt = 0;
    }
}

// warp-ballot compaction of active neurons (|h[i]| >= rms * thresh_mul). grid ceil(F/256), block 256.
KERNEL llmrq_compact(const float* h_buf, int F, const float* d_rms, float thresh_mul,
                     int* act_idx, float* act_val, int* d_cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const float thr = (*d_rms) * thresh_mul;
    const bool ok = i < F;
    const float v = ok ? h_buf[i] : 0.f;
    const bool keep = ok && (thresh_mul <= 0.f ? (v != 0.f) : (fabsf(v) >= thr));
    const u32 mask = __ballot_sync(0xffffffff, keep);
    const int pop = __popc(mask);
    int base = 0;
    if (lane == 0 && pop > 0) base = atomicAdd(d_cnt, pop);
    base = __shfl_sync(0xffffffff, base, 0);
    if (keep) {
        const int off = __popc(mask & ((1u << lane) - 1u));
        act_idx[base + off] = i;
        act_val[base + off] = v;
    }
}

// warp-ballot compaction using accumulated sum-of-squares (*d_ss) from fused gate+up+silu.
KERNEL llmrq_compact_ss(const float* h_buf, int F, const float* d_ss, float thresh_mul,
                        int* act_idx, float* act_val, int* d_cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const float thr = sqrtf((*d_ss) / (float)F) * thresh_mul;
    const bool ok = i < F;
    const float v = ok ? h_buf[i] : 0.f;
    const bool keep = ok && (thresh_mul <= 0.f ? (v != 0.f) : (fabsf(v) >= thr));
    const u32 mask = __ballot_sync(0xffffffff, keep);
    const int pop = __popc(mask);
    int base = 0;
    if (lane == 0 && pop > 0) base = atomicAdd(d_cnt, pop);
    base = __shfl_sync(0xffffffff, base, 0);
    if (keep) {
        const int off = __popc(mask & ((1u << lane) - 1u));
        act_idx[base + off] = i;
        act_val[base + off] = v;
    }
}

// zero-smem, high-occupancy lq4_64 decode gemv using precomputed per-32 block sums xs.
// grid ceil((n0 + n1) / 4), block 128 (4 warps, 1 row/warp).
KERNEL llmrq_gemv1_lq4_64(const u8* __restrict__ w0, int n0, const u8* __restrict__ w1, int n1,
                          const i8* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xs,
                          float* __restrict__ y, int K, int accumulate) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n0 + n1) return;
    const int nblk = K >> 9;
    const i64 rb = (i64)nblk * 272;
    const u8* r = (row < n0) ? (w0 + (i64)row * rb) : (w1 + (i64)(row - n0) * rb);

    const int t16 = lane & 15, p = t16 >> 2, q16 = t16 & 3, h32 = q16 >> 1, l0 = q16 * 16;
    const bool do_min = (q16 & 1) == 0;
    float acc = 0.f;

#pragma unroll 2
    for (int blk = lane >> 4; blk < nblk; blk += 2) {
        const u8* b = r + (i64)blk * 272;
        const uint4 hdr = *reinterpret_cast<const uint4*>(b);
        const uint4 q = *reinterpret_cast<const uint4*>(b + 16 + p * 64 + l0);
        int s0, m0, s1, m1;
        scale_min_k4_u32(2 * p, hdr.y, hdr.z, hdr.w, s0, m0);
        scale_min_k4_u32(2 * p + 1, hdr.y, hdr.z, hdr.w, s1, m1);
        const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
        const float d = __low2float(dd), dmin = __high2float(dd);
        const i8* xc = xq + blk * 512 + p * 128 + l0;
        const int4 xl = *reinterpret_cast<const int4*>(xc);
        const int4 xh = *reinterpret_cast<const int4*>(xc + 64);
        int sl = 0, sh = 0;
        sl = __dp4a((int)q.x & 0x0F0F0F0F, xl.x, sl);
        sh = __dp4a(((int)q.x >> 4) & 0x0F0F0F0F, xh.x, sh);
        sl = __dp4a((int)q.y & 0x0F0F0F0F, xl.y, sl);
        sh = __dp4a(((int)q.y >> 4) & 0x0F0F0F0F, xh.y, sh);
        sl = __dp4a((int)q.z & 0x0F0F0F0F, xl.z, sl);
        sh = __dp4a(((int)q.z >> 4) & 0x0F0F0F0F, xh.z, sh);
        sl = __dp4a((int)q.w & 0x0F0F0F0F, xl.w, sl);
        sh = __dp4a(((int)q.w >> 4) & 0x0F0F0F0F, xh.w, sh);
        const int bi = blk * 16 + 4 * p + h32;
        acc += d * (xd[bi] * (float)(s0 * sl) + xd[bi + 2] * (float)(s1 * sh));
        if (do_min) {
            acc -= dmin * ((float)m0 * xs[bi] + (float)m1 * xs[bi + 2]);
        }
    }

    const float v = warp_sum(acc);
    if (lane == 0) {
        if (accumulate) y[row] += v;
        else y[row] = v;
    }
}

// 4-segment zero-spill lq4_64 decode gemv with per-segment output pointers and optional scale/softcap.
// Fuses q|k|v|attn_gate into one launch and fuses logit_scale+softcap into the output head.
// grid ceil((n0+n1+n2+n3)/4), block 128.
KERNEL llmrq_gemv1_4(const u8* __restrict__ w0, int n0, float* __restrict__ y0,
                     const u8* __restrict__ w1, int n1, float* __restrict__ y1,
                     const u8* __restrict__ w2, int n2, float* __restrict__ y2,
                     const u8* __restrict__ w3, int n3, float* __restrict__ y3,
                     const i8* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xs,
                     int K, int accumulate, float scale, float softcap) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= n0 + n1 + n2 + n3) return;
    const u8* w;
    float* out;
    if (r < n0) {
        w = w0; out = y0;
    } else if (r < n0 + n1) {
        r -= n0; w = w1; out = y1;
    } else if (r < n0 + n1 + n2) {
        r -= n0 + n1; w = w2; out = y2;
    } else {
        r -= n0 + n1 + n2; w = w3; out = y3;
    }
    const int nblk = K >> 9;
    const u8* rp = w + (i64)r * nblk * 272;
    const int t16 = lane & 15, p = t16 >> 2, q16 = t16 & 3, h32 = q16 >> 1, l0 = q16 * 16;
    const bool do_min = (q16 & 1) == 0;
    float acc = 0.f;
#pragma unroll 2
    for (int blk = lane >> 4; blk < nblk; blk += 2) {
        const u8* b = rp + (i64)blk * 272;
        const uint4 hdr = *reinterpret_cast<const uint4*>(b);
        const uint4 q = *reinterpret_cast<const uint4*>(b + 16 + p * 64 + l0);
        int s0, m0, s1, m1;
        scale_min_k4_u32(2 * p, hdr.y, hdr.z, hdr.w, s0, m0);
        scale_min_k4_u32(2 * p + 1, hdr.y, hdr.z, hdr.w, s1, m1);
        const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
        const float d = __low2float(dd), dmin = __high2float(dd);
        const i8* xc = xq + blk * 512 + p * 128 + l0;
        const int4 xl = *reinterpret_cast<const int4*>(xc);
        const int4 xh = *reinterpret_cast<const int4*>(xc + 64);
        int sl = 0, sh = 0;
        sl = __dp4a((int)q.x & 0x0F0F0F0F, xl.x, sl);
        sh = __dp4a(((int)q.x >> 4) & 0x0F0F0F0F, xh.x, sh);
        sl = __dp4a((int)q.y & 0x0F0F0F0F, xl.y, sl);
        sh = __dp4a(((int)q.y >> 4) & 0x0F0F0F0F, xh.y, sh);
        sl = __dp4a((int)q.z & 0x0F0F0F0F, xl.z, sl);
        sh = __dp4a(((int)q.z >> 4) & 0x0F0F0F0F, xh.z, sh);
        sl = __dp4a((int)q.w & 0x0F0F0F0F, xl.w, sl);
        sh = __dp4a(((int)q.w >> 4) & 0x0F0F0F0F, xh.w, sh);
        const int bi = blk * 16 + 4 * p + h32;
        acc += d * (xd[bi] * (float)(s0 * sl) + xd[bi + 2] * (float)(s1 * sh));
        if (do_min) acc -= dmin * ((float)m0 * xs[bi] + (float)m1 * xs[bi + 2]);
    }
    float v = warp_sum(acc);
    if (lane == 0) {
        if (scale != 1.f) v *= scale;
        if (softcap > 0.f) v = softcap * tanhf(v / softcap);
        if (accumulate) out[r] += v;
        else out[r] = v;
    }
}

// 4-segment zero-spill LQ3_64 decode gemv (Hadamard-32 rotated inputs already in xq/xd/xs).
// grid ceil((n0+n1+n2+n3)/4), block 128.
KERNEL llmrq_gemv1_lq3_4(const u8* __restrict__ w0, int n0, float* __restrict__ y0,
                         const u8* __restrict__ w1, int n1, float* __restrict__ y1,
                         const u8* __restrict__ w2, int n2, float* __restrict__ y2,
                         const u8* __restrict__ w3, int n3, float* __restrict__ y3,
                         const i8* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xs,
                         int K, int accumulate, float scale, float softcap) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= n0 + n1 + n2 + n3) return;
    const u8* w;
    float* out;
    if (r < n0) {
        w = w0; out = y0;
    } else if (r < n0 + n1) {
        r -= n0; w = w1; out = y1;
    } else if (r < n0 + n1 + n2) {
        r -= n0 + n1; w = w2; out = y2;
    } else {
        r -= n0 + n1 + n2; w = w3; out = y3;
    }
    const int nblk = K >> 9;
    const u8* rp = w + (i64)r * nblk * 208;
    const int t16 = lane & 15, p = t16 >> 2, q4 = t16 & 3, l0 = q4 * 8;
    float acc = 0.f;
#pragma unroll 2
    for (int blk = lane >> 4; blk < nblk; blk += 2) {
        const u8* b = rp + (i64)blk * 208;
        const uint4 hdr = *reinterpret_cast<const uint4*>(b);
        const uint2 ql = *reinterpret_cast<const uint2*>(b + 16 + p * 32 + l0);
        const uint4 qh = *reinterpret_cast<const uint4*>(b + 144 + p * 16);
        int s0, m0, s1, m1;
        scale_min_k4_u32(2 * p, hdr.y, hdr.z, hdr.w, s0, m0);
        scale_min_k4_u32(2 * p + 1, hdr.y, hdr.z, hdr.w, s1, m1);
        const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
        const float d = __low2float(dd), dmin = __high2float(dd);
        const i8* xc = xq + blk * 512 + p * 128 + l0;
        const int2 x0 = *reinterpret_cast<const int2*>(xc);
        const int2 x1 = *reinterpret_cast<const int2*>(xc + 32);
        const int2 x2 = *reinterpret_cast<const int2*>(xc + 64);
        const int2 x3 = *reinterpret_cast<const int2*>(xc + 96);
        const u32 m2 = 0x03030303u;
        const int l4 = l0 + 4;
        int d0 = __dp4a((int)((ql.x & m2) | bit4_to_b2(qh.x >> l0)), x0.x, 0);
        d0     = __dp4a((int)((ql.y & m2) | bit4_to_b2(qh.x >> l4)), x0.y, d0);
        int d1 = __dp4a((int)(((ql.x >> 2) & m2) | bit4_to_b2(qh.y >> l0)), x1.x, 0);
        d1     = __dp4a((int)(((ql.y >> 2) & m2) | bit4_to_b2(qh.y >> l4)), x1.y, d1);
        int d2 = __dp4a((int)(((ql.x >> 4) & m2) | bit4_to_b2(qh.z >> l0)), x2.x, 0);
        d2     = __dp4a((int)(((ql.y >> 4) & m2) | bit4_to_b2(qh.z >> l4)), x2.y, d2);
        int d3 = __dp4a((int)(((ql.x >> 6) & m2) | bit4_to_b2(qh.w >> l0)), x3.x, 0);
        d3     = __dp4a((int)(((ql.y >> 6) & m2) | bit4_to_b2(qh.w >> l4)), x3.y, d3);
        const int bi = blk * 16 + 4 * p;
        acc += d * ((float)s0 * (xd[bi] * (float)d0 + xd[bi + 1] * (float)d1)
                  + (float)s1 * (xd[bi + 2] * (float)d2 + xd[bi + 3] * (float)d3));
        if (q4 == 0) {
            acc -= dmin * ((float)m0 * (xs[bi] + xs[bi + 1]) + (float)m1 * (xs[bi + 2] + xs[bi + 3]));
        }
    }
    float v = warp_sum(acc);
    if (lane == 0) {
        if (scale != 1.f) v *= scale;
        if (softcap > 0.f) v = softcap * tanhf(v / softcap);
        if (accumulate) out[r] += v;
        else out[r] = v;
    }
}

// Fused gate + up + silu(gate)*up + sum-of-squares for LQ3_64 decode.
// grid ceil(F / 4), block 128.
KERNEL llmrq_gate_up_silu_lq3_64(const u8* __restrict__ wg, const u8* __restrict__ wu,
                                 const i8* __restrict__ xq, const float* __restrict__ xd,
                                 const float* __restrict__ xs, int K, int F,
                                 float* __restrict__ h_buf, float* __restrict__ d_ss) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int nblk = K >> 9;
    const i64 rb = (i64)nblk * 208;
    const int t16 = lane & 15, p = t16 >> 2, q4 = t16 & 3, l0 = q4 * 8, l4 = l0 + 4;
    const u32 m2 = 0x03030303u;

    __shared__ float ss_sm[4];
    float h_sq = 0.f;

    if (row < F) {
        const u8* pg = wg + (i64)row * rb;
        const u8* pu = wu + (i64)row * rb;
        float acc_g = 0.f, acc_u = 0.f;

#pragma unroll 2
        for (int blk = lane >> 4; blk < nblk; blk += 2) {
            const i8* xc = xq + blk * 512 + p * 128 + l0;
            const int2 x0 = *reinterpret_cast<const int2*>(xc);
            const int2 x1 = *reinterpret_cast<const int2*>(xc + 32);
            const int2 x2 = *reinterpret_cast<const int2*>(xc + 64);
            const int2 x3 = *reinterpret_cast<const int2*>(xc + 96);
            const int bi = blk * 16 + 4 * p;
            const float xd0 = xd[bi], xd1 = xd[bi + 1], xd2 = xd[bi + 2], xd3 = xd[bi + 3];
            const float xs0 = (q4 == 0) ? (xs[bi] + xs[bi + 1]) : 0.f;
            const float xs1 = (q4 == 0) ? (xs[bi + 2] + xs[bi + 3]) : 0.f;

            {
                const u8* b = pg + (i64)blk * 208;
                const uint4 hdr = *reinterpret_cast<const uint4*>(b);
                const uint2 ql = *reinterpret_cast<const uint2*>(b + 16 + p * 32 + l0);
                const uint4 qh = *reinterpret_cast<const uint4*>(b + 144 + p * 16);
                int s0, m0, s1, m1;
                scale_min_k4_u32(2 * p, hdr.y, hdr.z, hdr.w, s0, m0);
                scale_min_k4_u32(2 * p + 1, hdr.y, hdr.z, hdr.w, s1, m1);
                const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
                const float d = __low2float(dd), dmin = __high2float(dd);
                int d0 = __dp4a((int)((ql.x & m2) | bit4_to_b2(qh.x >> l0)), x0.x, 0);
                d0     = __dp4a((int)((ql.y & m2) | bit4_to_b2(qh.x >> l4)), x0.y, d0);
                int d1 = __dp4a((int)(((ql.x >> 2) & m2) | bit4_to_b2(qh.y >> l0)), x1.x, 0);
                d1     = __dp4a((int)(((ql.y >> 2) & m2) | bit4_to_b2(qh.y >> l4)), x1.y, d1);
                int d2 = __dp4a((int)(((ql.x >> 4) & m2) | bit4_to_b2(qh.z >> l0)), x2.x, 0);
                d2     = __dp4a((int)(((ql.y >> 4) & m2) | bit4_to_b2(qh.z >> l4)), x2.y, d2);
                int d3 = __dp4a((int)(((ql.x >> 6) & m2) | bit4_to_b2(qh.w >> l0)), x3.x, 0);
                d3     = __dp4a((int)(((ql.y >> 6) & m2) | bit4_to_b2(qh.w >> l4)), x3.y, d3);
                acc_g += d * ((float)s0 * (xd0 * (float)d0 + xd1 * (float)d1)
                            + (float)s1 * (xd2 * (float)d2 + xd3 * (float)d3));
                if (q4 == 0) acc_g -= dmin * ((float)m0 * xs0 + (float)m1 * xs1);
            }
            {
                const u8* b = pu + (i64)blk * 208;
                const uint4 hdr = *reinterpret_cast<const uint4*>(b);
                const uint2 ql = *reinterpret_cast<const uint2*>(b + 16 + p * 32 + l0);
                const uint4 qh = *reinterpret_cast<const uint4*>(b + 144 + p * 16);
                int s0, m0, s1, m1;
                scale_min_k4_u32(2 * p, hdr.y, hdr.z, hdr.w, s0, m0);
                scale_min_k4_u32(2 * p + 1, hdr.y, hdr.z, hdr.w, s1, m1);
                const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
                const float d = __low2float(dd), dmin = __high2float(dd);
                int d0 = __dp4a((int)((ql.x & m2) | bit4_to_b2(qh.x >> l0)), x0.x, 0);
                d0     = __dp4a((int)((ql.y & m2) | bit4_to_b2(qh.x >> l4)), x0.y, d0);
                int d1 = __dp4a((int)(((ql.x >> 2) & m2) | bit4_to_b2(qh.y >> l0)), x1.x, 0);
                d1     = __dp4a((int)(((ql.y >> 2) & m2) | bit4_to_b2(qh.y >> l4)), x1.y, d1);
                int d2 = __dp4a((int)(((ql.x >> 4) & m2) | bit4_to_b2(qh.z >> l0)), x2.x, 0);
                d2     = __dp4a((int)(((ql.y >> 4) & m2) | bit4_to_b2(qh.z >> l4)), x2.y, d2);
                int d3 = __dp4a((int)(((ql.x >> 6) & m2) | bit4_to_b2(qh.w >> l0)), x3.x, 0);
                d3     = __dp4a((int)(((ql.y >> 6) & m2) | bit4_to_b2(qh.w >> l4)), x3.y, d3);
                acc_u += d * ((float)s0 * (xd0 * (float)d0 + xd1 * (float)d1)
                            + (float)s1 * (xd2 * (float)d2 + xd3 * (float)d3));
                if (q4 == 0) acc_u -= dmin * ((float)m0 * xs0 + (float)m1 * xs1);
            }
        }

        const float g = warp_sum(acc_g);
        const float u = warp_sum(acc_u);
        if (lane == 0) {
            const float h = silu(g) * u;
            h_buf[row] = h;
            h_sq = h * h;
        }
    }

    if (lane == 0) ss_sm[warp] = h_sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(d_ss, ss_sm[0] + ss_sm[1] + ss_sm[2] + ss_sm[3]);
    }
}

// 2-way pipelined sparse LQ3_64T down-projection with inline compaction and inverse Hadamard-32.
// grid (D/512, splits), block 128, where ceil(F / splits) <= 512.
KERNEL llmrq_down_sparse_pipe_lq3(const u8* __restrict__ wT, const float* __restrict__ h_buf, int F,
                                  const float* __restrict__ d_ss, float thresh_mul, int D, float* __restrict__ x_out) {
    const int split = blockIdx.y, nsp = gridDim.y, cb = blockIdx.x;
    const int n0 = (int)((i64)F * split / nsp), n1 = (int)((i64)F * (split + 1) / nsp);
    const float thr = sqrtf(*d_ss / (float)F) * thresh_mul;
    __shared__ int li[512];
    __shared__ float lv[512];
    __shared__ int na;
    __shared__ float sm[8][512];
    const int tid = threadIdx.x, lane = tid & 31;
    if (tid == 0) na = 0;
    __syncthreads();
    for (int i0 = n0; i0 < n1; i0 += 128) {
        const int i = i0 + tid;
        const float v = i < n1 ? h_buf[i] : 0.f;
        const bool keep = i < n1 && (thresh_mul <= 0.f ? v != 0.f : fabsf(v) >= thr);
        const u32 m = __ballot_sync(0xffffffff, keep);
        int base = 0;
        if (lane == 0 && m) base = atomicAdd(&na, __popc(m));
        base = __shfl_sync(0xffffffff, base, 0);
        if (keep) {
            const int off = base + __popc(m & ((1u << lane) - 1u));
            li[off] = i;
            lv[off] = v;
        }
    }
    __syncthreads();
    const int n = na;
    if (!n) return;
    const int w = tid >> 4, t16 = tid & 15, p = t16 >> 2, l0 = (t16 & 3) * 8;
    const i64 rb = (i64)(D / 512) * 208;
    const u8* wc = wT + (i64)cb * 208;
    float acc0[8], acc1[8], acc2[8], acc3[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) { acc0[k] = 0.f; acc1[k] = 0.f; acc2[k] = 0.f; acc3[k] = 0.f; }
    float bias0 = 0.f, bias1 = 0.f;
    for (int a = w; a < n; a += 16) {
        const bool two = a + 8 < n;
        const u8* b0 = wc + (i64)li[a] * rb;
        const u8* b1 = wc + (i64)li[two ? a + 8 : a] * rb;
        const uint4 h0 = *reinterpret_cast<const uint4*>(b0);
        const uint2 ql0 = *reinterpret_cast<const uint2*>(b0 + 16 + p * 32 + l0);
        const uint4 qh0 = *reinterpret_cast<const uint4*>(b0 + 144 + p * 16);
        const uint4 h1 = *reinterpret_cast<const uint4*>(b1);
        const uint2 ql1 = *reinterpret_cast<const uint2*>(b1 + 16 + p * 32 + l0);
        const uint4 qh1 = *reinterpret_cast<const uint4*>(b1 + 144 + p * 16);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint4 hdr = u ? h1 : h0;
            const uint2 ql = u ? ql1 : ql0;
            const uint4 qh = u ? qh1 : qh0;
            const float hv = u ? (two ? lv[a + 8] : 0.f) : lv[a];
            const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
            const float d = __low2float(dd), dmin = __high2float(dd);
            int s0, m0, s1, m1;
            scale_min_k4_u32(2 * p, hdr.y, hdr.z, hdr.w, s0, m0);
            scale_min_k4_u32(2 * p + 1, hdr.y, hdr.z, hdr.w, s1, m1);
            const float ds0 = hv * d * (float)s0, ds1 = hv * d * (float)s1;
            bias0 -= hv * dmin * (float)m0;
            bias1 -= hv * dmin * (float)m1;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const u32 ww = (k < 4) ? ql.x : ql.y;
                const u32 qb = (ww >> ((k & 3) * 8)) & 255u;
                const int bit = l0 + k;
                acc0[k] = fmaf(ds0, (float)((qb & 3u) | (((qh.x >> bit) & 1u) << 2)), acc0[k]);
                acc1[k] = fmaf(ds0, (float)(((qb >> 2) & 3u) | (((qh.y >> bit) & 1u) << 2)), acc1[k]);
                acc2[k] = fmaf(ds1, (float)(((qb >> 4) & 3u) | (((qh.z >> bit) & 1u) << 2)), acc2[k]);
                acc3[k] = fmaf(ds1, (float)(((qb >> 6) & 3u) | (((qh.w >> bit) & 1u) << 2)), acc3[k]);
            }
        }
    }
    const int c_off = p * 128 + l0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        sm[w][c_off + k]      = acc0[k] + bias0;
        sm[w][c_off + 32 + k] = acc1[k] + bias0;
        sm[w][c_off + 64 + k] = acc2[k] + bias1;
        sm[w][c_off + 96 + k] = acc3[k] + bias1;
    }
    __syncthreads();
    for (int c0 = 0; c0 < 512; c0 += 128) {
        const int c = c0 + tid;
        const float s = sm[0][c] + sm[1][c] + sm[2][c] + sm[3][c]
                      + sm[4][c] + sm[5][c] + sm[6][c] + sm[7][c];
        atomicAdd(x_out + cb * 512 + c, fwht32(s));
    }
}

// zero-smem fused gate + up + silu(gate)*up + parallel sum-of-squares for lq4_64 decode.
// grid ceil(F / 4), block 128 (4 warps, 1 gate+up pair per warp).
KERNEL llmrq_gate_up_silu_lq4_64(const u8* __restrict__ wg, const u8* __restrict__ wu,
                                 const i8* __restrict__ xq, const float* __restrict__ xd,
                                 const float* __restrict__ xs, int K, int F,
                                 float* __restrict__ h_buf, float* __restrict__ d_ss) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int nblk = K >> 9;
    const i64 rb = (i64)nblk * 272;
    const int t16 = lane & 15, p = t16 >> 2, q16 = t16 & 3, h32 = q16 >> 1, l0 = q16 * 16;
    const bool do_min = (q16 & 1) == 0;

    __shared__ float ss_sm[4];
    float h_sq = 0.f;

    if (row < F) {
        const u8* pg = wg + (i64)row * rb;
        const u8* pu = wu + (i64)row * rb;
        float acc_g = 0.f, acc_u = 0.f;

#pragma unroll 2
        for (int blk = lane >> 4; blk < nblk; blk += 2) {
            const i8* xc = xq + blk * 512 + p * 128 + l0;
            const int4 xl = *reinterpret_cast<const int4*>(xc);
            const int4 xh = *reinterpret_cast<const int4*>(xc + 64);
            const int bi = blk * 16 + 4 * p + h32;
            const float xd0 = xd[bi], xd1 = xd[bi + 2];
            const float xs0 = do_min ? xs[bi] : 0.f;
            const float xs1 = do_min ? xs[bi + 2] : 0.f;

            {
                const u8* b = pg + (i64)blk * 272;
                const uint4 hdr = *reinterpret_cast<const uint4*>(b);
                const uint4 q = *reinterpret_cast<const uint4*>(b + 16 + p * 64 + l0);
                int s0, m0, s1, m1;
                scale_min_k4_u32(2 * p, hdr.y, hdr.z, hdr.w, s0, m0);
                scale_min_k4_u32(2 * p + 1, hdr.y, hdr.z, hdr.w, s1, m1);
                const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
                const float d = __low2float(dd), dmin = __high2float(dd);
                int sl = 0, sh = 0;
                sl = __dp4a((int)q.x & 0x0F0F0F0F, xl.x, sl);
                sh = __dp4a(((int)q.x >> 4) & 0x0F0F0F0F, xh.x, sh);
                sl = __dp4a((int)q.y & 0x0F0F0F0F, xl.y, sl);
                sh = __dp4a(((int)q.y >> 4) & 0x0F0F0F0F, xh.y, sh);
                sl = __dp4a((int)q.z & 0x0F0F0F0F, xl.z, sl);
                sh = __dp4a(((int)q.z >> 4) & 0x0F0F0F0F, xh.z, sh);
                sl = __dp4a((int)q.w & 0x0F0F0F0F, xl.w, sl);
                sh = __dp4a(((int)q.w >> 4) & 0x0F0F0F0F, xh.w, sh);
                acc_g += d * (xd0 * (float)(s0 * sl) + xd1 * (float)(s1 * sh));
                if (do_min) acc_g -= dmin * ((float)m0 * xs0 + (float)m1 * xs1);
            }
            {
                const u8* b = pu + (i64)blk * 272;
                const uint4 hdr = *reinterpret_cast<const uint4*>(b);
                const uint4 q = *reinterpret_cast<const uint4*>(b + 16 + p * 64 + l0);
                int s0, m0, s1, m1;
                scale_min_k4_u32(2 * p, hdr.y, hdr.z, hdr.w, s0, m0);
                scale_min_k4_u32(2 * p + 1, hdr.y, hdr.z, hdr.w, s1, m1);
                const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
                const float d = __low2float(dd), dmin = __high2float(dd);
                int sl = 0, sh = 0;
                sl = __dp4a((int)q.x & 0x0F0F0F0F, xl.x, sl);
                sh = __dp4a(((int)q.x >> 4) & 0x0F0F0F0F, xh.x, sh);
                sl = __dp4a((int)q.y & 0x0F0F0F0F, xl.y, sl);
                sh = __dp4a(((int)q.y >> 4) & 0x0F0F0F0F, xh.y, sh);
                sl = __dp4a((int)q.z & 0x0F0F0F0F, xl.z, sl);
                sh = __dp4a(((int)q.z >> 4) & 0x0F0F0F0F, xh.z, sh);
                sl = __dp4a((int)q.w & 0x0F0F0F0F, xl.w, sl);
                sh = __dp4a(((int)q.w >> 4) & 0x0F0F0F0F, xh.w, sh);
                acc_u += d * (xd0 * (float)(s0 * sl) + xd1 * (float)(s1 * sh));
                if (do_min) acc_u -= dmin * ((float)m0 * xs0 + (float)m1 * xs1);
            }
        }

        const float g = warp_sum(acc_g);
        const float u = warp_sum(acc_u);
        if (lane == 0) {
            const float h = silu(g) * u;
            h_buf[row] = h;
            h_sq = h * h;
        }
    }

    if (lane == 0) ss_sm[warp] = h_sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(d_ss, ss_sm[0] + ss_sm[1] + ss_sm[2] + ss_sm[3]);
    }
}

// 2-way pipelined sparse LQ4_64T down-projection with inline per-block compaction from h_buf + d_ss.
// grid (D/512, splits), block 128, where ceil(F / splits) <= 512.
KERNEL llmrq_down_sparse_pipe(const u8* __restrict__ wT, const float* __restrict__ h_buf, int F,
                              const float* __restrict__ d_ss, float thresh_mul, int D, float* __restrict__ x_out) {
    const int split = blockIdx.y, nsp = gridDim.y, cb = blockIdx.x;
    const int n0 = (int)((i64)F * split / nsp), n1 = (int)((i64)F * (split + 1) / nsp);
    const float thr = sqrtf(*d_ss / (float)F) * thresh_mul;
    __shared__ int li[512];
    __shared__ float lv[512];
    __shared__ int na;
    __shared__ float sm[8][512];
    const int tid = threadIdx.x, lane = tid & 31;
    if (tid == 0) na = 0;
    __syncthreads();
    for (int i0 = n0; i0 < n1; i0 += 128) {
        const int i = i0 + tid;
        const float v = i < n1 ? h_buf[i] : 0.f;
        const bool keep = i < n1 && (thresh_mul <= 0.f ? v != 0.f : fabsf(v) >= thr);
        const u32 m = __ballot_sync(0xffffffff, keep);
        int base = 0;
        if (lane == 0 && m) base = atomicAdd(&na, __popc(m));
        base = __shfl_sync(0xffffffff, base, 0);
        if (keep) {
            const int off = base + __popc(m & ((1u << lane) - 1u));
            li[off] = i;
            lv[off] = v;
        }
    }
    __syncthreads();
    const int n = na;
    if (!n) return;
    const int w = tid >> 4, t16 = tid & 15, p = t16 >> 2, l0 = (t16 & 3) * 16;
    const i64 rb = (i64)(D / 512) * 272;
    const u8* wc = wT + (i64)cb * 272;
    float acc0[16], acc1[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
    float bias0 = 0.f, bias1 = 0.f;
    for (int a = w; a < n; a += 16) {
        const bool two = a + 8 < n;
        const u8* b0 = wc + (i64)li[a] * rb;
        const u8* b1 = wc + (i64)li[two ? a + 8 : a] * rb;
        const uint4 h0 = *reinterpret_cast<const uint4*>(b0);
        const uint4 q0 = *reinterpret_cast<const uint4*>(b0 + 16 + p * 64 + l0);
        const uint4 h1 = *reinterpret_cast<const uint4*>(b1);
        const uint4 q1 = *reinterpret_cast<const uint4*>(b1 + 16 + p * 64 + l0);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint4 hdr = u ? h1 : h0;
            const uint4 qv = u ? q1 : q0;
            const float hv = u ? (two ? lv[a + 8] : 0.f) : lv[a];
            const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
            const float d = __low2float(dd), dmin = __high2float(dd);
            int s0, m0, s1, m1;
            scale_min_k4_u32(2 * p, hdr.y, hdr.z, hdr.w, s0, m0);
            scale_min_k4_u32(2 * p + 1, hdr.y, hdr.z, hdr.w, s1, m1);
            const float ds0 = hv * d * (float)s0, ds1 = hv * d * (float)s1;
            bias0 -= hv * dmin * (float)m0;
            bias1 -= hv * dmin * (float)m1;
            const u32 words[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const u32 ww = words[k];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc0[k * 4 + e] = fmaf(ds0, (float)((ww >> (8 * e)) & 15u), acc0[k * 4 + e]);
                    acc1[k * 4 + e] = fmaf(ds1, (float)((ww >> (8 * e + 4)) & 15u), acc1[k * 4 + e]);
                }
            }
        }
    }
    const int c0 = p * 128 + l0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        sm[w][c0 + i] = acc0[i] + bias0;
        sm[w][c0 + 64 + i] = acc1[i] + bias1;
    }
    __syncthreads();
    for (int c = tid; c < 512; c += 128) {
        const float s = sm[0][c] + sm[1][c] + sm[2][c] + sm[3][c] + sm[4][c] + sm[5][c] + sm[6][c] + sm[7][c];
        atomicAdd(x_out + cb * 512 + c, s);
    }
}

// transposed neuron-major lq4_64 sparse-down gemv.
// grid (D/512, split_k, 1), block 128 (8 neuron lanes x 16 uint4 column lanes).
KERNEL llmrq_down_sparse_lq4_64(const u8* __restrict__ wT, const int* __restrict__ act_idx,
                                const float* __restrict__ act_val, const int* __restrict__ d_cnt,
                                int D, float* __restrict__ x_out) {
    const int n_act = *d_cnt;
    const int split = blockIdx.y;
    const int n_splits = gridDim.y;
    const int start = (int)(((i64)n_act * split) / n_splits);
    const int end   = (int)(((i64)n_act * (split + 1)) / n_splits);
    if (start >= end) return;

    const int blk = blockIdx.x;
    const int w   = threadIdx.x >> 4;
    const int t16 = threadIdx.x & 15;
    const int p   = t16 >> 2;
    const int q16 = t16 & 3;
    const int l0  = q16 * 16;
    const i64 rb  = (i64)(D / 512) * 272;
    const i64 blk_off = (i64)blk * 272;

    float acc0[16], acc1[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
    float bias0 = 0.f, bias1 = 0.f;

    for (int a = start + w; a < end; a += 8) {
        const int j = act_idx[a];
        const float hv = act_val[a];
        const u8* b = wT + (i64)j * rb + blk_off;
        const uint4 hdr = *reinterpret_cast<const uint4*>(b);
        const uint4 qv  = *reinterpret_cast<const uint4*>(b + 16 + p * 64 + l0);
        const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
        const float d = __low2float(dd), dmin = __high2float(dd);
        const u8* sc = reinterpret_cast<const u8*>(&hdr) + 4;
        int s0, m0, s1, m1;
        scale_min_k4(2 * p, sc, s0, m0);
        scale_min_k4(2 * p + 1, sc, s1, m1);

        const float ds0 = hv * d * (float)s0;
        const float ds1 = hv * d * (float)s1;
        bias0 -= hv * dmin * (float)m0;
        bias1 -= hv * dmin * (float)m1;

        const u32 words[4] = { qv.x, qv.y, qv.z, qv.w };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const u32 ww = words[k];
            const int b0 = k * 4;
            acc0[b0 + 0] = fmaf(ds0, (float)((ww >>  0) & 15u), acc0[b0 + 0]);
            acc1[b0 + 0] = fmaf(ds1, (float)((ww >>  4) & 15u), acc1[b0 + 0]);
            acc0[b0 + 1] = fmaf(ds0, (float)((ww >>  8) & 15u), acc0[b0 + 1]);
            acc1[b0 + 1] = fmaf(ds1, (float)((ww >> 12) & 15u), acc1[b0 + 1]);
            acc0[b0 + 2] = fmaf(ds0, (float)((ww >> 16) & 15u), acc0[b0 + 2]);
            acc1[b0 + 2] = fmaf(ds1, (float)((ww >> 20) & 15u), acc1[b0 + 2]);
            acc0[b0 + 3] = fmaf(ds0, (float)((ww >> 24) & 15u), acc0[b0 + 3]);
            acc1[b0 + 3] = fmaf(ds1, (float)((ww >> 28) & 15u), acc1[b0 + 3]);
        }
    }

    __shared__ float sm[8][512];
    const int c0_local = p * 128 + l0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        sm[w][c0_local + i]      = acc0[i] + bias0;
        sm[w][c0_local + 64 + i] = acc1[i] + bias1;
    }
    __syncthreads();

    const int base_col = blk * 512;
#pragma unroll
    for (int c = threadIdx.x; c < 512; c += 128) {
        float sum = sm[0][c] + sm[1][c] + sm[2][c] + sm[3][c]
                  + sm[4][c] + sm[5][c] + sm[6][c] + sm[7][c];
        atomicAdd(x_out + base_col + c, sum);
    }
}

// qwen35 batched prefill kernels

// Parallel causal conv4 over M tokens: grid (ceil(C/256), ceil(M/8), 1), block 256.
// Reads `state` [3, C] without modifying it; follow with `q35_gdn_conv_state_update`.
KERNEL q35_gdn_conv_batch_par(const float* __restrict__ proj, int proj_stride, const float* __restrict__ state,
                              const float* __restrict__ w, int C, int M, float* __restrict__ out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int m0 = blockIdx.y * 8;
    const int m_end = (m0 + 8 < M) ? (m0 + 8) : M;
    const float* wc = w + (i64)c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    auto get_x = [&](int idx) -> float {
        if (idx < 0) return state[(idx + 3) * C + c];
        return proj[(i64)idx * proj_stride + c];
    };
    float s0 = get_x(m0 - 3);
    float s1 = get_x(m0 - 2);
    float s2 = get_x(m0 - 1);
    for (int m = m0; m < m_end; ++m) {
        const float xc = proj[(i64)m * proj_stride + c];
        out[(i64)m * C + c] = silu(w0 * s0 + w1 * s1 + w2 * s2 + w3 * xc);
        s0 = s1;
        s1 = s2;
        s2 = xc;
    }
}

// Updates conv4 state [3, C] after a chunk of M tokens: grid ceil(C/256), block 256.
KERNEL q35_gdn_conv_state_update(const float* __restrict__ proj, int proj_stride, float* __restrict__ state,
                                 int C, int M) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float old0 = state[c], old1 = state[C + c], old2 = state[2 * C + c];
    auto get_x = [&](int idx) -> float {
        if (idx >= 0) return proj[(i64)idx * proj_stride + c];
        if (idx == -1) return old2;
        if (idx == -2) return old1;
        return old0;
    };
    state[c]         = get_x(M - 3);
    state[C + c]     = get_x(M - 2);
    state[2 * C + c] = get_x(M - 1);
}

// batched causal conv4 over m tokens; optionally saves raw qkv slice for speculative rollback.
KERNEL q35_gdn_conv_batch(const float* __restrict__ proj, int proj_stride, float* __restrict__ state,
                          const float* __restrict__ w, int C, int M, float* __restrict__ out,
                          float* __restrict__ raw_save) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = state[c], s1 = state[C + c], s2 = state[2 * C + c];
    const float* wc = w + (i64)c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    for (int m = 0; m < M; ++m) {
        const float xc = proj[(i64)m * proj_stride + c];
        if (raw_save) raw_save[(i64)m * C + c] = xc;
        out[(i64)m * C + c] = silu(w0 * s0 + w1 * s1 + w2 * s2 + w3 * xc);
        s0 = s1;
        s1 = s2;
        s2 = xc;
    }
    state[c] = s0;
    state[C + c] = s1;
    state[2 * C + c] = s2;
}

// batched gated deltanet recurrence over m tokens. grid (nv, 4, 1), block 256.
// splits S=128 rows across 4 blocks per head (32 rows/block, 4 rows/warp -> sr[4][4])
// to fill all SMs and cut register pressure 4x while staying bit-identical per row.
KERNEL q35_gdn_step_batch(const float* __restrict__ qkv, const float* __restrict__ ba,
                          const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                          float* __restrict__ state, float* __restrict__ out,
                          int nk, int nv, int S, int M, float eps) {
    const int h = blockIdx.x, sp = blockIdx.y, kh = h % nk, t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31; // 8 warps, 4 rows per warp (32 rows per split)
    const int j0 = sp * 32;
    const int conv_ch = (2 * nk + nv) * S;
    const float dt_h = dt_bias[h];
    const float a_h  = ssm_a[h];
    const float scale = rsqrtf((float)S);

    // load 4 rows x 4 floats per thread from s^t [128, 128]
    float* st = state + (i64)h * S * S;
    float sr[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int j = j0 + warp + r * 8;
        const float* row = st + (i64)j * S;
#pragma unroll
        for (int u = 0; u < 4; ++u) sr[r][u] = row[lane + 32 * u];
    }

    __shared__ float sq[128], sk[128], sv[32];
    for (int m = 0; m < M; ++m) {
        const float* qm = qkv + (i64)m * conv_ch;
        const float* bm = ba  + (i64)m * (2 * nv);
        const float qv = (t < S) ? qm[kh * S + t] : 0.f;
        const float kv = (t < S) ? qm[nk * S + kh * S + t] : 0.f;
        const float qs = block_sum(qv * qv);
        const float ks = block_sum(kv * kv);
        if (t < S) {
            sq[t] = qv * rsqrtf(qs + eps);
            sk[t] = kv * rsqrtf(ks + eps);
        }
        if (t < 32) {
            sv[t] = qm[2 * nk * S + h * S + j0 + t];
        }
        __syncthreads();

        const float decay = __expf(softplus(bm[nv + h] + dt_h) * a_h);
        const float beta  = sigm(bm[h]);
        float kl[4], ql[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            kl[u] = sk[lane + 32 * u];
            ql[u] = sq[lane + 32 * u];
        }

        float* om = out + (i64)m * (nv * S) + h * S;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int jr = warp + r * 8;
            float dk = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                sr[r][u] *= decay;
                dk = fmaf(sr[r][u], kl[u], dk);
            }
            dk = warp_sum(dk);
            const float delta = (sv[jr] - dk) * beta;
            float o = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                sr[r][u] = fmaf(kl[u], delta, sr[r][u]);
                o = fmaf(sr[r][u], ql[u], o);
            }
            o = warp_sum(o);
            if (lane == 0) om[j0 + jr] = o * scale;
        }
        __syncthreads();
    }

    // store updated s^t slice
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int j = j0 + warp + r * 8;
        float* row = st + (i64)j * S;
#pragma unroll
        for (int u = 0; u < 4; ++u) row[lane + 32 * u] = sr[r][u];
    }
}

// batched deltanet output gated rmsnorm -> fp16 [m, nv * s]. grid (nv, m, 1), block s.
KERNEL q35_gated_norm_h_batch(const float* __restrict__ o, const float* __restrict__ proj, int proj_stride, int z_off,
                              const float* __restrict__ w, int nv, int S, float eps, __half* __restrict__ out_h) {
    const int h = blockIdx.x, m = blockIdx.y, t = threadIdx.x;
    const i64 idx = (i64)m * (nv * S) + (i64)h * S + t;
    const float x = o[idx];
    const float r = rsqrtf(block_sum(x * x) / S + eps);
    const float z = proj[(i64)m * proj_stride + z_off + (i64)h * S + t];
    out_h[idx] = __float2half(x * r * w[t] * silu(z));
}

// batched q/k rmsnorm, partial neox rope, and f16/q8 kv write for m tokens. grid (nh + nkv, m, 1), block hd.
KERNEL q35_qk_rope_batch(const float* __restrict__ qf, const float* __restrict__ k, const float* __restrict__ v,
                         const float* __restrict__ qw, const float* __restrict__ kw,
                         int nh, int nkv, int hd, int n_rot, float base, float eps, int pos0,
                         float* __restrict__ q_out, int kv_q8,
                         __half* kc, __half* vc, i8* kq, __half* ks, i8* vq, __half* vs,
                         int tree, unsigned long long depths) {
    const int b = blockIdx.x, m = blockIdx.y, t = threadIdx.x;
    // K/V always go to slot pos0 + m; a tree node's position is its depth instead
    const int slot = pos0 + m;
    const int pos = tree ? pos0 + (int)((depths >> (4 * m)) & 15ull) : slot;
    const bool isq = b < nh;
    const i64 q_stride = (i64)nh * 2 * hd;
    const i64 kv_stride = (i64)nkv * hd;
    const float x = isq ? qf[(i64)m * q_stride + (i64)b * 2 * hd + t]
                        : k[(i64)m * kv_stride + (i64)(b - nh) * hd + t];
    const float r = rsqrtf(block_sum(x * x) / hd + eps);
    __shared__ float sh[512];
    const float y = x * r * (isq ? qw[t] : kw[t]);
    sh[t] = y;
    __syncthreads();
    float o = y;
    const int half = n_rot / 2;
    if (t < n_rot) {
        const int i = t < half ? t : t - half;
        const float th = (float)pos * powf(base, -2.f * i / n_rot);
        float sn, cs;
        __sincosf(th, &sn, &cs);
        o = t < half ? sh[t] * cs - sh[t + half] * sn : sh[t - half] * sn + sh[t] * cs;
    }
    if (isq) {
        q_out[((i64)m * nh + b) * hd + t] = o;
    } else {
        const i64 c = ((i64)slot * nkv + (b - nh)) * hd + t;
        const float vv = v[(i64)m * kv_stride + (i64)(b - nh) * hd + t];
        if (kv_q8 == 1) {
            const float ak = warp_max(fabsf(o));
            const float dk = ak / 127.f;
            const float idk = dk > 0.f ? 1.f / dk : 0.f;
            kq[c] = (i8)__float2int_rn(o * idk);
            if ((t & 31) == 0) ks[c >> 5] = __float2half(dk);
            const float av = warp_max(fabsf(vv));
            const float dv = av / 127.f;
            const float idv = dv > 0.f ? 1.f / dv : 0.f;
            vq[c] = (i8)__float2int_rn(vv * idv);
            if ((t & 31) == 0) vs[c >> 5] = __float2half(dv);
        } else if (kv_q8 == 2) {
            const float ak = warp_max(fabsf(o));
            const float dk = ak / 7.f;
            const float idk = dk > 0.f ? 1.f / dk : 0.f;
            const int qk = max(-8, min(7, __float2int_rn(o * idk))) + 8;
            const int qk_hi = __shfl_xor_sync(0xffffffff, qk, 1);
            if ((t & 1) == 0) reinterpret_cast<u8*>(kq)[c >> 1] = (u8)((qk & 15) | ((qk_hi & 15) << 4));
            if ((t & 31) == 0) ks[c >> 5] = __float2half(dk);
            const float av = warp_max(fabsf(vv));
            const float dv = av / 7.f;
            const float idv = dv > 0.f ? 1.f / dv : 0.f;
            const int qv = max(-8, min(7, __float2int_rn(vv * idv))) + 8;
            const int qv_hi = __shfl_xor_sync(0xffffffff, qv, 1);
            if ((t & 1) == 0) reinterpret_cast<u8*>(vq)[c >> 1] = (u8)((qv & 15) | ((qv_hi & 15) << 4));
            if ((t & 31) == 0) vs[c >> 5] = __float2half(dv);
        } else {
            kc[c] = __float2half(o);
            vc[c] = __float2half(vv);
        }
    }
}

// Tensor-core FlashAttention-2 prefill for Qwen3.5 (D = 256, F16/Q8/Q4 KV cache + output sigmoid gate).
// Q [M, nh * 256] fp32, qf [M, nh * 512] fp32 (gate in second half), out_h [M, nh * 256] fp16.
// grid (ceil(M/64), nh, 1), block 128 (4 warps x 16 query rows), smem (64 + 32 + 32) * 264 * 2 = 67584 B.
KERNEL q35_flash256_h(const float* __restrict__ q, int kv_mode,
                      const __half* kc, const __half* vc,
                      const i8* kq, const __half* ks, const i8* vq, const __half* vs,
                      int M, int pos0, int nh, int nkv, int group, float scale_log2,
                      const float* __restrict__ qf, __half* __restrict__ out_h) {
    constexpr int D = 256, BM = 64, BN = 32, LD = D + 8;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* sQ = reinterpret_cast<__half*>(smem_raw);
    __half* sK = sQ + BM * LD;
    __half* sV = sK + BN * LD;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int h = blockIdx.y, kh = h / group;
    const int q0 = blockIdx.x * BM;
    const int Nk = pos0 + M;

    // 1. Load Q tile [64, 256] fp32 -> fp16 into sQ
    for (int i = tid; i < BM * (D / 4); i += 128) {
        const int r = i / (D / 4);
        const int c = (i % (D / 4)) * 4;
        const int gr = q0 + r;
        if (gr < M) {
            const float4 v = *reinterpret_cast<const float4*>(q + ((i64)gr * nh + h) * D + c);
            __half2* dst = reinterpret_cast<__half2*>(&sQ[r * LD + c]);
            dst[0] = __floats2half2_rn(v.x, v.y);
            dst[1] = __floats2half2_rn(v.z, v.w);
        } else {
            *reinterpret_cast<uint2*>(&sQ[r * LD + c]) = make_uint2(0, 0);
        }
    }
    __syncthreads();

    float o[D / 8][4];
#pragma unroll
    for (int i = 0; i < D / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;
    const int row0 = q0 + warp * 16 + (lane >> 2), row1 = row0 + 8;
    const int ap0 = pos0 + row0, ap1 = pos0 + row1;

    int n_tiles = (Nk + BN - 1) / BN;
    n_tiles = min(n_tiles, (pos0 + q0 + BM - 1) / BN + 1);

    for (int j = 0; j < n_tiles; ++j) {
        const int kbase = j * BN;
        // 2. Cooperatively load/dequantize K and V tiles [32, 256] -> sK, sV
        for (int i = tid; i < BN * (D / 4); i += 128) {
            const int r = i / (D / 4);
            const int c = (i % (D / 4)) * 4;
            const int p = kbase + r;
            if (p < Nk) {
                const i64 base = ((i64)p * nkv + kh) * D + c;
                if (kv_mode == 0) {
                    *reinterpret_cast<uint2*>(&sK[r * LD + c]) = *reinterpret_cast<const uint2*>(kc + base);
                    *reinterpret_cast<uint2*>(&sV[r * LD + c]) = *reinterpret_cast<const uint2*>(vc + base);
                } else if (kv_mode == 1) {
                    const float sck = __half2float(ks[base >> 5]);
                    const float scv = __half2float(vs[base >> 5]);
                    const int kv = *reinterpret_cast<const int*>(kq + base);
                    const int vv = *reinterpret_cast<const int*>(vq + base);
                    const i8* kb = reinterpret_cast<const i8*>(&kv);
                    const i8* vb = reinterpret_cast<const i8*>(&vv);
                    __half2* dk = reinterpret_cast<__half2*>(&sK[r * LD + c]);
                    __half2* dv = reinterpret_cast<__half2*>(&sV[r * LD + c]);
                    dk[0] = __floats2half2_rn(sck * (float)kb[0], sck * (float)kb[1]);
                    dk[1] = __floats2half2_rn(sck * (float)kb[2], sck * (float)kb[3]);
                    dv[0] = __floats2half2_rn(scv * (float)vb[0], scv * (float)vb[1]);
                    dv[1] = __floats2half2_rn(scv * (float)vb[2], scv * (float)vb[3]);
                } else {
                    const float sck = __half2float(ks[base >> 5]);
                    const float scv = __half2float(vs[base >> 5]);
                    const u8* kp4 = reinterpret_cast<const u8*>(kq) + (base >> 1);
                    const u8* vp4 = reinterpret_cast<const u8*>(vq) + (base >> 1);
                    const u8 kb0 = kp4[0], kb1 = kp4[1];
                    const u8 vb0 = vp4[0], vb1 = vp4[1];
                    __half2* dk = reinterpret_cast<__half2*>(&sK[r * LD + c]);
                    __half2* dv = reinterpret_cast<__half2*>(&sV[r * LD + c]);
                    dk[0] = __floats2half2_rn(sck * (float)((kb0 & 15) - 8), sck * (float)((kb0 >> 4) - 8));
                    dk[1] = __floats2half2_rn(sck * (float)((kb1 & 15) - 8), sck * (float)((kb1 >> 4) - 8));
                    dv[0] = __floats2half2_rn(scv * (float)((vb0 & 15) - 8), scv * (float)((vb0 >> 4) - 8));
                    dv[1] = __floats2half2_rn(scv * (float)((vb1 & 15) - 8), scv * (float)((vb1 >> 4) - 8));
                }
            } else {
                *reinterpret_cast<uint2*>(&sK[r * LD + c]) = make_uint2(0, 0);
                *reinterpret_cast<uint2*>(&sV[r * LD + c]) = make_uint2(0, 0);
            }
        }
        __syncthreads();

        // 3. S = Q @ K^T [64, 32] via Tensor Cores (mma.sync m16n8k16)
        float s[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < D / 16; ++kk) {
            u32 qa[4];
            ldsm_x4(qa, &sQ[(warp * 16 + (lane & 15)) * LD + kk * 16 + (lane >> 4) * 8]);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                u32 kb[4];
                ldsm_x4(kb, &sK[(np * 16 + (lane & 7) + (lane >> 4) * 8) * LD + kk * 16 + ((lane >> 3) & 1) * 8]);
                mma_h(s[2 * np], qa, kb[0], kb[1]);
                mma_h(s[2 * np + 1], qa, kb[2], kb[3]);
            }
        }

        // 4. Causal mask + online exp2f softmax
        if (kbase + BN > Nk || kbase + BN - 1 > pos0 + q0) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int key = kbase + nt * 8 + 2 * (lane & 3) + (e & 1);
                    const int ap = (e < 2) ? ap0 : ap1;
                    if (key >= Nk || key > ap) s[nt][e] = NEG_INF;
                }
        }
        float mx0 = m0, mx1 = m1;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] *= scale_log2; s[nt][1] *= scale_log2;
            s[nt][2] *= scale_log2; s[nt][3] *= scale_log2;
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        const float r0 = (mx0 == NEG_INF) ? 0.f : mx0, r1 = (mx1 == NEG_INF) ? 0.f : mx1;
        const float a0 = exp2f(m0 - r0), a1 = exp2f(m1 - r1);
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - r0); s[nt][1] = exp2f(s[nt][1] - r0);
            s[nt][2] = exp2f(s[nt][2] - r1); s[nt][3] = exp2f(s[nt][3] - r1);
            ps0 += s[nt][0] + s[nt][1];
            ps1 += s[nt][2] + s[nt][3];
        }
        l0 = l0 * a0 + ps0;
        l1 = l1 * a1 + ps1;
        m0 = mx0; m1 = mx1;
#pragma unroll
        for (int i = 0; i < D / 8; ++i) {
            o[i][0] *= a0; o[i][1] *= a0;
            o[i][2] *= a1; o[i][3] *= a1;
        }

        // 5. O += P @ V via Tensor Cores
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            u32 pa[4];
            pa[0] = pack_h(s[2 * kk][0], s[2 * kk][1]);
            pa[1] = pack_h(s[2 * kk][2], s[2 * kk][3]);
            pa[2] = pack_h(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            pa[3] = pack_h(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
            for (int dp = 0; dp < D / 16; ++dp) {
                u32 vb[4];
                ldsm_x4_t(vb, &sV[(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LD + dp * 16 + (lane >> 4) * 8]);
                mma_h(o[2 * dp], pa, vb[0], vb[1]);
                mma_h(o[2 * dp + 1], pa, vb[2], vb[3]);
            }
        }
        __syncthreads();
    }

    // 6. Normalize, apply Qwen3.5 sigmoid output gate, write FP16 [M, nh * 256]
    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    const float i0 = 1.f / l0, i1 = 1.f / l1;
    const i64 q_stride = (i64)nh * 2 * D;
    const i64 o_stride = (i64)nh * D;
#pragma unroll
    for (int dt = 0; dt < D / 8; ++dt) {
        const int col = dt * 8 + 2 * (lane & 3);
        if (row0 < M) {
            const i64 gbase = (i64)row0 * q_stride + (i64)h * 2 * D + D + col;
            const float g0 = sigm(qf[gbase]);
            const float g1 = sigm(qf[gbase + 1]);
            *reinterpret_cast<__half2*>(&out_h[(i64)row0 * o_stride + (i64)h * D + col]) =
                __floats2half2_rn(o[dt][0] * i0 * g0, o[dt][1] * i0 * g1);
        }
        if (row1 < M) {
            const i64 gbase = (i64)row1 * q_stride + (i64)h * 2 * D + D + col;
            const float g0 = sigm(qf[gbase]);
            const float g1 = sigm(qf[gbase + 1]);
            *reinterpret_cast<__half2*>(&out_h[(i64)row1 * o_stride + (i64)h * D + col]) =
                __floats2half2_rn(o[dt][2] * i1 * g0, o[dt][3] * i1 * g1);
        }
    }
}

// batched causal full-attention with online softmax -> fp16 [m, nh * hd]. grid (nh, m, 1), block hd.
KERNEL q35_attn_prefill_batch(const float* __restrict__ q, int kv_q8,
                              const __half* kc, const __half* vc,
                              const i8* kq, const __half* ks, const i8* vq, const __half* vs,
                              int pos0, int nh, int nkv, int hd, int group, float scale,
                              const float* __restrict__ qf, __half* __restrict__ out_h) {
    const int h = blockIdx.x, m = blockIdx.y, t = threadIdx.x;
    const int kh = h / group;
    const int n = pos0 + m + 1;
    const int warp = t >> 5, lane = t & 31, nw = blockDim.x >> 5; // nw = 8 for hd = 256
    __shared__ float qs[256];
    __shared__ float st[8];
    qs[t] = q[((i64)m * nh + h) * hd + t] * scale;
    __syncthreads();

    float mx = NEG_INF;
    float lsum = 0.f;
    float acc = 0.f;
    const int g32_t = t >> 5;

    for (int p0 = 0; p0 < n; p0 += nw) {
        const int p = p0 + warp;
        float d = NEG_INF;
        if (p < n) {
            const i64 base = ((i64)p * nkv + kh) * hd;
            float s = 0.f;
            if (kv_q8 == 1) {
                for (int g32 = 0; g32 < hd / 32; ++g32) {
                    const float sck = __half2float(ks[(base >> 5) + g32]);
                    s = fmaf(sck * (float)kq[base + g32 * 32 + lane], qs[g32 * 32 + lane], s);
                }
            } else if (kv_q8 == 2) {
                const u8* kq4 = reinterpret_cast<const u8*>(kq) + (base >> 1);
                const int sh_l = (lane & 1) * 4;
                for (int g32 = 0; g32 < hd / 32; ++g32) {
                    const float sck = __half2float(ks[(base >> 5) + g32]);
                    const int idx = g32 * 32 + lane;
                    const int qv4 = ((kq4[idx >> 1] >> sh_l) & 15) - 8;
                    s = fmaf(sck * (float)qv4, qs[idx], s);
                }
            } else {
                const __half* kr = kc + base;
                for (int i = lane; i < hd; i += 32) s = fmaf(__half2float(kr[i]), qs[i], s);
            }
            d = warp_sum(s);
        }
        if (lane == 0) st[warp] = d;
        __syncthreads();

        const int cnt = (n - p0 < nw) ? (n - p0) : nw;
        float tile_mx = mx;
        for (int u = 0; u < cnt; ++u) tile_mx = fmaxf(tile_mx, st[u]);
        const float rescale = (mx == NEG_INF) ? 0.f : __expf(mx - tile_mx);
        lsum *= rescale;
        acc  *= rescale;
        mx = tile_mx;
        for (int u = 0; u < cnt; ++u) {
            const float w = __expf(st[u] - mx);
            lsum += w;
            const i64 base = ((i64)(p0 + u) * nkv + kh) * hd;
            const float vv = (kv_q8 == 1)
                ? (__half2float(vs[(base >> 5) + g32_t]) * (float)vq[base + t])
                : (kv_q8 == 2)
                ? (__half2float(vs[(base >> 5) + g32_t]) * (float)(((reinterpret_cast<const u8*>(vq)[(base + t) >> 1] >> ((t & 1) * 4)) & 15) - 8))
                : __half2float(vc[base + t]);
            acc = fmaf(w, vv, acc);
        }
        __syncthreads();
    }

    const i64 q_stride = (i64)nh * 2 * hd;
    const float gate = sigm(qf[(i64)m * q_stride + (i64)h * 2 * hd + hd + t]);
    out_h[((i64)m * nh + h) * hd + t] = __float2half((acc / lsum) * gate);
}

// split-k decode attention (part 1): grid (nh, nsplit, 1), block hd.
// computes online-softmax partial (m, l, o) per split using device dpos.
KERNEL q35_attn_dec_split_d(const float* __restrict__ q, int kv_q8,
                            const __half* kc, const __half* vc,
                            const i8* kq, const __half* ks, const i8* vq, const __half* vs,
                            const int* dpos, int nkv, int hd, int group, float scale,
                            float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
    const int n = *dpos + 1;
    const int h = blockIdx.x, sp = blockIdx.y, nsp = gridDim.y;
    const int start = (n * sp) / nsp;
    const int end   = (n * (sp + 1)) / nsp;
    const int idx   = h * nsp + sp;
    const int t = threadIdx.x;
    if (start >= end) {
        if (t == 0) {
            part_m[idx] = NEG_INF;
            part_l[idx] = 0.f;
        }
        return;
    }

    const int kh = h / group;
    const int warp = t >> 5, lane = t & 31, nw = blockDim.x >> 5;
    __shared__ float qs[256];
    __shared__ float st[8];
    qs[t] = q[(i64)h * hd + t] * scale;
    __syncthreads();

    float mx = NEG_INF;
    float lsum = 0.f;
    float acc = 0.f;
    const int g32_t = t >> 5;

    for (int p0 = start; p0 < end; p0 += nw) {
        const int p = p0 + warp;
        float d = NEG_INF;
        if (p < end) {
            const i64 base = ((i64)p * nkv + kh) * hd;
            float s = 0.f;
            if (kv_q8 == 1) {
                for (int g32 = 0; g32 < hd / 32; ++g32) {
                    const float sck = __half2float(ks[(base >> 5) + g32]);
                    s = fmaf(sck * (float)kq[base + g32 * 32 + lane], qs[g32 * 32 + lane], s);
                }
            } else if (kv_q8 == 2) {
                const u8* kq4 = reinterpret_cast<const u8*>(kq) + (base >> 1);
                const int sh_l = (lane & 1) * 4;
                for (int g32 = 0; g32 < hd / 32; ++g32) {
                    const float sck = __half2float(ks[(base >> 5) + g32]);
                    const int idx = g32 * 32 + lane;
                    const int qv4 = ((kq4[idx >> 1] >> sh_l) & 15) - 8;
                    s = fmaf(sck * (float)qv4, qs[idx], s);
                }
            } else {
                const __half* kr = kc + base;
                for (int i = lane; i < hd; i += 32) s = fmaf(__half2float(kr[i]), qs[i], s);
            }
            d = warp_sum(s);
        }
        if (lane == 0) st[warp] = d;
        __syncthreads();

        const int cnt = (end - p0 < nw) ? (end - p0) : nw;
        float tile_mx = mx;
        for (int u = 0; u < cnt; ++u) tile_mx = fmaxf(tile_mx, st[u]);
        const float rescale = (mx == NEG_INF) ? 0.f : __expf(mx - tile_mx);
        lsum *= rescale;
        acc  *= rescale;
        mx = tile_mx;
        for (int u = 0; u < cnt; ++u) {
            const float w = __expf(st[u] - mx);
            lsum += w;
            const i64 base = ((i64)(p0 + u) * nkv + kh) * hd;
            const float vv = (kv_q8 == 1)
                ? (__half2float(vs[(base >> 5) + g32_t]) * (float)vq[base + t])
                : (kv_q8 == 2)
                ? (__half2float(vs[(base >> 5) + g32_t]) * (float)(((reinterpret_cast<const u8*>(vq)[(base + t) >> 1] >> ((t & 1) * 4)) & 15) - 8))
                : __half2float(vc[base + t]);
            acc = fmaf(w, vv, acc);
        }
        __syncthreads();
    }

    if (t == 0) {
        part_m[idx] = mx;
        part_l[idx] = lsum;
    }
    part_o[(i64)idx * hd + t] = acc;
}

// split-k decode attention (part 2): merges partials, applies output gate, quantizes to q8. grid nh, block hd.
KERNEL q35_attn_merge_d(const float* __restrict__ part_m, const float* __restrict__ part_l,
                        const float* __restrict__ part_o, int nsp, int hd,
                        const float* __restrict__ qf, i8* __restrict__ xq, float* __restrict__ xd) {
    const int h = blockIdx.x, t = threadIdx.x;
    const int base_sp = h * nsp;
    float mx = NEG_INF;
    for (int sp = 0; sp < nsp; ++sp) {
        if (part_l[base_sp + sp] > 0.f) mx = fmaxf(mx, part_m[base_sp + sp]);
    }
    float lsum = 0.f;
    float acc = 0.f;
    for (int sp = 0; sp < nsp; ++sp) {
        const float lp = part_l[base_sp + sp];
        if (lp > 0.f) {
            const float w = __expf(part_m[base_sp + sp] - mx);
            lsum += lp * w;
            acc = fmaf(part_o[(i64)(base_sp + sp) * hd + t], w, acc);
        }
    }
    const float o = (acc / lsum) * sigm(qf[(i64)h * 2 * hd + hd + t]);
    q8_put(o, true, (i64)h * hd + t, xq, xd);
}

// batched deltanet gated rmsnorm -> q8 [m, nv * s] for multi-token verify.
KERNEL q35_gated_norm_q8_batch(const float* __restrict__ o, const float* __restrict__ proj, int proj_stride, int z_off,
                               const float* __restrict__ w, int nv, int S, float eps, i8* xq, float* xd) {
    const int h = blockIdx.x, m = blockIdx.y, t = threadIdx.x;
    const i64 idx = (i64)m * (nv * S) + (i64)h * S + t;
    const float x = o[idx];
    const float r = rsqrtf(block_sum(x * x) / S + eps);
    const float z = proj[(i64)m * proj_stride + z_off + (i64)h * S + t];
    q8_put(x * r * w[t] * silu(z), true, idx, xq, xd);
}

// batched causal full-attention -> q8 [m, nh * hd] for multi-token verify.
KERNEL q35_attn_verify_q8_batch(const float* __restrict__ q, int kv_q8,
                                const __half* kc, const __half* vc,
                                const i8* kq, const __half* ks, const i8* vq, const __half* vs,
                                int pos0, int nh, int nkv, int hd, int group, float scale,
                                const float* __restrict__ qf, i8* xq, float* xd) {
    const int h = blockIdx.x, m = blockIdx.y, t = threadIdx.x;
    const int kh = h / group;
    const int n = pos0 + m + 1;
    const int warp = t >> 5, lane = t & 31, nw = blockDim.x >> 5;
    __shared__ float qs[256];
    __shared__ float st[8];
    qs[t] = q[((i64)m * nh + h) * hd + t] * scale;
    __syncthreads();

    float mx = NEG_INF;
    float lsum = 0.f;
    float acc = 0.f;
    const int g32_t = t >> 5;
    for (int p0 = 0; p0 < n; p0 += nw) {
        const int p = p0 + warp;
        float d = NEG_INF;
        if (p < n) {
            const i64 base = ((i64)p * nkv + kh) * hd;
            float s = 0.f;
            if (kv_q8 == 1) {
                for (int g32 = 0; g32 < hd / 32; ++g32) {
                    const float sck = __half2float(ks[(base >> 5) + g32]);
                    s = fmaf(sck * (float)kq[base + g32 * 32 + lane], qs[g32 * 32 + lane], s);
                }
            } else if (kv_q8 == 2) {
                const u8* kq4 = reinterpret_cast<const u8*>(kq) + (base >> 1);
                const int sh_l = (lane & 1) * 4;
                for (int g32 = 0; g32 < hd / 32; ++g32) {
                    const float sck = __half2float(ks[(base >> 5) + g32]);
                    const int idx = g32 * 32 + lane;
                    const int qv4 = ((kq4[idx >> 1] >> sh_l) & 15) - 8;
                    s = fmaf(sck * (float)qv4, qs[idx], s);
                }
            } else {
                const __half* kr = kc + base;
                for (int i = lane; i < hd; i += 32) s = fmaf(__half2float(kr[i]), qs[i], s);
            }
            d = warp_sum(s);
        }
        if (lane == 0) st[warp] = d;
        __syncthreads();
        const int cnt = (n - p0 < nw) ? (n - p0) : nw;
        float tile_mx = mx;
        for (int u = 0; u < cnt; ++u) tile_mx = fmaxf(tile_mx, st[u]);
        const float rescale = (mx == NEG_INF) ? 0.f : __expf(mx - tile_mx);
        lsum *= rescale;
        acc  *= rescale;
        mx = tile_mx;
        for (int u = 0; u < cnt; ++u) {
            const float w = __expf(st[u] - mx);
            lsum += w;
            const i64 base = ((i64)(p0 + u) * nkv + kh) * hd;
            const float vv = (kv_q8 == 1)
                ? (__half2float(vs[(base >> 5) + g32_t]) * (float)vq[base + t])
                : (kv_q8 == 2)
                ? (__half2float(vs[(base >> 5) + g32_t]) * (float)(((reinterpret_cast<const u8*>(vq)[(base + t) >> 1] >> ((t & 1) * 4)) & 15) - 8))
                : __half2float(vc[base + t]);
            acc = fmaf(w, vv, acc);
        }
        __syncthreads();
    }
    const i64 q_stride = (i64)nh * 2 * hd;
    const float gate = sigm(qf[(i64)m * q_stride + (i64)h * 2 * hd + hd + t]);
    q8_put((acc / lsum) * gate, true, ((i64)m * nh + h) * hd + t, xq, xd);
}

// swiglu fp32 gu [m, 2*f] -> fp16 [m, f].
KERNEL llm_silu_f2h(const float* __restrict__ gu, int F, int M, __half* __restrict__ out) {
    const i64 id = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (i64)M * F) return;
    const i64 m = id / F, i = id % F;
    const float* g = gu + m * 2 * F;
    out[id] = __float2half(silu(g[i]) * g[F + i]);
}

// single-block argmax over vocab logits. grid (1,1,1), block 512.
KERNEL llm_argmax(const float* __restrict__ logits, int n, u32* __restrict__ out_id) {
    float best_v = NEG_INF;
    u32 best_i = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = (u32)i;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, best_v, o);
        const u32 oi = __shfl_xor_sync(0xffffffff, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[16];
    __shared__ u32 si[16];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) {
        sv[warp] = best_v;
        si[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 16) ? sv[lane] : NEG_INF;
        u32 idx = (lane < 16) ? si[lane] : 0;
        for (int o = 8; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, v, o);
            const u32 oi = __shfl_xor_sync(0xffffffff, idx, o);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) *out_id = idx;
    }
}

// MoE router: softmax over E fp32 logits (w [E, D]) of x, top-k by probability, weights
// renormalized over the k; plus the shared expert's gate logit dot(wsh, x). One block of 256.
KERNEL q4_router(const float* x, const float* w, const float* wsh, int D, int E, int k, int* ids, float* wts, float* shg) {
    __shared__ float lg[512];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, nw = blockDim.x >> 5;
    for (int e = warp; e <= E; e += nw) {
        const float* r = e < E ? w + (i64)e * D : wsh;
        float d = 0.f;
        for (int i = lane; i < D; i += 32) d += r[i] * x[i];
        d = warp_sum(d);
        if (lane == 0) {
            if (e < E) lg[e] = d;
            else shg[0] = d;
        }
    }
    __syncthreads();
    if (t == 0) {
        float mx = NEG_INF;
        for (int e = 0; e < E; ++e) mx = fmaxf(mx, lg[e]);
        float s = 0.f;
        for (int e = 0; e < E; ++e) {
            lg[e] = __expf(lg[e] - mx);
            s += lg[e];
        }
        float tot = 0.f;
        for (int j = 0; j < k; ++j) {
            int best = 0;
            float bv = -1.f;
            for (int e = 0; e < E; ++e)
                if (lg[e] > bv) {
                    bv = lg[e];
                    best = e;
                }
            ids[j] = best;
            wts[j] = bv / s;
            tot += bv / s;
            lg[best] = -2.f;
        }
        for (int j = 0; j < k; ++j) wts[j] /= tot;
    }
}

// The routed experts' gate|up GEMV: grid (2F/4, k), block 128. Expert e = ids[blockIdx.y]
// reads its gate / up matrices [F, K] at pg[e] / pu[e] (VRAM, or host memory mapped into the
// GPU's address space: only these k experts cross PCIe). y [k, 2F] = gate | up.
KERNEL q4_moe_gu(const unsigned long long* pg, const unsigned long long* pu, int tg, int tu, const int* ids, int F, int K,
                 const i8* xq, const float* xd, float* y) {
    const int e = ids[blockIdx.y];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= 2 * F) return;
    const bool g = row < F;
    const int type = g ? tg : tu;
    const u8* r = (const u8*)(g ? pg[e] : pu[e]) + (i64)(g ? row : row - F) * row_bytes(type, K);
    float acc[1] = {0.f};
    switch (type) {
        case 0: dot_q4k<1>(r, K / 256, xq, xd, K, lane, acc); break;
        case 1: dot_q5k<1>(r, K / 256, xq, xd, K, lane, acc); break;
        case 2: dot_q6k<1>(r, K / 256, xq, xd, K, lane, acc); break;
        case 3: dot_q8_0<1>(r, K / 32, xq, xd, K, lane, acc); break;
        case 5: dot_lq4_64<1>(r, K / 512, xq, xd, K, lane, acc); break;
        default: dot_q4_0<1>(r, K / 32, xq, xd, K, lane, acc); break;
    }
    const float v = warp_sum(acc[0]);
    if (lane == 0) y[(i64)blockIdx.y * 2 * F + row] = v;
}

// The routed experts' down GEMV: grid (D/4, k); expert slot j reads its own input row j of
// xq [k, F] and writes y [k, D].
KERNEL q4_moe_down(const unsigned long long* pd, int td, const int* ids, int D, int F, const i8* xq, const float* xd, float* y) {
    const int j = blockIdx.y, e = ids[j];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= D) return;
    const u8* r = (const u8*)pd[e] + (i64)row * row_bytes(td, F);
    const i8* xj = xq + (i64)j * F;
    const float* dj = xd + (i64)j * (F / 32);
    float acc[1] = {0.f};
    switch (td) {
        case 0: dot_q4k<1>(r, F / 256, xj, dj, F, lane, acc); break;
        case 1: dot_q5k<1>(r, F / 256, xj, dj, F, lane, acc); break;
        case 2: dot_q6k<1>(r, F / 256, xj, dj, F, lane, acc); break;
        case 3: dot_q8_0<1>(r, F / 32, xj, dj, F, lane, acc); break;
        case 5: dot_lq4_64<1>(r, F / 512, xj, dj, F, lane, acc); break;
        default: dot_q4_0<1>(r, F / 32, xj, dj, F, lane, acc); break;
    }
    const float v = warp_sum(acc[0]);
    if (lane == 0) y[(i64)j * D + row] = v;
}

// out = sum_j wts[j] y[j] + sigmoid(shg) ysh. grid D/256.
KERNEL q4_moe_combine(const float* y, const float* wts, int k, const float* ysh, const float* shg, int D, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    float v = sigm(shg[0]) * ysh[i];
    for (int j = 0; j < k; ++j) v += wts[j] * y[(i64)j * D + i];
    out[i] = v;
}

// The n-gram embedding block (PLE) on the residual res [hc, D], one block per stream (grid hc,
// block 256). kv = ple_key . e [hc*D] | ple_value . e [D]. Per stream: gate = sigmoid(signed
// sqrt(<norm_k(key), norm_q(res)> / sqrt(D))); g = value * gate; n = RMSNorm(g) * nc; a
// depthwise causal conv (kernel 4, dilation 3) over n with history hist [9, hc*D] (ring, slot
// t % 9); res += g + silu(conv).
KERNEL q4_ple(const float* kv, float* res, const float* nk, const float* nq, const float* nc, const float* cw, float* hist,
              int t, int D, int hc, float eps) {
    const int s = blockIdx.x;
    const i64 base = (i64)s * D;
    const float* key = kv + base;
    const float* val = kv + (i64)hc * D;
    float sk = 0.f, sq = 0.f, sv = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sk += key[i] * key[i];
        sq += res[base + i] * res[base + i];
        sv += val[i] * val[i];
    }
    const float rk = rsqrtf(block_sum(sk) / D + eps);
    const float rq = rsqrtf(block_sum(sq) / D + eps);
    sv = block_sum(sv);
    float dot = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) dot += (key[i] * rk * nk[base + i]) * (res[base + i] * rq * nq[base + i]);
    dot = block_sum(dot) * rsqrtf((float)D);
    const float sg = dot > 0.f ? 1.f : (dot < 0.f ? -1.f : 0.f);
    const float gate = sigm(sg * sqrtf(fmaxf(fabsf(dot), 1e-6f)));
    const float rg = rsqrtf(gate * gate * sv / D + eps);
    const int s0 = ((t - 9) % 9 + 9) % 9, s1 = ((t - 6) % 9 + 9) % 9, s2 = ((t - 3) % 9 + 9) % 9, sn = t % 9;
    const i64 W = (i64)hc * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const i64 c = base + i;
        const float g = val[i] * gate;
        const float n = g * rg * nc[c];
        const float* w = cw + c * 4;
        const float conv = w[0] * hist[s0 * W + c] + w[1] * hist[s1 * W + c] + w[2] * hist[s2 * W + c] + w[3] * n;
        hist[sn * W + c] = n;
        res[c] += g + silu(conv);
    }
}

// fp32 -> q8 (a vector that feeds a GEMV). grid ceil(n/256).
KERNEL q4_quant(const float* x, int n, i8* xq, float* xd) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    q8_put(i < n ? x[i] : 0.f, i < n, i, xq, xd);
}

// nvfp4_planes (type 45) & f8_e4m3 (type 44) blackwell kernels

using u16 = unsigned short;

__device__ __forceinline__ float ue4m3_to_f32(u8 c) {
    const u32 e = (u32)(c >> 3);
    const u32 m = (u32)(c & 7u);
    if (e == 0u) return (float)m * (1.0f / 512.0f);
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ float e4m3_to_f32(u8 c) {
    const float v = ue4m3_to_f32((u8)(c & 0x7fu));
    return (c & 0x80u) ? -v : v;
}

__device__ __forceinline__ void e2m1_8_to_h2(u32 w4, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    u32 o0, o1, o2, o3;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}" : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3) : "r"(w4));
    h0 = *reinterpret_cast<__half2*>(&o0);
    h1 = *reinterpret_cast<__half2*>(&o1);
    h2 = *reinterpret_cast<__half2*>(&o2);
    h3 = *reinterpret_cast<__half2*>(&o3);
#else
    static const float kE2[16] = {
        0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
        -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
    };
    const u8 b0 = (u8)(w4 & 0xffu), b1 = (u8)((w4 >> 8) & 0xffu);
    const u8 b2 = (u8)((w4 >> 16) & 0xffu), b3 = (u8)((w4 >> 24) & 0xffu);
    h0 = __floats2half2_rn(kE2[b0 & 15], kE2[b0 >> 4]);
    h1 = __floats2half2_rn(kE2[b1 & 15], kE2[b1 >> 4]);
    h2 = __floats2half2_rn(kE2[b2 & 15], kE2[b2 >> 4]);
    h3 = __floats2half2_rn(kE2[b3 & 15], kE2[b3 >> 4]);
#endif
}

__device__ __forceinline__ float dot8_e2m1_h2(u32 w4, const uint4& xh) {
    const __half2* xp = reinterpret_cast<const __half2*>(&xh);
    __half2 w0, w1, w2, w3;
    e2m1_8_to_h2(w4, w0, w1, w2, w3);
    __half2 p0 = __hmul2(w0, xp[0]);
    __half2 p1 = __hmul2(w1, xp[1]);
    __half2 p2 = __hmul2(w2, xp[2]);
    __half2 p3 = __hmul2(w3, xp[3]);
    return (__low2float(p0) + __high2float(p0)) + (__low2float(p1) + __high2float(p1))
         + (__low2float(p2) + __high2float(p2)) + (__low2float(p3) + __high2float(p3));
}

// single-token nvfp4_planes gemv over 1..3 matrices sharing fp16 input x_h[K].
// grid ceil((n0+n1+n2)/4), block 128 (4 warps, 1 warp per output row).
KERNEL nvfp4_gemv1(const u8* __restrict__ w0, float gs0, int n0,
                   const u8* __restrict__ w1, float gs1, int n1,
                   const u8* __restrict__ w2, float gs2, int n2,
                   const __half* __restrict__ x_h, float* __restrict__ y,
                   int K, int add) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int tot  = n0 + n1 + n2;
    if (row >= tot) return;

    const u8* w;
    float gs;
    int r, n;
    if (row < n0) {
        w = w0; gs = gs0; r = row; n = n0;
    } else if (row < n0 + n1) {
        w = w1; gs = gs1; r = row - n0; n = n1;
    } else {
        w = w2; gs = gs2; r = row - n0 - n1; n = n2;
    }

    const i64 n_kb = (i64)(K >> 6);
    const u8* codes_row = w + (i64)r * (K >> 1);
    const u8* sc_row_base = w + (i64)n * (K >> 1)
                          + ((i64)(r >> 7) * n_kb) * 512
                          + (r & 31) * 16 + ((r & 127) >> 5) * 4;

    float acc = 0.f;
    for (int k = lane * 32; k < K; k += 1024) {
        const uint4 cv = *reinterpret_cast<const uint4*>(codes_row + (k >> 1));
        const int kb = k >> 6;
        const int half_kb = (k >> 5) & 1;
        const u16 sc2 = *reinterpret_cast<const u16*>(sc_row_base + (i64)kb * 512 + half_kb * 2);
        const float sc0 = ue4m3_to_f32((u8)(sc2 & 0xffu));
        const float sc1 = ue4m3_to_f32((u8)(sc2 >> 8));

        const uint4* xp = reinterpret_cast<const uint4*>(x_h + k);
        const float d0 = dot8_e2m1_h2(cv.x, xp[0]) + dot8_e2m1_h2(cv.y, xp[1]);
        const float d1 = dot8_e2m1_h2(cv.z, xp[2]) + dot8_e2m1_h2(cv.w, xp[3]);
        acc = fmaf(sc0, d0, fmaf(sc1, d1, acc));
    }
    acc = warp_sum(acc) * gs;
    if (lane == 0) {
        if (add) y[row] += acc;
        else y[row] = acc;
    }
}

// single-token f8_e4m3 gemv (per-row fp32 scales) from fp16 input x_h[K].
// grid ceil(N/4), block 128.
KERNEL f8_e4m3_gemv1(const u8* __restrict__ w, const float* __restrict__ row_scales,
                     const __half* __restrict__ x_h, float* __restrict__ y,
                     int K, int N, int add) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= N) return;

    const u8* wr = w + (i64)r * K;
    float acc = 0.f;
    for (int k = lane * 16; k < K; k += 512) {
        const uint4 fv = *reinterpret_cast<const uint4*>(wr + k);
        const uint4 x0 = *reinterpret_cast<const uint4*>(x_h + k);
        const uint4 x1 = *reinterpret_cast<const uint4*>(x_h + k + 8);
        const u8* fb = reinterpret_cast<const u8*>(&fv);
        const __half* xh0 = reinterpret_cast<const __half*>(&x0);
        const __half* xh1 = reinterpret_cast<const __half*>(&x1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc = fmaf(e4m3_to_f32(fb[i]), __half2float(xh0[i]), acc);
            acc = fmaf(e4m3_to_f32(fb[i + 8]), __half2float(xh1[i]), acc);
        }
    }
    acc = warp_sum(acc) * row_scales[r];
    if (lane == 0) {
        if (add) y[r] += acc;
        else y[r] = acc;
    }
}

// single-token f16 gemv over 1..2 matrices from fp16 input x_h[K] (e.g. basalt ssm_beta + ssm_alpha).
// grid ceil((n0+n1)/4), block 128.
KERNEL llm_f16_gemv1_h(const __half* __restrict__ w0, int n0,
                       const __half* __restrict__ w1, int n1,
                       const __half* __restrict__ x_h, float* __restrict__ y,
                       int K, int add) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n0 + n1) return;

    const __half* w = (row < n0) ? (w0 + (i64)row * K) : (w1 + (i64)(row - n0) * K);
    float acc = 0.f;
    for (int k = lane * 8; k < K; k += 256) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w + k);
        const uint4 xv = *reinterpret_cast<const uint4*>(x_h + k);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 p = __hmul2(wh[i], xh[i]);
            acc += __low2float(p) + __high2float(p);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (add) y[row] += acc;
        else y[row] = acc;
    }
}

// dequantize nvfp4_planes rows [r0 .. r0 + nrows) into contiguous fp16 [nrows, K].
// 1 thread per 16-weight group: grid ceil(nrows * (K/16) / 128), block 128.
KERNEL nvfp4_deq_h(const u8* __restrict__ w_base, int N_total, int K,
                   int r0, int nrows, float gs, __half* __restrict__ dst) {
    const i64 gpr = (i64)(K >> 4);
    const i64 gi = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= (i64)nrows * gpr) return;

    const i64 lr = gi / gpr;
    const i64 g  = gi % gpr;
    const i64 r  = (i64)r0 + lr;
    const i64 n_kb = (i64)(K >> 6);

    const uint2 cv = *reinterpret_cast<const uint2*>(w_base + r * (K >> 1) + g * 8);
    const u8* sc_plane = w_base + (i64)N_total * (K >> 1);
    const i64 sc_off = ((r >> 7) * n_kb + (g >> 2)) * 512
                     + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3);
    const __half2 sc2 = __float2half2_rn(ue4m3_to_f32(sc_plane[sc_off]) * gs);

    uint4 o0, o1;
    __half2* p0 = reinterpret_cast<__half2*>(&o0);
    __half2* p1 = reinterpret_cast<__half2*>(&o1);
    e2m1_8_to_h2(cv.x, p0[0], p0[1], p0[2], p0[3]);
    e2m1_8_to_h2(cv.y, p1[0], p1[1], p1[2], p1[3]);
    p0[0] = __hmul2(p0[0], sc2); p0[1] = __hmul2(p0[1], sc2);
    p0[2] = __hmul2(p0[2], sc2); p0[3] = __hmul2(p0[3], sc2);
    p1[0] = __hmul2(p1[0], sc2); p1[1] = __hmul2(p1[1], sc2);
    p1[2] = __hmul2(p1[2], sc2); p1[3] = __hmul2(p1[3], sc2);

    uint4* dp = reinterpret_cast<uint4*>(dst + lr * K + g * 16);
    dp[0] = o0;
    dp[1] = o1;
}

// dequantize f8_e4m3 rows [r0 .. r0 + nrows) with per-row fp32 scales into fp16 [nrows, K].
// 1 thread per 8 weights: grid ceil(nrows * (K/8) / 256), block 256.
KERNEL f8_e4m3_deq_h(const u8* __restrict__ w_base, const float* __restrict__ row_scales,
                     int K, int r0, int nrows, __half* __restrict__ dst) {
    const i64 bpr = (i64)(K >> 3);
    const i64 bi = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= (i64)nrows * bpr) return;

    const i64 lr = bi / bpr;
    const i64 b  = bi % bpr;
    const i64 r  = (i64)r0 + lr;
    const float sc = row_scales[r];
    const uint2 fv = *reinterpret_cast<const uint2*>(w_base + r * K + b * 8);
    const u8* fb = reinterpret_cast<const u8*>(&fv);
    uint4 out;
    __half2* op = reinterpret_cast<__half2*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        op[i] = __floats2half2_rn(e4m3_to_f32(fb[2 * i]) * sc, e4m3_to_f32(fb[2 * i + 1]) * sc);
    }
    *reinterpret_cast<uint4*>(dst + lr * K + b * 8) = out;
}

// convert q8_1 activation vector (xq, xd) -> fp16 out_h[n]. grid ceil(n/256), block 256.
KERNEL llm_q8_to_h(const i8* __restrict__ xq, const float* __restrict__ xd, int n, __half* __restrict__ out_h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out_h[i] = __float2half_rn((float)xq[i] * xd[i >> 5]);
}

// ================================================================ tree verification
//
// A speculative pass checks M <= 8 nodes of a token tree at once. Node 0 is the last sampled token;
// node n > 0 has a parent p(n) < n. Parents, depths and accepted paths travel as 4-bit fields of one
// u64 kernel argument. Recurrent and conv states are READ ONLY during the pass: a node's DeltaNet
// state is S0 times its path's decays plus the rank-1 updates of its ancestors, and only scalars
// (k_a.k_n, k_a.q_n) are needed to read it. q35_gdn_commit then applies the accepted path.
typedef unsigned long long u64;
#define NIB(x, i) ((int)(((x) >> ((i) * 4)) & 15ull))

// y[c, row] (+)= W[row, :] . x[c, :] for B columns of q8 activations with per-32 block sums xs.
template <int B>
__device__ __forceinline__ void lq4_gemv_xs(const u8* __restrict__ w0, int n0, const u8* __restrict__ w1, int n1,
                                            const i8* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xs,
                                            float* __restrict__ y, int K, int ldy, int accumulate) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n0 + n1) return;
    const int nblk = K >> 9, kb = K >> 5;
    const i64 rb = (i64)nblk * 272;
    const u8* r = (row < n0) ? (w0 + (i64)row * rb) : (w1 + (i64)(row - n0) * rb);
    const int t16 = lane & 15, p = t16 >> 2, q16 = t16 & 3, h32 = q16 >> 1, l0 = q16 * 16;
    const bool do_min = (q16 & 1) == 0;
    float acc[B];
#pragma unroll
    for (int c = 0; c < B; ++c) acc[c] = 0.f;
    for (int blk = lane >> 4; blk < nblk; blk += 2) {
        const u8* b = r + (i64)blk * 272;
        const uint4 hdr = *reinterpret_cast<const uint4*>(b);
        const uint4 q = *reinterpret_cast<const uint4*>(b + 16 + p * 64 + l0);
        const u8* sc = reinterpret_cast<const u8*>(&hdr) + 4;
        int s0, m0, s1, m1;
        scale_min_k4(2 * p, sc, s0, m0);
        scale_min_k4(2 * p + 1, sc, s1, m1);
        const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
        const float d = __low2float(dd), dmin = __high2float(dd);
        const float ds0 = d * s0, ds1 = d * s1, dm0 = dmin * m0, dm1 = dmin * m1;
        const int a0 = (int)(q.x & 0x0F0F0F0Fu), a1 = (int)(q.y & 0x0F0F0F0Fu), a2 = (int)(q.z & 0x0F0F0F0Fu), a3 = (int)(q.w & 0x0F0F0F0Fu);
        const int b0 = (int)((q.x >> 4) & 0x0F0F0F0Fu), b1 = (int)((q.y >> 4) & 0x0F0F0F0Fu), b2 = (int)((q.z >> 4) & 0x0F0F0F0Fu), b3 = (int)((q.w >> 4) & 0x0F0F0F0Fu);
        const int xo = blk * 512 + p * 128 + l0, bi = blk * 16 + 4 * p + h32;
#pragma unroll
        for (int c = 0; c < B; ++c) {
            const int4 xl = *reinterpret_cast<const int4*>(xq + c * K + xo);
            const int4 xh = *reinterpret_cast<const int4*>(xq + c * K + xo + 64);
            const int sl = __dp4a(a3, xl.w, __dp4a(a2, xl.z, __dp4a(a1, xl.y, __dp4a(a0, xl.x, 0))));
            const int sh = __dp4a(b3, xh.w, __dp4a(b2, xh.z, __dp4a(b1, xh.y, __dp4a(b0, xh.x, 0))));
            const int i = c * kb + bi;
            acc[c] += xd[i] * ds0 * (float)sl + xd[i + 2] * ds1 * (float)sh;
            if (do_min) acc[c] -= dm0 * xs[i] + dm1 * xs[i + 2];
        }
    }
#pragma unroll
    for (int c = 0; c < B; ++c) {
        const float v = warp_sum(acc[c]);
        if (lane == 0) {
            float* o = y + (i64)c * ldy + row;
            *o = accumulate ? *o + v : v;
        }
    }
}
#define XS_ARGS const u8* __restrict__ w0, int n0, const u8* __restrict__ w1, int n1, const i8* __restrict__ xq, \
    const float* __restrict__ xd, const float* __restrict__ xs, float* __restrict__ y, int K, int ldy, int accumulate
#define XS_PASS w0, n0, w1, n1, xq, xd, xs, y, K, ldy, accumulate
KERNEL llmrq_gemv_xs1(XS_ARGS) { lq4_gemv_xs<1>(XS_PASS); }

// 16 rows x 8 columns x 32 weights per instruction: exactly one activation-scale group of a tree pass.
__device__ __forceinline__ void mma_u8s8(int* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}

// Up to 8 columns of y[c, row] (+)= W[row, :] . x[c, :] with int8 tensor cores straight on packed LQ4_64:
// no dequantized copy. A dot product does not care about the order of its
// terms, so each lane keeps the 8 contiguous bytes it loads as two fragment words, for W and x alike.
// grid ceil(rows/32), block 128 = 2 groups of 16 rows x 2 halves of K. xq/xd/xs hold 8 columns.
KERNEL llmrq_gemm8_lq4(const u8* __restrict__ w0, int n0, const u8* __restrict__ w1, int n1, const i8* __restrict__ xq,
                       const float* __restrict__ xd, const float* __restrict__ xs, float* __restrict__ y,
                       int K, int ldy, int accumulate, int M) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3, g = lane >> 2;
    const int rows = n0 + n1, nblk = K >> 9, kb = K >> 5;
    const int ra = (blockIdx.x * 2 + (warp >> 1)) * 16 + g, rb = ra + 8;
    const i64 bytes = (i64)nblk * 272;
    auto rowp = [&](int r) -> const u8* {
        if (r >= rows) r = rows - 1;
        return r < n0 ? w0 + (i64)r * bytes : w1 + (i64)(r - n0) * bytes;
    };
    const u8 *pa = rowp(ra), *pb = rowp(rb);
    const float *d0 = xd + 2 * q * kb, *d1 = d0 + kb, *s0 = xs + 2 * q * kb, *s1 = s0 + kb;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    // double-buffered staging: the next super-block of all 16 rows streams in (fully coalesced) while
    // this one is multiplied
    __shared__ u64 buf[4][2][16][32];
    auto stage = [&](int b, int blk) {
        if (blk < nblk) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = i * 2 + (lane >> 4), at = lane & 15;
                cp_async16(&buf[warp][b][rr][at * 2], rowp(ra - g + rr) + (i64)blk * 272 + 16 + at * 16, 16);
            }
        }
        cp_commit();
    };
    stage(0, warp & 1);
    int cur = 0;
    for (int blk = warp & 1; blk < nblk; blk += 2, cur ^= 1) {
        stage(cur ^ 1, blk + 2);
        cp_wait1();
        __syncwarp();
        const u8 *ba = pa + (i64)blk * 272, *bb = pb + (i64)blk * 272;
        const uint4 ha = *reinterpret_cast<const uint4*>(ba), hb = *reinterpret_cast<const uint4*>(bb);
        const __half2 da = *reinterpret_cast<const __half2*>(&ha.x), db = *reinterpret_cast<const __half2*>(&hb.x);
        const float fa = __low2float(da), ma = __high2float(da), fb = __low2float(db), mb = __high2float(db);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            int sa0, oa0, sa1, oa1, sb0, ob0, sb1, ob1;
            scale_min_k4(2 * p, reinterpret_cast<const u8*>(&ha) + 4, sa0, oa0);
            scale_min_k4(2 * p + 1, reinterpret_cast<const u8*>(&ha) + 4, sa1, oa1);
            scale_min_k4(2 * p, reinterpret_cast<const u8*>(&hb) + 4, sb0, ob0);
            scale_min_k4(2 * p + 1, reinterpret_cast<const u8*>(&hb) + 4, sb1, ob1);
            const float a0 = fa * sa0, a1 = fa * sa1, b0 = fb * sb0, b1 = fb * sb1;
            const float na0 = ma * oa0, na1 = ma * oa1, nb0 = mb * ob0, nb1 = mb * ob1;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int xo = g * K + blk * 512 + p * 128 + h * 32 + q * 8;
                const uint2 wa = *reinterpret_cast<const uint2*>(&buf[warp][cur][g][(p * 2 + h) * 4 + q]);
                const uint2 wb = *reinterpret_cast<const uint2*>(&buf[warp][cur][g + 8][(p * 2 + h) * 4 + q]);
                const uint2 xl = *reinterpret_cast<const uint2*>(xq + xo), xh = *reinterpret_cast<const uint2*>(xq + xo + 64);
                int l[4], u[4];
                const u32 k = 0x0F0F0F0Fu;
                mma_u8s8(l, wa.x & k, wb.x & k, wa.y & k, wb.y & k, xl.x, xl.y);
                mma_u8s8(u, (wa.x >> 4) & k, (wb.x >> 4) & k, (wa.y >> 4) & k, (wb.y >> 4) & k, xh.x, xh.y);
                const int bi = blk * 16 + 4 * p + h;
                const float d0l = d0[bi], d0h = d0[bi + 2], d1l = d1[bi], d1h = d1[bi + 2];
                const float s0l = s0[bi], s0h = s0[bi + 2], s1l = s1[bi], s1h = s1[bi + 2];
                acc[0] += a0 * d0l * (float)l[0] + a1 * d0h * (float)u[0] - (na0 * s0l + na1 * s0h);
                acc[1] += a0 * d1l * (float)l[1] + a1 * d1h * (float)u[1] - (na0 * s1l + na1 * s1h);
                acc[2] += b0 * d0l * (float)l[2] + b1 * d0h * (float)u[2] - (nb0 * s0l + nb1 * s0h);
                acc[3] += b0 * d1l * (float)l[3] + b1 * d1h * (float)u[3] - (nb0 * s1l + nb1 * s1h);
            }
        }
    }
    __shared__ float sm[4][32][4]; // K halves are summed here
#pragma unroll
    for (int i = 0; i < 4; ++i) sm[warp][lane][i] = acc[i];
    __syncthreads();
    if ((warp & 1) == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = 2 * q + (i & 1), r = i < 2 ? ra : rb;
            if (c < M && r < rows) {
                float* o = y + (i64)c * ldy + r;
                const float v = acc[i] + sm[warp + 1][lane][i];
                *o = accumulate ? *o + v : v;
            }
        }
    }
}

// h[m, :] = silu(gate) * up and its rms. grid (M, 1, 1), block 1024.
KERNEL llmrq_silu_rms_b(const float* gu, int F, float* h_buf, float* d_rms, int* d_cnt) {
    const int m = blockIdx.x;
    const float* g = gu + (i64)m * 2 * F;
    float ss = 0.f;
    for (int i = threadIdx.x; i < F; i += blockDim.x) {
        const float v = silu(g[i]) * g[F + i];
        h_buf[(i64)m * F + i] = v;
        ss += v * v;
    }
    const float rms = sqrtf(block_sum(ss) / (float)F);
    if (threadIdx.x == 0) {
        d_rms[m] = rms;
        if (m == 0) *d_cnt = 0;
    }
}

// Union of the M nodes' active neurons; a value below its own node's threshold is stored as 0, so
// every node sees exactly the neurons single-token decode would give it. grid ceil(F/256), block 256.
KERNEL llmrq_compact_b(const float* h_buf, int F, int M, const float* d_rms, float thresh_mul,
                       int* act_idx, float* act_val, int* d_cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const bool ok = i < F;
    float v[16];
    bool keep = false;
    for (int m = 0; m < M; ++m) {
        float x = ok ? h_buf[(i64)m * F + i] : 0.f;
        const bool on = ok && (thresh_mul <= 0.f ? (x != 0.f) : (fabsf(x) >= d_rms[m] * thresh_mul));
        v[m] = on ? x : 0.f;
        keep |= on;
    }
    const u32 mask = __ballot_sync(0xffffffff, keep);
    const int pop = __popc(mask);
    int base = 0;
    if (lane == 0 && pop > 0) base = atomicAdd(d_cnt, pop);
    base = __shfl_sync(0xffffffff, base, 0);
    if (keep) {
        const int at = base + __popc(mask & ((1u << lane) - 1u));
        act_idx[at] = i;
        for (int m = 0; m < M; ++m) act_val[(i64)at * M + m] = v[m];
    }
}

// Sparse LQ4_64T down-projection for up to 8 nodes with fp16 tensor cores: 16 active neurons x 16 output
// columns x 8 nodes per instruction. Output columns are scattered anyway, so each 4-byte weight word a lane
// loads feeds 8 different tiles (4 bytes x 2 nibbles). The nibble -> fp16 conversion is one fused
// multiply-add: (1024 + q) * ds - 1024 * ds. grid (D/512, splits, 1), block 128 = 4 x 128 columns.
KERNEL llmrq_down_sparse_mma(const u8* __restrict__ wT, const int* __restrict__ act_idx, const float* __restrict__ act_val,
                             const int* __restrict__ d_cnt, int D, int M, float* __restrict__ x_out) {
    const int n_act = *d_cnt;
    const int start = (int)(((i64)n_act * blockIdx.y) / gridDim.y);
    const int end = (int)(((i64)n_act * (blockIdx.y + 1)) / gridDim.y);
    if (start >= end) return;
    const int p = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3, r = lane >> 2;
    const i64 rb = (i64)(D / 512) * 272, blk_off = (i64)blockIdx.x * 272;
    float acc[8][4], bias[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    for (int a0 = start; a0 < end; a0 += 16) {
        u32 wa[4], wb[4];
        float dl[4], dh[4], hv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int a = a0 + 2 * q + (i & 1) + (i >> 1) * 8;
            wa[i] = wb[i] = 0;
            dl[i] = dh[i] = hv[i] = 0.f;
            if (a < end) {
                const u8* b = wT + (i64)act_idx[a] * rb + blk_off;
                const uint4 hdr = *reinterpret_cast<const uint4*>(b);
                const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
                const float d = __low2float(dd), dmin = __high2float(dd);
                int s0, m0, s1, m1;
                scale_min_k4(2 * p, reinterpret_cast<const u8*>(&hdr) + 4, s0, m0);
                scale_min_k4(2 * p + 1, reinterpret_cast<const u8*>(&hdr) + 4, s1, m1);
                dl[i] = d * (float)s0;
                dh[i] = d * (float)s1;
                wa[i] = *reinterpret_cast<const u32*>(b + 16 + p * 64 + r * 4);
                wb[i] = *reinterpret_cast<const u32*>(b + 16 + p * 64 + 32 + r * 4);
                if (r < M) hv[i] = act_val[(i64)a * M + r];
                bias[0] -= hv[i] * dmin * (float)m0;
                bias[1] -= hv[i] * dmin * (float)m1;
            }
        }
        const u32 b0 = pack_h(hv[0], hv[1]), b1 = pack_h(hv[2], hv[3]);
        const __half2 sl0 = __floats2half2_rn(dl[0], dl[1]), sl1 = __floats2half2_rn(dl[2], dl[3]);
        const __half2 sh0 = __floats2half2_rn(dh[0], dh[1]), sh1 = __floats2half2_rn(dh[2], dh[3]);
        const __half2 k = __floats2half2_rn(-1024.f, -1024.f);
        const __half2 ol0 = __hmul2(sl0, k), ol1 = __hmul2(sl1, k), oh0 = __hmul2(sh0, k), oh1 = __hmul2(sh1, k);
        auto cv = [](u32 x, u32 y, int sft, __half2 sc, __half2 off) -> u32 {
            const u32 bits = 0x64006400u | ((x >> sft) & 15u) | (((y >> sft) & 15u) << 16);
            const __half2 v = __hfma2(*reinterpret_cast<const __half2*>(&bits), sc, off);
            return *reinterpret_cast<const u32*>(&v);
        };
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int sft = (i & 3) * 8 + (i >> 2) * 4;
            const __half2 s0 = i < 4 ? sl0 : sh0, s1 = i < 4 ? sl1 : sh1, o0 = i < 4 ? ol0 : oh0, o1 = i < 4 ? ol1 : oh1;
            const u32 A[4] = {cv(wa[0], wa[1], sft, s0, o0), cv(wb[0], wb[1], sft, s0, o0),
                              cv(wa[2], wa[3], sft, s1, o1), cv(wb[2], wb[3], sft, s1, o1)};
            mma_h(acc[i], A, b0, b1);
        }
    }
    // node r's bias over this warp's neurons is spread over the 4 lanes of group r
    __shared__ float bs[4][8][2][4];
    bs[p][r][0][q] = bias[0];
    bs[p][r][1][q] = bias[1];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = 2 * q + (j & 1);
        if (c >= M) continue;
        float* xo = x_out + (i64)c * D + blockIdx.x * 512 + p * 128 + r * 4 + (j >> 1) * 32;
        const float bl = bs[p][c][0][0] + bs[p][c][0][1] + bs[p][c][0][2] + bs[p][c][0][3];
        const float bh = bs[p][c][1][0] + bs[p][c][1][1] + bs[p][c][1][2] + bs[p][c][1][3];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            atomicAdd(xo + i, acc[i][j] + bl);
            atomicAdd(xo + 64 + i, acc[4 + i][j] + bh);
        }
    }
}

// Per-32 block sums xs = xd * sum(xq) of q8 activations. grid ceil(n/256), block 256, n % 32 == 0.
KERNEL llmrq_xs(const i8* xq, const float* xd, int n, float* xs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    int s = i < n ? (int)xq[i] : 0;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if (i < n && (i & 31) == 0) xs[i >> 5] = xd[i >> 5] * (float)s;
}

// Causal conv4 along each node's own path. Saves the raw inputs for the commit. grid ceil(C/256), block 256.
KERNEL q35_gdn_conv_tree(const float* __restrict__ proj, int proj_stride, const float* __restrict__ state,
                         const float* __restrict__ w, int C, u64 par, int M, float* __restrict__ out, float* __restrict__ raw) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float* wc = w + (i64)c * 4;
    for (int m = 0; m < M; ++m) {
        const float x = proj[(i64)m * proj_stride + c];
        float acc = wc[3] * x;
        int a = m, s = 2;
        for (int i = 2; i >= 0; --i) {
            float h;
            if (a > 0) {
                a = NIB(par, a);
                h = proj[(i64)a * proj_stride + c];
            } else {
                h = state[(i64)s * C + c];
                --s;
            }
            acc += wc[i] * h;
        }
        raw[(i64)m * C + c] = x;
        out[(i64)m * C + c] = silu(acc);
    }
}

// Gated DeltaNet outputs of M tree nodes against a read-only state. grid (nv, 4, 1), block 256.
// Row j of head h, node n with path 0..n: S_n = D_n S0 + sum_a cf[a][n] delta_a k_a.
KERNEL q35_gdn_tree(const float* __restrict__ qkv, const float* __restrict__ ba, const float* __restrict__ dt_bias,
                    const float* __restrict__ ssm_a, const float* __restrict__ state, float* __restrict__ out,
                    float* __restrict__ sv_k, float* __restrict__ sv_d, float* __restrict__ sv_dec,
                    u64 par, int nk, int nv, int S, int M, float eps) {
    const int h = blockIdx.x, sp = blockIdx.y, kh = h % nk, t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31, j0 = sp * 32;
    const int conv_ch = (2 * nk + nv) * S;
    __shared__ float sq[8][128], sk[8][128], gk[8][8], gq[8][8], cf[8][8], dn[8], bt[8];
    for (int m = 0; m < M; ++m) {
        const float* qm = qkv + (i64)m * conv_ch;
        const float qv = (t < S) ? qm[kh * S + t] : 0.f;
        const float kv = (t < S) ? qm[nk * S + kh * S + t] : 0.f;
        const float qs = block_sum(qv * qv);
        const float ks = block_sum(kv * kv);
        if (t < S) {
            sq[m][t] = qv * rsqrtf(qs + eps);
            const float k = kv * rsqrtf(ks + eps);
            sk[m][t] = k;
            if (sp == 0 && h < nk) sv_k[((i64)m * nk + h) * S + t] = k;
        }
    }
    __syncthreads();
    if (t < 64) {
        const int a = t >> 3, n = t & 7;
        float x = 0.f, y = 0.f;
        if (a <= n && n < M) {
            for (int i = 0; i < S; ++i) {
                x = fmaf(sk[a][i], sk[n][i], x);
                y = fmaf(sk[a][i], sq[n][i], y);
            }
        }
        gk[a][n] = x;
        gq[a][n] = y;
    }
    if (t == 64) {
        for (int n = 0; n < M; ++n) {
            const float* bm = ba + (i64)n * (2 * nv);
            const float dec = __expf(softplus(bm[nv + h] + dt_bias[h]) * ssm_a[h]);
            bt[n] = sigm(bm[h]);
            if (sp == 0) sv_dec[(i64)n * nv + h] = dec;
            dn[n] = dec;
            cf[n][n] = 1.f;
            if (n > 0) {
                const int p = NIB(par, n);
                dn[n] = dn[p] * dec;
                for (int a = p;; a = NIB(par, a)) {
                    cf[a][n] = cf[a][p] * dec;
                    if (a == 0) break;
                }
            }
        }
    }
    __syncthreads();
    const float scale = rsqrtf((float)S);
    const float* st = state + (i64)h * S * S;
    for (int r = 0; r < 4; ++r) {
        const int j = j0 + warp + r * 8;
        float s[4], del[8];
#pragma unroll
        for (int u = 0; u < 4; ++u) s[u] = st[(i64)j * S + lane + 32 * u];
        for (int n = 0; n < M; ++n) {
            float dk = 0.f, o = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                dk = fmaf(s[u], sk[n][lane + 32 * u], dk);
                o = fmaf(s[u], sq[n][lane + 32 * u], o);
            }
            dk = warp_sum(dk) * dn[n];
            o = warp_sum(o) * dn[n];
            if (lane == 0) {
                for (int a = n; a != 0;) {
                    a = NIB(par, a);
                    const float e = cf[a][n] * del[a];
                    dk = fmaf(e, gk[a][n], dk);
                    o = fmaf(e, gq[a][n], o);
                }
                const i64 at = ((i64)n * nv + h) * S + j;
                del[n] = (qkv[(i64)n * conv_ch + (2 * nk + h) * S + j] - dk) * bt[n];
                sv_d[at] = del[n];
                out[at] = fmaf(del[n], gq[n][n], o) * scale;
            }
        }
    }
}

// Apply the accepted path (r nodes) to the recurrent state, in order. grid (nv, 2, 1), block 256.
KERNEL q35_gdn_commit(float* __restrict__ state, const float* __restrict__ sv_k, const float* __restrict__ sv_d,
                      const float* __restrict__ sv_dec, u64 path, int r, int nk, int nv, int S) {
    const int h = blockIdx.x, kh = h % nk, t = threadIdx.x, jb = blockIdx.y * 64;
    __shared__ float k[8][128], d[8][128];
    float dec[8];
    for (int i = 0; i < r; ++i) {
        const int n = NIB(path, i);
        dec[i] = sv_dec[(i64)n * nv + h];
        if (t < S) {
            k[i][t] = sv_k[((i64)n * nk + kh) * S + t];
            d[i][t] = sv_d[((i64)n * nv + h) * S + t];
        }
    }
    __syncthreads();
    float* st = state + ((i64)h * S + jb) * S;
    const int col = t & 127;
    for (int j = t >> 7; j < 64; j += 2) {
        float s = st[(i64)j * S + col];
        for (int i = 0; i < r; ++i) s = fmaf(k[i][col], d[i][jb + j], s * dec[i]);
        st[(i64)j * S + col] = s;
    }
}

// Conv4 state after the accepted path. grid ceil(C/256), block 256.
KERNEL q35_gdn_conv_commit(float* __restrict__ state, const float* __restrict__ raw, int C, u64 path, int r) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int i = 0; i < 3; ++i) {
        const int k = r - 3 + i;
        v[i] = k >= 0 ? raw[(i64)NIB(path, k) * C + c] : state[(i64)(3 + k) * C + c];
    }
    for (int i = 0; i < 3; ++i) state[(i64)i * C + c] = v[i];
}

// Split-K attention of M tree nodes. Every cached K/V is read once for all nodes. Keys: the committed
// prefix 0..pos0, then (last split) the M tree slots, masked to each node's own path.
// grid (nh, nsplit, 1), block 256. Same partials as q35_attn_dec_split_d.
KERNEL q35_attn_tree_split(const float* __restrict__ q, int kv_q8, const __half* kc, const __half* vc,
                           const i8* kq, const __half* ks, const i8* vq, const __half* vs,
                           int pos0, u64 par, int M, int nkv, int hd, int group, float scale,
                           float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
    const int h = blockIdx.x, sp = blockIdx.y, nsp = gridDim.y, nh = gridDim.x, t = threadIdx.x;
    const int start = (int)(((i64)pos0 * sp) / nsp), len = (int)(((i64)pos0 * (sp + 1)) / nsp) - start;
    const int cnt_all = len + (sp == nsp - 1 ? M : 0);
    const int kh = h / group, warp = t >> 5, lane = t & 31;
    __shared__ float qs[8][256], st[8][8], mx[8], ls[8], rs[8];
    __shared__ u32 anc[8];
    if (t < M) {
        mx[t] = NEG_INF;
        ls[t] = 0.f;
        u32 b = 1u << t;
        for (int a = t; a != 0;) {
            a = NIB(par, a);
            b |= 1u << a;
        }
        anc[t] = b;
    }
    float acc[8];
    for (int m = 0; m < M; ++m) {
        acc[m] = 0.f;
        qs[m][t] = q[((i64)m * nh + h) * hd + t] * scale;
    }
    __syncthreads();
    for (int i0 = 0; i0 < cnt_all; i0 += 8) {
        const int i = i0 + warp, cnt = min(cnt_all - i0, 8);
        float kv[8];
        if (i < cnt_all) {
            const i64 base = ((i64)(start + i) * nkv + kh) * hd; // tree slots follow the prefix directly
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int x = g * 32 + lane;
                if (kv_q8 == 1) kv[g] = __half2float(ks[(base >> 5) + g]) * (float)kq[base + x];
                else if (kv_q8 == 2) kv[g] = __half2float(ks[(base >> 5) + g]) * (float)(((reinterpret_cast<const u8*>(kq)[(base + x) >> 1] >> ((lane & 1) * 4)) & 15) - 8);
                else kv[g] = __half2float(kc[base + x]);
            }
            for (int m = 0; m < M; ++m) {
                float s = 0.f;
#pragma unroll
                for (int g = 0; g < 8; ++g) s = fmaf(kv[g], qs[m][g * 32 + lane], s);
                s = warp_sum(s);
                if (lane == 0) st[warp][m] = (i < len || ((anc[m] >> (i - len)) & 1u)) ? s : NEG_INF;
            }
        }
        __syncthreads();
        if (t < M) {
            float v = mx[t];
            for (int u = 0; u < cnt; ++u) v = fmaxf(v, st[u][t]);
            const float r = (mx[t] == NEG_INF) ? 0.f : __expf(mx[t] - v);
            float l = ls[t] * r;
            for (int u = 0; u < cnt; ++u) {
                const float w = (st[u][t] == NEG_INF) ? 0.f : __expf(st[u][t] - v);
                st[u][t] = w;
                l += w;
            }
            rs[t] = r;
            ls[t] = l;
            mx[t] = v;
        }
        __syncthreads();
        for (int m = 0; m < M; ++m) acc[m] *= rs[m];
        for (int u = 0; u < cnt; ++u) {
            const i64 b = ((i64)(start + i0 + u) * nkv + kh) * hd + t;
            const float vv = (kv_q8 == 1) ? (__half2float(vs[b >> 5]) * (float)vq[b])
                : (kv_q8 == 2) ? (__half2float(vs[b >> 5]) * (float)(((reinterpret_cast<const u8*>(vq)[b >> 1] >> ((t & 1) * 4)) & 15) - 8))
                : __half2float(vc[b]);
            for (int m = 0; m < M; ++m) acc[m] = fmaf(st[u][m], vv, acc[m]);
        }
        __syncthreads();
    }
    for (int m = 0; m < M; ++m) {
        const int idx = (m * nh + h) * nsp + sp;
        if (t == 0) {
            part_m[idx] = mx[m];
            part_l[idx] = ls[m];
        }
        part_o[(i64)idx * hd + t] = acc[m];
    }
}

// Merge of the partials + output gate -> q8 (or fp16 when out_h is set). grid (nh, M, 1), block hd.
KERNEL q35_attn_tree_merge(const float* __restrict__ part_m, const float* __restrict__ part_l, const float* __restrict__ part_o,
                           int nsp, int hd, const float* __restrict__ qf, i8* xq, float* xd, __half* out_h) {
    const int nh = gridDim.x, h = blockIdx.x, m = blockIdx.y, t = threadIdx.x, b = (m * nh + h) * nsp;
    float mx = NEG_INF, lsum = 0.f, acc = 0.f;
    for (int s = 0; s < nsp; ++s)
        if (part_l[b + s] > 0.f) mx = fmaxf(mx, part_m[b + s]);
    for (int s = 0; s < nsp; ++s) {
        if (part_l[b + s] > 0.f) {
            const float w = __expf(part_m[b + s] - mx);
            lsum += part_l[b + s] * w;
            acc = fmaf(part_o[(i64)(b + s) * hd + t], w, acc);
        }
    }
    const i64 at = ((i64)m * nh + h) * hd + t;
    const float o = (acc / lsum) * sigm(qf[((i64)m * nh + h) * 2 * hd + hd + t]);
    if (out_h) out_h[at] = __float2half(o);
    else q8_put(o, true, at, xq, xd);
}

// Top 8 (id, probability) of M logit rows in one read of each row: every thread keeps its own sorted 8
// and an online softmax sum, then warps and the block merge them. Ties go to the lower id, as in
// llm_argmax. out[m] = 8 ids then 8 floats. grid (M, 1, 1), block 1024.
__device__ __forceinline__ void top8_pop(float* v, u32* id, float& bv, u32& bi) {
    bv = v[0];
    bi = id[0];
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, bv, o);
        const u32 oi = __shfl_xor_sync(0xffffffff, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (id[0] == bi && v[0] == bv) {
#pragma unroll
        for (int j = 0; j < 7; ++j) { v[j] = v[j + 1]; id[j] = id[j + 1]; }
        v[7] = NEG_INF;
        id[7] = 0xffffffffu;
    }
}
KERNEL llm_top8(const float* __restrict__ logits, int n, int stride, u32* __restrict__ out) {
    const float* row = logits + (i64)blockIdx.x * stride;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v[8], lm = NEG_INF, ls = 0.f;
    u32 id[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = NEG_INF; id[j] = 0xffffffffu; }
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float x = row[i];
        if (x > lm) { ls = ls * __expf(lm - x) + 1.f; lm = x; } else ls += __expf(x - lm);
        if (x > v[7]) {
            v[7] = x;
            id[7] = (u32)i;
#pragma unroll
            for (int j = 7; j > 0; --j)
                if (v[j] > v[j - 1]) {
                    const float tv = v[j]; v[j] = v[j - 1]; v[j - 1] = tv;
                    const u32 ti = id[j]; id[j] = id[j - 1]; id[j - 1] = ti;
                }
        }
    }
    __shared__ float cv[32 * 8], sm[32], ss[32];
    __shared__ u32 ci[32 * 8];
    for (int r = 0; r < 8; ++r) {
        float bv;
        u32 bi;
        top8_pop(v, id, bv, bi);
        if (lane == 0) { cv[warp * 8 + r] = bv; ci[warp * 8 + r] = bi; }
    }
    // softmax partials: combine (max, sum) pairs
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffff, lm, o), os = __shfl_xor_sync(0xffffffff, ls, o);
        const float m = fmaxf(lm, om);
        ls = (lm == NEG_INF ? 0.f : ls * __expf(lm - m)) + (om == NEG_INF ? 0.f : os * __expf(om - m));
        lm = m;
    }
    if (lane == 0) { sm[warp] = lm; ss[warp] = ls; }
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x >> 5;
#pragma unroll
        for (int j = 0; j < 8; ++j) { v[j] = NEG_INF; id[j] = 0xffffffffu; }
        // each lane takes a warp's sorted 8 (warps beyond nw stay empty)
        if (lane < nw)
#pragma unroll
            for (int j = 0; j < 8; ++j) { v[j] = cv[lane * 8 + j]; id[j] = ci[lane * 8 + j]; }
        float m = lane < nw ? sm[lane] : NEG_INF, s = lane < nw ? ss[lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) {
            const float om = __shfl_xor_sync(0xffffffff, m, o), os = __shfl_xor_sync(0xffffffff, s, o);
            const float mm = fmaxf(m, om);
            s = (m == NEG_INF ? 0.f : s * __expf(m - mm)) + (om == NEG_INF ? 0.f : os * __expf(om - mm));
            m = mm;
        }
        u32* o = out + blockIdx.x * 16;
        for (int r = 0; r < 8; ++r) {
            float bv;
            u32 bi;
            top8_pop(v, id, bv, bi);
            if (lane == 0) {
                o[r] = bi;
                reinterpret_cast<float*>(o)[8 + r] = __expf(bv - m) / s;
            }
        }
    }
}

// ================================================================ DFlash-2 draft model kernels

// Grouped 2-tap dynamic causal convolution within a draft block of B tokens.
// side=0 (prepare): reads fp16 xh[B, D], writes fp16 out_h[B, D].
// side=1 (finish):  reads fp32 xf[B, D], adds to residual res[B, D].
// dk: fp32 [B, 2, 2, G] (stride 4*G per token); base: fp32 [2, 2, D].
KERNEL df2_dyn_conv(const __half* __restrict__ xh, const float* __restrict__ xf,
                    const float* __restrict__ dk, const float* __restrict__ base,
                    __half* __restrict__ out_h, float* __restrict__ res,
                    int B, int D, int group_size, int side) {
    const i64 idx = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (i64)B * D) return;
    const int t = (int)(idx / D);
    const int c = (int)(idx % D);
    const int G = D / group_size;
    const int g = c / group_size;
    const float* bp0 = base + (i64)(side * 2) * D;
    const float* bp1 = base + (i64)(side * 2 + 1) * D;
    const float* dkt = dk + (i64)t * (4 * G) + (side * 2) * G;
    const float w0 = bp0[c] + dkt[g];
    const float w1 = bp1[c] + dkt[G + g];
    const float x0 = xf ? xf[idx] : __half2float(xh[idx]);
    const float x1 = (t > 0) ? (xf ? xf[idx - D] : __half2float(xh[idx - D])) : 0.f;
    const float y = w0 * x0 + w1 * x1;
    if (res) res[idx] += y;
    else out_h[idx] = __float2half_rn(y);
}

// Context K QK-RMSNorm + NEOX RoPE + FP16 ring-buffer write for M context tokens at pos0..pos0+M.
// kh/vh: fp16 [M, Hk*D], kw: fp32 [D], kc/vc: fp16 [ring, Hk*D]. grid (M, Hk, 1), block D (128).
KERNEL df2_rope_ctx_kv(const __half* __restrict__ kh, const __half* __restrict__ vh,
                       const float* __restrict__ kw, const float* __restrict__ inv_freq,
                       __half* __restrict__ kc, __half* __restrict__ vc,
                       int M, int Hk, int D, int pos0, int ring, float eps) {
    const int m = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const i64 src = ((i64)m * Hk + h) * D + t;
    const float kv = __half2float(kh[src]);
    const float r = rsqrtf(block_sum(kv * kv) / (float)D + eps);
    __shared__ float sh[128];
    sh[t] = kv * r * kw[t];
    __syncthreads();
    const int half = D >> 1;
    const int pos = pos0 + m;
    const int fi = (t < half) ? t : (t - half);
    float sn, cs;
    __sincosf((float)pos * inv_freq[fi], &sn, &cs);
    const float rot = (t < half) ? (sh[t] * cs - sh[t + half] * sn) : (sh[t - half] * sn + sh[t] * cs);
    const int slot = pos % ring;
    const i64 dst = ((i64)slot * Hk + h) * D + t;
    kc[dst] = __float2half_rn(rot);
    vc[dst] = vh[src];
}

// In-place NEOX RoPE on block Q and K heads inside contiguous qkv [B, qd + 2*kvd] fp16.
// dmeta[0] = pos0 (device pointer so DFlash-2 propose is CUDA-graph capturable).
// grid (B, H + Hk, 1), block D/2 (64).
KERNEL df2_rope_blk_qk(__half* __restrict__ qkv, const float* __restrict__ inv_freq,
                       int H, int Hk, int D, const int* __restrict__ dmeta) {
    const int pos0 = dmeta[0];
    const int m = blockIdx.x, head = blockIdx.y, t = threadIdx.x;
    const int half = D >> 1;
    const int stride = (H + 2 * Hk) * D;
    const i64 base = (i64)m * stride + (i64)head * D;
    const float a = __half2float(qkv[base + t]);
    const float b = __half2float(qkv[base + t + half]);
    float sn, cs;
    __sincosf((float)(pos0 + m) * inv_freq[t], &sn, &cs);
    qkv[base + t]        = __float2half_rn(a * cs - b * sn);
    qkv[base + t + half] = __float2half_rn(a * sn + b * cs);
}

// Non-causal KV-injected attention for a B-token draft block attending over [ctx_ring ; blk_kv].
// dmeta[1] = ctx_start, dmeta[2] = ctx_len (device pointer for CUDA-graph capture).
// qkv: fp16 [B, (H + 2*Hk)*D], kc/vc: fp16 [ring, Hk*D], out_h: fp16 [B, H*D].
// grid (H, B, 1), block 128 (4 warps, 1 thread per head dim).
KERNEL df2_attn_blk(const __half* __restrict__ qkv, const __half* __restrict__ kc, const __half* __restrict__ vc,
                    __half* __restrict__ out_h, int B, int H, int Hk, int D,
                    const int* __restrict__ dmeta, int ring, float scale) {
    const int ctx_start = dmeta[1], ctx_len = dmeta[2];
    const int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const int kh = h / (H / Hk);
    const int qkv_stride = (H + 2 * Hk) * D;
    const int kvd = Hk * D;
    const int warp = t >> 5, lane = t & 31, nw = 4;
    __shared__ float qs[128];
    __shared__ float st[4];
    qs[t] = __half2float(qkv[(i64)b * qkv_stride + (i64)h * D + t]) * scale;
    __syncthreads();

    const int total = ctx_len + B;
    int slot_base = ctx_start % ring;
    float mx = NEG_INF, lsum = 0.f, acc = 0.f;
    for (int p0 = 0; p0 < total; p0 += nw) {
        const int p = p0 + warp;
        float sc = NEG_INF;
        if (p < total) {
            const __half* kr;
            if (p < ctx_len) {
                int slot = slot_base + warp;
                if (slot >= ring) slot -= ring;
                kr = kc + (i64)slot * kvd + (i64)kh * D;
            } else {
                const int bi = p - ctx_len;
                kr = qkv + (i64)bi * qkv_stride + (i64)(H + kh) * D;
            }
            float d = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int i = lane + u * 32;
                d = fmaf(__half2float(kr[i]), qs[i], d);
            }
            sc = warp_sum(d);
        }
        if (lane == 0) st[warp] = sc;
        __syncthreads();
        const int cnt = min(nw, total - p0);
        float tmx = mx;
        for (int u = 0; u < cnt; ++u) tmx = fmaxf(tmx, st[u]);
        const float rescale = (mx == NEG_INF) ? 0.f : __expf(mx - tmx);
        lsum *= rescale;
        acc *= rescale;
        mx = tmx;
        int vslot = slot_base;
        for (int u = 0; u < cnt; ++u) {
            const float w = __expf(st[u] - mx);
            lsum += w;
            const int pu = p0 + u;
            float vv;
            if (pu < ctx_len) {
                vv = __half2float(vc[(i64)vslot * kvd + (i64)kh * D + t]);
                if (++vslot == ring) vslot = 0;
            } else {
                const int bi = pu - ctx_len;
                vv = __half2float(qkv[(i64)bi * qkv_stride + (i64)(H + Hk + kh) * D + t]);
            }
            acc = fmaf(w, vv, acc);
        }
        slot_base += nw;
        if (slot_base >= ring) slot_base -= ring;
        __syncthreads();
    }
    out_h[((i64)b * H + h) * D + t] = __float2half_rn(acc / lsum);
}

// Top-16 (id, raw_logit) of M logit rows in one read. out[m] = 16 u32 ids then 16 f32 logits.
// grid (M, 1, 1), block 512 (16 warps).
__device__ __forceinline__ void top16_pop(float* v, u32* id, float& bv, u32& bi) {
    bv = v[0];
    bi = id[0];
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, bv, o);
        const u32 oi = __shfl_xor_sync(0xffffffff, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (id[0] == bi && v[0] == bv) {
#pragma unroll
        for (int j = 0; j < 15; ++j) { v[j] = v[j + 1]; id[j] = id[j + 1]; }
        v[15] = NEG_INF;
        id[15] = 0xffffffffu;
    }
}

KERNEL df2_top16(const float* __restrict__ logits, int n, int stride, u32* __restrict__ out) {
    const float* row = logits + (i64)blockIdx.x * stride;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v[16];
    u32 id[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) { v[j] = NEG_INF; id[j] = 0xffffffffu; }
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float x = row[i];
        if (x > v[15]) {
            v[15] = x;
            id[15] = (u32)i;
#pragma unroll
            for (int j = 15; j > 0; --j) {
                if (v[j] > v[j - 1]) {
                    const float tv = v[j]; v[j] = v[j - 1]; v[j - 1] = tv;
                    const u32 ti = id[j]; id[j] = id[j - 1]; id[j - 1] = ti;
                }
            }
        }
    }
    __shared__ float cv[16 * 16];
    __shared__ u32 ci[16 * 16];
    for (int r = 0; r < 16; ++r) {
        float bv;
        u32 bi;
        top16_pop(v, id, bv, bi);
        if (lane == 0) { cv[warp * 16 + r] = bv; ci[warp * 16 + r] = bi; }
    }
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x >> 5;
#pragma unroll
        for (int j = 0; j < 16; ++j) { v[j] = NEG_INF; id[j] = 0xffffffffu; }
        if (lane < nw) {
#pragma unroll
            for (int j = 0; j < 16; ++j) { v[j] = cv[lane * 16 + j]; id[j] = ci[lane * 16 + j]; }
        }
        u32* o = out + (i64)blockIdx.x * 32;
        for (int r = 0; r < 16; ++r) {
            float bv;
            u32 bi;
            top16_pop(v, id, bv, bi);
            if (lane == 0) {
                o[r] = bi;
                reinterpret_cast<float*>(o)[16 + r] = bv;
            }
        }
    }
}

// Convert fp16 [M, K] -> q8 (xq, xd, xs) for direct Tensor Core GEMM (M <= 16, K % 32 == 0).
// grid (ceil(K / 256), M, 1), block 256.
KERNEL df2_h_to_q8_xs(const __half* __restrict__ xh, int K,
                      i8* __restrict__ xq, float* __restrict__ xd, float* __restrict__ xs) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool ok = i < K;
    const i64 idx = (i64)m * K + i;
    const float v = ok ? __half2float(xh[idx]) : 0.f;
    const float a = warp_max(fabsf(v));
    const float d = a / 127.f;
    const float id = d > 0.f ? 1.f / d : 0.f;
    const int q = ok ? __float2int_rn(v * id) : 0;
    if (ok) xq[idx] = (i8)q;
    int qs = q;
    for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffff, qs, o);
    if (ok && (threadIdx.x & 31) == 0) {
        const i64 bi = (i64)m * (K / 32) + (i >> 5);
        xd[bi] = d;
        xs[bi] = d * (float)qs;
    }
}

// Direct packed LQ4_64 INT8 Tensor Core GEMM for M <= 8 (TWO_G=false) or M <= 16 (TWO_G=true).
template <bool TWO_G>
__device__ void gemm_lq4_impl(const u8* __restrict__ w0, int n0, const u8* __restrict__ w1, int n1,
                              const i8* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xs,
                              float* __restrict__ yf, __half* __restrict__ yh,
                              int K, int ldy, int col0, int accumulate, int M, float scale, float softcap) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3, g = lane >> 2;
    const int rows = n0 + n1, nblk = K >> 9, kb = K >> 5;
    const int ra = (blockIdx.x * 2 + (warp >> 1)) * 16 + g, rb = ra + 8;
    const i64 bytes = (i64)nblk * 272;
    auto rowp = [&](int r) -> const u8* {
        if (r >= rows) r = rows - 1;
        return r < n0 ? w0 + (i64)r * bytes : w1 + (i64)(r - n0) * bytes;
    };
    const u8 *pa = rowp(ra), *pb = rowp(rb);
    const float *d0 = xd + (2 * q) * kb, *d1 = d0 + kb;
    const float *s0 = xs + (2 * q) * kb, *s1 = s0 + kb;
    const float *d2 = TWO_G ? (xd + (8 + 2 * q) * kb) : d0;
    const float *d3 = TWO_G ? (d2 + kb) : d1;
    const float *s2 = TWO_G ? (xs + (8 + 2 * q) * kb) : s0;
    const float *s3 = TWO_G ? (s2 + kb) : s1;
    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    __shared__ union {
        u64 buf[4][2][16][32];
        float sm[4][32][8];
    } sh;
    auto stage = [&](int b, int blk) {
        if (blk < nblk) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = i * 2 + (lane >> 4), at = lane & 15;
                cp_async16(&sh.buf[warp][b][rr][at * 2], rowp(ra - g + rr) + (i64)blk * 272 + 16 + at * 16, 16);
            }
        }
        cp_commit();
    };
    stage(0, warp & 1);
    int cur = 0;
    for (int blk = warp & 1; blk < nblk; blk += 2, cur ^= 1) {
        stage(cur ^ 1, blk + 2);
        cp_wait1();
        __syncwarp();
        const u8 *ba = pa + (i64)blk * 272, *bb = pb + (i64)blk * 272;
        const uint4 ha = *reinterpret_cast<const uint4*>(ba), hb = *reinterpret_cast<const uint4*>(bb);
        const __half2 da = *reinterpret_cast<const __half2*>(&ha.x), db = *reinterpret_cast<const __half2*>(&hb.x);
        const float fa = __low2float(da), ma = __high2float(da), fb = __low2float(db), mb = __high2float(db);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            int sa0, oa0, sa1, oa1, sb0, ob0, sb1, ob1;
            scale_min_k4_u32(2 * p, ha.y, ha.z, ha.w, sa0, oa0);
            scale_min_k4_u32(2 * p + 1, ha.y, ha.z, ha.w, sa1, oa1);
            scale_min_k4_u32(2 * p, hb.y, hb.z, hb.w, sb0, ob0);
            scale_min_k4_u32(2 * p + 1, hb.y, hb.z, hb.w, sb1, ob1);
            const float a0 = fa * sa0, a1 = fa * sa1, b0 = fb * sb0, b1 = fb * sb1;
            const float na0 = ma * oa0, na1 = ma * oa1, nb0 = mb * ob0, nb1 = mb * ob1;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint2 wa = *reinterpret_cast<const uint2*>(&sh.buf[warp][cur][g][(p * 2 + h) * 4 + q]);
                const uint2 wb = *reinterpret_cast<const uint2*>(&sh.buf[warp][cur][g + 8][(p * 2 + h) * 4 + q]);
                const u32 k = 0x0F0F0F0Fu;
                const u32 al0 = wa.x & k, al1 = wb.x & k, al2 = wa.y & k, al3 = wb.y & k;
                const u32 ah0 = (wa.x >> 4) & k, ah1 = (wb.x >> 4) & k, ah2 = (wa.y >> 4) & k, ah3 = (wb.y >> 4) & k;
                const int xoff = blk * 512 + p * 128 + h * 32 + q * 8;
                const int bi = blk * 16 + 4 * p + h;
                {
                    const int xo = g * K + xoff;
                    const uint2 xl = *reinterpret_cast<const uint2*>(xq + xo);
                    const uint2 xh = *reinterpret_cast<const uint2*>(xq + xo + 64);
                    int l[4], u[4];
                    mma_u8s8(l, al0, al1, al2, al3, xl.x, xl.y);
                    mma_u8s8(u, ah0, ah1, ah2, ah3, xh.x, xh.y);
                    const float d0l = d0[bi], d0h = d0[bi + 2], d1l = d1[bi], d1h = d1[bi + 2];
                    const float s0l = s0[bi], s0h = s0[bi + 2], s1l = s1[bi], s1h = s1[bi + 2];
                    acc0[0] += a0 * d0l * (float)l[0] + a1 * d0h * (float)u[0] - (na0 * s0l + na1 * s0h);
                    acc0[1] += a0 * d1l * (float)l[1] + a1 * d1h * (float)u[1] - (na0 * s1l + na1 * s1h);
                    acc0[2] += b0 * d0l * (float)l[2] + b1 * d0h * (float)u[2] - (nb0 * s0l + nb1 * s0h);
                    acc0[3] += b0 * d1l * (float)l[3] + b1 * d1h * (float)u[3] - (nb0 * s1l + nb1 * s1h);
                }
                if (TWO_G) {
                    const int xo = (g + 8) * K + xoff;
                    const uint2 xl = *reinterpret_cast<const uint2*>(xq + xo);
                    const uint2 xh = *reinterpret_cast<const uint2*>(xq + xo + 64);
                    int l[4], u[4];
                    mma_u8s8(l, al0, al1, al2, al3, xl.x, xl.y);
                    mma_u8s8(u, ah0, ah1, ah2, ah3, xh.x, xh.y);
                    const float d0l = d2[bi], d0h = d2[bi + 2], d1l = d3[bi], d1h = d3[bi + 2];
                    const float s0l = s2[bi], s0h = s2[bi + 2], s1l = s3[bi], s1h = s3[bi + 2];
                    acc1[0] += a0 * d0l * (float)l[0] + a1 * d0h * (float)u[0] - (na0 * s0l + na1 * s0h);
                    acc1[1] += a0 * d1l * (float)l[1] + a1 * d1h * (float)u[1] - (na0 * s1l + na1 * s1h);
                    acc1[2] += b0 * d0l * (float)l[2] + b1 * d0h * (float)u[2] - (nb0 * s0l + nb1 * s0h);
                    acc1[3] += b0 * d1l * (float)l[3] + b1 * d1h * (float)u[3] - (nb0 * s1l + nb1 * s1h);
                }
            }
        }
    }
    cp_wait0();
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sh.sm[warp][lane][i] = acc0[i];
        if (TWO_G) sh.sm[warp][lane][4 + i] = acc1[i];
    }
    __syncthreads();
    if ((warp & 1) == 0) {
        auto write_out = [&](int c, int r, float v) {
            if (c < M && r < rows) {
                if (scale != 1.f) v *= scale;
                if (softcap > 0.f) v = softcap * tanhf(v / softcap);
                const i64 idx = (i64)c * ldy + col0 + r;
                if (yf) yf[idx] = accumulate ? (yf[idx] + v) : v;
                else yh[idx] = __float2half_rn(accumulate ? (__half2float(yh[idx]) + v) : v);
            }
        };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = i < 2 ? ra : rb;
            write_out(2 * q + (i & 1), r, acc0[i] + sh.sm[warp + 1][lane][i]);
            if (TWO_G) write_out(8 + 2 * q + (i & 1), r, acc1[i] + sh.sm[warp + 1][lane][4 + i]);
        }
    }
}

KERNEL llmrq_gemm8_lq4_out(const u8* __restrict__ w0, int n0, const u8* __restrict__ w1, int n1,
                           const i8* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xs,
                           float* __restrict__ yf, __half* __restrict__ yh,
                           int K, int ldy, int col0, int accumulate, int M, float scale, float softcap) {
    gemm_lq4_impl<false>(w0, n0, w1, n1, xq, xd, xs, yf, yh, K, ldy, col0, accumulate, M, scale, softcap);
}

KERNEL llmrq_gemm16_lq4(const u8* __restrict__ w0, int n0, const u8* __restrict__ w1, int n1,
                        const i8* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xs,
                        float* __restrict__ yf, __half* __restrict__ yh,
                        int K, int ldy, int col0, int accumulate, int M, float scale, float softcap) {
    gemm_lq4_impl<true>(w0, n0, w1, n1, xq, xd, xs, yf, yh, K, ldy, col0, accumulate, M, scale, softcap);
}

// Direct packed LQ3_64 INT8 Tensor Core GEMM for M <= 8 (TWO_G=false) or M <= 16 (TWO_G=true).
// Stages ql (128B) + qh (64B) = 192B per row into 24 KB XOR-swizzled double-buffered SMEM via 6
// coalesced cp.async16 calls per warp. grid ceil((n0+n1+n2+n3)/32), block 128.
template <bool TWO_G>
__device__ void gemm_lq3_4_impl(const u8* __restrict__ w0, int n0, float* __restrict__ y0, int ld0,
                                const u8* __restrict__ w1, int n1, float* __restrict__ y1, int ld1,
                                const u8* __restrict__ w2, int n2, float* __restrict__ y2, int ld2,
                                const u8* __restrict__ w3, int n3, float* __restrict__ y3, int ld3,
                                const i8* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xs,
                                int K, int accumulate, int M) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3, g = lane >> 2;
    const int rows = n0 + n1 + n2 + n3, nblk = K >> 9, kb = K >> 5;
    const int r0 = (blockIdx.x * 2 + (warp >> 1)) * 16;
    const int ra = r0 + g, rb = r0 + g + 8;
    const i64 bytes = (i64)nblk * 208;
    auto rowp = [&](int r) -> const u8* {
        if (r >= rows) r = rows - 1;
        if (r < n0) return w0 + (i64)r * bytes;
        r -= n0;
        if (r < n1) return w1 + (i64)r * bytes;
        r -= n1;
        if (r < n2) return w2 + (i64)r * bytes;
        r -= n2;
        return w3 + (i64)r * bytes;
    };
    const u8 *pa = rowp(ra), *pb = rowp(rb);
    const u8* seg_base = nullptr;
    if (r0 + 15 < n0) seg_base = w0 + (i64)r0 * bytes;
    else if (r0 >= n0 && r0 + 15 < n0 + n1) seg_base = w1 + (i64)(r0 - n0) * bytes;
    else if (r0 >= n0 + n1 && r0 + 15 < n0 + n1 + n2) seg_base = w2 + (i64)(r0 - n0 - n1) * bytes;
    else if (r0 >= n0 + n1 + n2 && r0 + 15 < rows) seg_base = w3 + (i64)(r0 - n0 - n1 - n2) * bytes;

    const float *d0 = xd + (2 * q) * kb, *d1 = d0 + kb;
    const float *s0 = xs + (2 * q) * kb, *s1 = s0 + kb;
    const float *d2 = TWO_G ? (xd + (8 + 2 * q) * kb) : d0;
    const float *d3 = TWO_G ? (d2 + kb) : d1;
    const float *s2 = TWO_G ? (xs + (8 + 2 * q) * kb) : s0;
    const float *s3 = TWO_G ? (s2 + kb) : s1;
    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    __shared__ __align__(16) union {
        struct {
            u64 ql[4][2][16][16];
            u64 qh[4][2][16][8];
        } st;
        float sm[4][32][8];
    } sh;

    auto stage = [&](int b, int blk) {
        if (blk < nblk) {
            const i64 boff = (i64)blk * 208;
            const int l_row = lane >> 3, l_at = lane & 7;
            const int h_row = lane >> 2, h_at = lane & 3;
            if (seg_base) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int rr = i * 4 + l_row;
                    cp_async16(&sh.st.ql[warp][b][rr][(l_at ^ (rr & 7)) * 2], seg_base + (i64)rr * bytes + boff + 16 + l_at * 16, 16);
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int rr = i * 8 + h_row;
                    cp_async16(&sh.st.qh[warp][b][rr][(h_at ^ (rr & 3)) * 2], seg_base + (i64)rr * bytes + boff + 144 + h_at * 16, 16);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int rr = i * 4 + l_row;
                    cp_async16(&sh.st.ql[warp][b][rr][(l_at ^ (rr & 7)) * 2], rowp(r0 + rr) + boff + 16 + l_at * 16, 16);
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int rr = i * 8 + h_row;
                    cp_async16(&sh.st.qh[warp][b][rr][(h_at ^ (rr & 3)) * 2], rowp(r0 + rr) + boff + 144 + h_at * 16, 16);
                }
            }
        }
        cp_commit();
    };

    stage(0, warp & 1);
    int cur = 0;
    const u32 m2 = 0x03030303u;
    const int l0 = q * 8, l4 = l0 + 4;
    const int qhi = q >> 1, qlo = q & 1;
    for (int blk = warp & 1; blk < nblk; blk += 2, cur ^= 1) {
        stage(cur ^ 1, blk + 2);
        cp_wait1();
        __syncwarp();
        const u8 *ba = pa + (i64)blk * 208, *bb = pb + (i64)blk * 208;
        const uint4 ha = *reinterpret_cast<const uint4*>(ba), hb = *reinterpret_cast<const uint4*>(bb);
        const __half2 da = *reinterpret_cast<const __half2*>(&ha.x), db = *reinterpret_cast<const __half2*>(&hb.x);
        const float fa = __low2float(da), ma = __high2float(da), fb = __low2float(db), mb = __high2float(db);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            int sa0, oa0, sa1, oa1, sb0, ob0, sb1, ob1;
            scale_min_k4_u32(2 * p, ha.y, ha.z, ha.w, sa0, oa0);
            scale_min_k4_u32(2 * p + 1, ha.y, ha.z, ha.w, sa1, oa1);
            scale_min_k4_u32(2 * p, hb.y, hb.z, hb.w, sb0, ob0);
            scale_min_k4_u32(2 * p + 1, hb.y, hb.z, hb.w, sb1, ob1);
            const float a0 = fa * sa0, a1 = fa * sa1, b0 = fb * sb0, b1 = fb * sb1;
            const float na0 = ma * oa0, na1 = ma * oa1, nb0 = mb * ob0, nb1 = mb * ob1;
            const int lc = p * 2 + qhi;
            const uint2 qla = *reinterpret_cast<const uint2*>(&sh.st.ql[warp][cur][g][(lc ^ g) * 2 + qlo]);
            const uint2 qlb = *reinterpret_cast<const uint2*>(&sh.st.ql[warp][cur][g + 8][(lc ^ g) * 2 + qlo]);
            const uint4 qha = *reinterpret_cast<const uint4*>(&sh.st.qh[warp][cur][g][(p ^ (g & 3)) * 2]);
            const uint4 qhb = *reinterpret_cast<const uint4*>(&sh.st.qh[warp][cur][g + 8][(p ^ (g & 3)) * 2]);
            const int bbase = blk * 16 + 4 * p;
            {
                const float s0l = s0[bbase] + s0[bbase + 1], s0h = s0[bbase + 2] + s0[bbase + 3];
                const float s1l = s1[bbase] + s1[bbase + 1], s1h = s1[bbase + 2] + s1[bbase + 3];
                acc0[0] -= na0 * s0l + na1 * s0h;
                acc0[1] -= na0 * s1l + na1 * s1h;
                acc0[2] -= nb0 * s0l + nb1 * s0h;
                acc0[3] -= nb0 * s1l + nb1 * s1h;
            }
            if (TWO_G) {
                const float s2l = s2[bbase] + s2[bbase + 1], s2h = s2[bbase + 2] + s2[bbase + 3];
                const float s3l = s3[bbase] + s3[bbase + 1], s3h = s3[bbase + 2] + s3[bbase + 3];
                acc1[0] -= na0 * s2l + na1 * s2h;
                acc1[1] -= na0 * s3l + na1 * s3h;
                acc1[2] -= nb0 * s2l + nb1 * s2h;
                acc1[3] -= nb0 * s3l + nb1 * s3h;
            }
            const u32 hia[4] = {qha.x, qha.y, qha.z, qha.w};
            const u32 hib[4] = {qhb.x, qhb.y, qhb.z, qhb.w};
#pragma unroll
            for (int hg = 0; hg < 2; ++hg) {
                float p0[4] = {0.f, 0.f, 0.f, 0.f};
                float p1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int h = hg * 2 + sub;
                    const int sh2 = h * 2;
                    const u32 al0 = ((qla.x >> sh2) & m2) | bit4_to_b2(hia[h] >> l0);
                    const u32 al1 = ((qlb.x >> sh2) & m2) | bit4_to_b2(hib[h] >> l0);
                    const u32 al2 = ((qla.y >> sh2) & m2) | bit4_to_b2(hia[h] >> l4);
                    const u32 al3 = ((qlb.y >> sh2) & m2) | bit4_to_b2(hib[h] >> l4);
                    const int xoff = blk * 512 + p * 128 + h * 32 + l0;
                    const int bi = bbase + h;
                    {
                        const uint2 x0 = *reinterpret_cast<const uint2*>(xq + (i64)g * K + xoff);
                        int c[4];
                        mma_u8s8(c, al0, al1, al2, al3, x0.x, x0.y);
                        const float d0v = d0[bi], d1v = d1[bi];
                        p0[0] = fmaf(d0v, (float)c[0], p0[0]);
                        p0[1] = fmaf(d1v, (float)c[1], p0[1]);
                        p0[2] = fmaf(d0v, (float)c[2], p0[2]);
                        p0[3] = fmaf(d1v, (float)c[3], p0[3]);
                    }
                    if (TWO_G) {
                        const uint2 x1 = *reinterpret_cast<const uint2*>(xq + (i64)(g + 8) * K + xoff);
                        int c[4];
                        mma_u8s8(c, al0, al1, al2, al3, x1.x, x1.y);
                        const float d2v = d2[bi], d3v = d3[bi];
                        p1[0] = fmaf(d2v, (float)c[0], p1[0]);
                        p1[1] = fmaf(d3v, (float)c[1], p1[1]);
                        p1[2] = fmaf(d2v, (float)c[2], p1[2]);
                        p1[3] = fmaf(d3v, (float)c[3], p1[3]);
                    }
                }
                const float sa = (hg == 0) ? a0 : a1;
                const float sb = (hg == 0) ? b0 : b1;
                acc0[0] = fmaf(sa, p0[0], acc0[0]);
                acc0[1] = fmaf(sa, p0[1], acc0[1]);
                acc0[2] = fmaf(sb, p0[2], acc0[2]);
                acc0[3] = fmaf(sb, p0[3], acc0[3]);
                if (TWO_G) {
                    acc1[0] = fmaf(sa, p1[0], acc1[0]);
                    acc1[1] = fmaf(sa, p1[1], acc1[1]);
                    acc1[2] = fmaf(sb, p1[2], acc1[2]);
                    acc1[3] = fmaf(sb, p1[3], acc1[3]);
                }
            }
        }
    }
    cp_wait0();
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sh.sm[warp][lane][i] = acc0[i];
        if (TWO_G) sh.sm[warp][lane][4 + i] = acc1[i];
    }
    __syncthreads();
    if ((warp & 1) == 0) {
        auto write_out = [&](int c, int r, float v) {
            if (c < M && r < rows) {
                float* out;
                int ld, lr;
                if (r < n0) { out = y0; ld = ld0; lr = r; }
                else if (r < n0 + n1) { out = y1; ld = ld1; lr = r - n0; }
                else if (r < n0 + n1 + n2) { out = y2; ld = ld2; lr = r - n0 - n1; }
                else { out = y3; ld = ld3; lr = r - n0 - n1 - n2; }
                float* dst = out + (i64)c * ld + lr;
                *dst = accumulate ? (*dst + v) : v;
            }
        };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = i < 2 ? ra : rb;
            write_out(2 * q + (i & 1), r, acc0[i] + sh.sm[warp + 1][lane][i]);
            if (TWO_G) write_out(8 + 2 * q + (i & 1), r, acc1[i] + sh.sm[warp + 1][lane][4 + i]);
        }
    }
}

KERNEL llmrq_gemm8_lq3_4(const u8* __restrict__ w0, int n0, float* __restrict__ y0, int ld0,
                         const u8* __restrict__ w1, int n1, float* __restrict__ y1, int ld1,
                         const u8* __restrict__ w2, int n2, float* __restrict__ y2, int ld2,
                         const u8* __restrict__ w3, int n3, float* __restrict__ y3, int ld3,
                         const i8* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xs,
                         int K, int accumulate, int M) {
    gemm_lq3_4_impl<false>(w0, n0, y0, ld0, w1, n1, y1, ld1, w2, n2, y2, ld2, w3, n3, y3, ld3, xq, xd, xs, K, accumulate, M);
}

KERNEL llmrq_gemm16_lq3_4(const u8* __restrict__ w0, int n0, float* __restrict__ y0, int ld0,
                          const u8* __restrict__ w1, int n1, float* __restrict__ y1, int ld1,
                          const u8* __restrict__ w2, int n2, float* __restrict__ y2, int ld2,
                          const u8* __restrict__ w3, int n3, float* __restrict__ y3, int ld3,
                          const i8* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xs,
                          int K, int accumulate, int M) {
    gemm_lq3_4_impl<true>(w0, n0, y0, ld0, w1, n1, y1, ld1, w2, n2, y2, ld2, w3, n3, y3, ld3, xq, xd, xs, K, accumulate, M);
}

// Transposed SwiGLU fp32 gu [M, 2*F] -> fp16 h_t [F, 16] (padded to 16 tokens for coalesced MMA).
// grid (ceil(F/256), 1, 1), block 256.
KERNEL llmrq_silu_h_t(const float* __restrict__ gu, int F, int M, __half* __restrict__ h_t) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= F) return;
    __half* dst = h_t + (i64)f * 16;
    for (int m = 0; m < M; ++m) {
        const float* gm = gu + (i64)m * 2 * F;
        dst[m] = __float2half_rn(silu(gm[f]) * gm[F + f]);
    }
    for (int m = M; m < 16; ++m) dst[m] = __float2half(0.f);
}

// Sequential double-buffered cp.async LQ3_64T down-projection with fp16 Tensor Cores + inline fwht32.
// Eliminates atomic compaction and random row gathers; 256 threads cooperatively stage 16 consecutive
// 208-byte blocks (3328 B = 208 x 16B cp.async) into SMEM per tile while all 8 warps compute MMA.
// grid (D/512, splits, 1), block 256.
template <bool TWO_G>
__device__ void down_lq3t_seq_impl(const u8* __restrict__ wT, const __half* __restrict__ h_t,
                                   int F, int D, int M, float* __restrict__ x_out) {
    const int start = (int)(((i64)F * blockIdx.y) / gridDim.y);
    const int end = (int)(((i64)F * (blockIdx.y + 1)) / gridDim.y);
    if (start >= end) return;
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, q = lane & 3, r = lane >> 2;
    const int p = wp >> 1, hp = wp & 1;
    const i64 rb = (i64)(D / 512) * 208, blk_off = (i64)blockIdx.x * 208;

    __shared__ __align__(16) union {
        struct {
            u8 w[2][16][208];
            __half h[2][16][16];
        } st;
        struct {
            float bs[8][16][4];
            float ws[8][32];
        } ep;
    } sh;
    const int st_ni = tid / 13;
    const int st_ci = tid - st_ni * 13;
    const u8* st_base = wT + blk_off + st_ci * 16;

    auto stage = [&](int b, int f0) {
        if (tid < 208) {
            const int f = f0 + st_ni;
            if (f < end) {
                cp_async16(&sh.st.w[b][st_ni][st_ci * 16], st_base + (i64)f * rb, 16);
            }
        } else if (tid < 240) {
            const int hi = tid - 208;
            const int f = f0 + (hi >> 1);
            if (f < end) {
                cp_async16(&sh.st.h[b][hi >> 1][(hi & 1) * 8], h_t + (i64)f * 16 + (hi & 1) * 8, 16);
            }
        }
        cp_commit();
    };

    float acc0[2][2][4];
    float acc1[2][2][4];
#pragma unroll
    for (int ch = 0; ch < 2; ++ch)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc0[ch][h][j] = 0.f;
                if (TWO_G) acc1[ch][h][j] = 0.f;
            }
    float bias0 = 0.f, bias1 = 0.f;
    const int col_base = r * 4;
    const int sh_base = hp * 4;

    stage(0, start);
    int cur = 0;

    for (int f0 = start; f0 < end; f0 += 16, cur ^= 1) {
        stage(cur ^ 1, f0 + 16);
        cp_wait1();
        __syncthreads();
        u32 qlw[4];
        uint2 qh[4];
        float ds[4];
        u16 hb0[4], hb1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int ai = 2 * q + (i & 1) + (i >> 1) * 8;
            const int f = f0 + ai;
            qlw[i] = 0u;
            qh[i] = make_uint2(0u, 0u);
            ds[i] = 0.f;
            hb0[i] = 0u;
            hb1[i] = 0u;
            if (f < end) {
                const u8* b = sh.st.w[cur][ai];
                const uint4 hdr = *reinterpret_cast<const uint4*>(b);
                const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
                const float d = __low2float(dd), dmin = __high2float(dd);
                int s, m;
                scale_min_k4_u32(wp, hdr.y, hdr.z, hdr.w, s, m);
                ds[i] = d * (float)s;
                qlw[i] = *reinterpret_cast<const u32*>(b + 16 + p * 32 + col_base);
                qh[i] = *reinterpret_cast<const uint2*>(b + 144 + p * 16 + hp * 8);
                const float dm = dmin * (float)m;
                const __half* hr = sh.st.h[cur][ai];
                if (r < M) {
                    const __half h0 = hr[r];
                    hb0[i] = *reinterpret_cast<const u16*>(&h0);
                    bias0 -= __half2float(h0) * dm;
                }
                if (TWO_G && r + 8 < M) {
                    const __half h1 = hr[r + 8];
                    hb1[i] = *reinterpret_cast<const u16*>(&h1);
                    bias1 -= __half2float(h1) * dm;
                }
            }
        }
        const u32 b0 = (u32)hb0[0] | ((u32)hb0[1] << 16);
        const u32 b1 = (u32)hb0[2] | ((u32)hb0[3] << 16);
        const u32 b2 = TWO_G ? ((u32)hb1[0] | ((u32)hb1[1] << 16)) : 0u;
        const u32 b3 = TWO_G ? ((u32)hb1[2] | ((u32)hb1[3] << 16)) : 0u;
        const __half2 sc0 = __floats2half2_rn(ds[0], ds[1]), sc1 = __floats2half2_rn(ds[2], ds[3]);
        const __half2 mk = __floats2half2_rn(-1024.f, -1024.f);
        const __half2 o0 = __hmul2(sc0, mk), o1 = __hmul2(sc1, mk);
        auto mk2 = [](u32 q0, u32 q1, __half2 sc, __half2 off) -> u32 {
            const u32 bits = 0x64006400u | q0 | (q1 << 16);
            const __half2 v = __hfma2(*reinterpret_cast<const __half2*>(&bits), sc, off);
            return *reinterpret_cast<const u32*>(&v);
        };
#pragma unroll
        for (int ch = 0; ch < 2; ++ch) {
            const int sh2 = sh_base + ch * 2;
            const u32 hi0 = ch == 0 ? (qh[0].x >> col_base) : (qh[0].y >> col_base);
            const u32 hi1 = ch == 0 ? (qh[1].x >> col_base) : (qh[1].y >> col_base);
            const u32 hi2 = ch == 0 ? (qh[2].x >> col_base) : (qh[2].y >> col_base);
            const u32 hi3 = ch == 0 ? (qh[3].x >> col_base) : (qh[3].y >> col_base);
            {
                const u32 A[4] = {
                    mk2(((qlw[0] >> sh2) & 3u) | ((hi0 & 1u) << 2),
                        ((qlw[1] >> sh2) & 3u) | ((hi1 & 1u) << 2), sc0, o0),
                    mk2(((qlw[0] >> (8 + sh2)) & 3u) | (((hi0 >> 1) & 1u) << 2),
                        ((qlw[1] >> (8 + sh2)) & 3u) | (((hi1 >> 1) & 1u) << 2), sc0, o0),
                    mk2(((qlw[2] >> sh2) & 3u) | ((hi2 & 1u) << 2),
                        ((qlw[3] >> sh2) & 3u) | ((hi3 & 1u) << 2), sc1, o1),
                    mk2(((qlw[2] >> (8 + sh2)) & 3u) | (((hi2 >> 1) & 1u) << 2),
                        ((qlw[3] >> (8 + sh2)) & 3u) | (((hi3 >> 1) & 1u) << 2), sc1, o1),
                };
                mma_h(acc0[ch][0], A, b0, b1);
                if (TWO_G) mma_h(acc1[ch][0], A, b2, b3);
            }
            {
                const u32 A[4] = {
                    mk2(((qlw[0] >> (16 + sh2)) & 3u) | (((hi0 >> 2) & 1u) << 2),
                        ((qlw[1] >> (16 + sh2)) & 3u) | (((hi1 >> 2) & 1u) << 2), sc0, o0),
                    mk2(((qlw[0] >> (24 + sh2)) & 3u) | (((hi0 >> 3) & 1u) << 2),
                        ((qlw[1] >> (24 + sh2)) & 3u) | (((hi1 >> 3) & 1u) << 2), sc0, o0),
                    mk2(((qlw[2] >> (16 + sh2)) & 3u) | (((hi2 >> 2) & 1u) << 2),
                        ((qlw[3] >> (16 + sh2)) & 3u) | (((hi3 >> 2) & 1u) << 2), sc1, o1),
                    mk2(((qlw[2] >> (24 + sh2)) & 3u) | (((hi2 >> 3) & 1u) << 2),
                        ((qlw[3] >> (24 + sh2)) & 3u) | (((hi3 >> 3) & 1u) << 2), sc1, o1),
                };
                mma_h(acc0[ch][1], A, b0, b1);
                if (TWO_G) mma_h(acc1[ch][1], A, b2, b3);
            }
        }
        __syncthreads();
    }
    cp_wait0();
    __syncthreads();

    sh.ep.bs[wp][r][q] = bias0;
    if (TWO_G) sh.ep.bs[wp][r + 8][q] = bias1;
    __syncwarp();

    for (int c = 0; c < M; ++c) {
        const int tg = c >> 3;
        const int lc = c & 7;
        const int qc = lc >> 1;
        const int bit = lc & 1;
        const float bv = sh.ep.bs[wp][c][0] + sh.ep.bs[wp][c][1] + sh.ep.bs[wp][c][2] + sh.ep.bs[wp][c][3];
#pragma unroll
        for (int ch = 0; ch < 2; ++ch) {
            if (q == qc) {
                const float* a0p = (TWO_G && tg) ? acc1[ch][0] : acc0[ch][0];
                const float* a1p = (TWO_G && tg) ? acc1[ch][1] : acc0[ch][1];
                sh.ep.ws[wp][col_base + 0] = a0p[bit] + bv;
                sh.ep.ws[wp][col_base + 1] = a0p[2 + bit] + bv;
                sh.ep.ws[wp][col_base + 2] = a1p[bit] + bv;
                sh.ep.ws[wp][col_base + 3] = a1p[2 + bit] + bv;
            }
            __syncwarp();
            const float u = fwht32(sh.ep.ws[wp][lane]);
            atomicAdd(x_out + (i64)c * D + blockIdx.x * 512 + wp * 64 + ch * 32 + lane, u);
            __syncwarp();
        }
    }
}

KERNEL llmrq_down_lq3t_seq8(const u8* __restrict__ wT, const __half* __restrict__ h_t,
                            int F, int D, int M, float* __restrict__ x_out) {
    down_lq3t_seq_impl<false>(wT, h_t, F, D, M, x_out);
}

KERNEL llmrq_down_lq3t_seq16(const u8* __restrict__ wT, const __half* __restrict__ h_t,
                             int F, int D, int M, float* __restrict__ x_out) {
    down_lq3t_seq_impl<true>(wT, h_t, F, D, M, x_out);
}
