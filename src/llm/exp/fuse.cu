
// ================================================================ experiment `fuse`
// The normal qwen35 (llmrq) decode path with its small serial kernels folded into the big ones:
// 5 kernels per DeltaNet layer (was 12), 7 per attention layer (was 11).
// * RMSNorm without a norm kernel: the kernel that finishes the residual x (fz_gemv_res, or the
//   last fz_down block of each 512-column slice) writes q8 of x * w (w = the next norm's weight)
//   and adds sum(x^2) to a slot `ss`; the consumer GEMV multiplies its dot products by
//   r = rsqrt(ss / K + eps), the norm's one scalar.
// * The DeltaNet causal conv runs in the qkvz GEMV epilogue; beta/alpha (Q8_0) rows share that GEMV.
// * The gated output norm + q8 runs at the end of the DeltaNet step (one block per head).
// * SwiGLU and its sum of squares run in the gate/up epilogue; each sparse-down block compacts its
//   own active neurons (no silu_rms / compact kernels).
// * Attention over the KV cache (also used by tree verification, from qwen35.rs): fz_attn_rows for a
//   q4 cache, fz_attn_dec* otherwise. At 22K context (LLMRS_DEBUG=2 timing, RTX 5080): tree pass of 8 nodes
//   2.30 ms -> ~0.4 ms per layer, one-token decode 0.17 -> ~0.12 ms. The old kernels were latency
//   bound: one block per query head, two block barriers and byte loads per 8 positions.
//   LLMRS_FZ_ROWS=0 / LLMRS_FZ_ATTN=0 fall back; LLMRS_FZ_NSP / LLMRS_FZ_TNSP set the split counts.
// * Tree verification then moved to Tensor Cores (fz_attn_tc16): 8 nodes at 22K context 0.41 ms ->
//   0.11 ms per layer (one block per kv head and split holds all 48 query rows, 16-position fp16 K/V
//   tiles, 2 blocks per SM, splits = 2 * SMs / nkv). LLMRS_FZ_TC=0 falls back to fz_attn_rows.

__device__ __forceinline__ u32 fz_byte(u32 a, u32 b, u32 c, int i) {
    const u32 w = i < 4 ? a : (i < 8 ? b : c);
    return (w >> ((i & 3) * 8)) & 255u;
}
// k-quant 6-bit scale/min j from the 12 scale bytes in words a, b, c (no address taken)
__device__ __forceinline__ void fz_scale(int j, u32 a, u32 b, u32 c, int& d, int& m) {
    if (j < 4) {
        d = fz_byte(a, b, c, j) & 63;
        m = fz_byte(a, b, c, j + 4) & 63;
    } else {
        d = (fz_byte(a, b, c, j + 4) & 0xF) | ((fz_byte(a, b, c, j - 4) >> 6) << 4);
        m = (fz_byte(a, b, c, j + 4) >> 4) | ((fz_byte(a, b, c, j) >> 6) << 4);
    }
}

__device__ __forceinline__ float fz_r(const float* ss, int K, float eps) {
    return ss ? rsqrtf(*ss / (float)K + eps) : 1.f;
}

// one warp's partial dot of an LQ4_64 row with q8 x (per-32 scales xd, block sums xs)
__device__ __forceinline__ float fz_dot(const u8* __restrict__ r, int nblk, const i8* __restrict__ xq,
                                        const float* __restrict__ xd, const float* __restrict__ xs, int lane) {
    const int t16 = lane & 15, p = t16 >> 2, q16 = t16 & 3, h32 = q16 >> 1, l0 = q16 * 16;
    const bool do_min = (q16 & 1) == 0;
    float acc = 0.f;
#pragma unroll 2
    for (int blk = lane >> 4; blk < nblk; blk += 2) {
        const u8* b = r + (i64)blk * 272;
        const uint4 hdr = *reinterpret_cast<const uint4*>(b);
        const uint4 q = *reinterpret_cast<const uint4*>(b + 16 + p * 64 + l0);
        int s0, m0, s1, m1;
        fz_scale(2 * p, hdr.y, hdr.z, hdr.w, s0, m0);
        fz_scale(2 * p + 1, hdr.y, hdr.z, hdr.w, s1, m1);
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
    return acc;
}

// One warp's 32 consecutive values y (index i, lane = i % 32) -> q8 block with its block sum.
__device__ __forceinline__ void fz_q8(float y, int i, i8* xq, float* xd, float* xs) {
    const float d = warp_max(fabsf(y)) / 127.f;
    const int q = __float2int_rn(y * (d > 0.f ? 1.f / d : 0.f));
    xq[i] = (i8)q;
    const int qs = __reduce_add_sync(0xffffffff, q);
    if ((threadIdx.x & 31) == 0) {
        xd[i >> 5] = d;
        xs[i >> 5] = d * (float)qs;
    }
}

// y = r * W x over up to 3 row segments (rows concatenated; segment 2 may be Q8_0: t2 == 3).
// conv (C > 0): rows < C of the projection space (segment 0, plus segment 1 when nproj == 2) are
// the DeltaNet conv channels: out = silu(conv4(state, y)), state shifted. grid ceil(rows/4), block 128.
KERNEL fz_gemv(const u8* __restrict__ w0, int n0, float* y0, const u8* __restrict__ w1, int n1, float* y1,
               const u8* __restrict__ w2, int n2, int t2, float* y2,
               const i8* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xs,
               const float* ss, float eps, int K, int nproj, int C, float* cstate, const float* cw, float* cout) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int R = blockIdx.x * 4 + warp;
    if (R >= n0 + n1 + n2) return;
    int s = 0;
    if (R >= n0) {
        R -= n0;
        s = 1;
        if (R >= n1) {
            R -= n1;
            s = 2;
        }
    }
    const int nblk = K >> 9;
    float acc = 0.f;
    if (s == 2 && t2 == 3) {
        dot_q8_0<1>(w2 + (i64)R * (K / 32) * 36, K / 32, xq, xd, K, lane, &acc);
    } else {
        const u8* w = s == 0 ? w0 : (s == 1 ? w1 : w2);
        acc = fz_dot(w + (i64)R * nblk * 272, nblk, xq, xd, xs, lane);
    }
    const float v = warp_sum(acc) * fz_r(ss, K, eps);
    if (lane != 0) return;
    float* out = s == 0 ? y0 : (s == 1 ? y1 : y2);
    const int pr = s == 0 ? R : (s == 1 && nproj == 2 ? n0 + R : -1);
    if (C > 0 && pr >= 0 && pr < C) {
        const float4 w4 = reinterpret_cast<const float4*>(cw)[pr];
        const float s0 = cstate[pr], s1 = cstate[C + pr], s2 = cstate[2 * C + pr];
        cout[pr] = silu(w4.x * s0 + w4.y * s1 + w4.z * s2 + w4.w * v);
        cstate[pr] = s1;
        cstate[C + pr] = s2;
        cstate[2 * C + pr] = v;
    } else {
        out[R] = v;
    }
}

// h = silu(r W_gate x) * (r W_up x), plus sum(h^2) into *ss_h. grid ceil(F/4), block 128.
KERNEL fz_gate_up(const u8* __restrict__ wg, const u8* __restrict__ wu, const i8* __restrict__ xq,
                  const float* __restrict__ xd, const float* __restrict__ xs, const float* ss, float eps,
                  int K, int F, float* __restrict__ h_buf, float* ss_h) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int nblk = K >> 9;
    __shared__ float sq[4];
    float h2 = 0.f;
    if (row < F) {
        const float g = fz_dot(wg + (i64)row * nblk * 272, nblk, xq, xd, xs, lane);
        const float u = fz_dot(wu + (i64)row * nblk * 272, nblk, xq, xd, xs, lane);
        const float r = fz_r(ss, K, eps);
        const float h = silu(warp_sum(g) * r) * (warp_sum(u) * r);
        if (lane == 0) h_buf[row] = h;
        h2 = h * h;
    }
    if (lane == 0) sq[warp] = h2;
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(ss_h, sq[0] + sq[1] + sq[2] + sq[3]);
}

// One Gated DeltaNet step for value head h (conv already applied), then the gated RMSNorm
// RMSNorm(o) * w * silu(z) -> q8 with block sums. grid nv, block S = 128.
KERNEL fz_gdn(const float* qkv, const float* ba, const float* dt_bias, const float* ssm_a, float* state,
              const float* z, const float* gw, int nk, int nv, int S, float eps, i8* xq, float* xd, float* xs) {
    // block 512: threads < S carry the head's vectors, all 16 warps share the S state rows
    const int h = blockIdx.x, kh = h % nk, t = threadIdx.x;
    __shared__ float q[128], k[128], v[128], o[128];
    const bool own = t < S;
    const float qv = own ? qkv[kh * S + t] : 0.f, kv = own ? qkv[nk * S + kh * S + t] : 0.f;
    const float qs = block_sum(qv * qv);
    const float ks = block_sum(kv * kv);
    if (own) {
        q[t] = qv * rsqrtf(qs + eps);
        k[t] = kv * rsqrtf(ks + eps);
        v[t] = qkv[2 * nk * S + h * S + t];
    }
    __syncthreads();
    const float decay = __expf(softplus(ba[nv + h] + dt_bias[h]) * ssm_a[h]);
    const float beta = sigm(ba[h]);
    const float scale = rsqrtf((float)S);
    const int warp = t >> 5, lane = t & 31, nw = blockDim.x >> 5;
    float* st = state + (i64)h * S * S;
    const float4 q4 = reinterpret_cast<const float4*>(q)[lane];
    const float4 k4 = reinterpret_cast<const float4*>(k)[lane];
    for (int j = warp; j < S; j += 2 * nw) {
        // two rows per step, loads first
        const int j1 = j + nw;
        float4* r0 = reinterpret_cast<float4*>(st + (i64)j * S);
        float4* r1 = reinterpret_cast<float4*>(st + (i64)j1 * S);
        float4 a = r0[lane];
        float4 c = j1 < S ? r1[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
        a.x *= decay; a.y *= decay; a.z *= decay; a.w *= decay;
        c.x *= decay; c.y *= decay; c.z *= decay; c.w *= decay;
        const float dka = warp_sum(a.x * k4.x + a.y * k4.y + a.z * k4.z + a.w * k4.w);
        const float dkc = warp_sum(c.x * k4.x + c.y * k4.y + c.z * k4.z + c.w * k4.w);
        const float da = (v[j] - dka) * beta;
        const float dc = j1 < S ? (v[j1] - dkc) * beta : 0.f;
        a.x += k4.x * da; a.y += k4.y * da; a.z += k4.z * da; a.w += k4.w * da;
        c.x += k4.x * dc; c.y += k4.y * dc; c.z += k4.z * dc; c.w += k4.w * dc;
        r0[lane] = a;
        if (j1 < S) r1[lane] = c;
        const float oa = warp_sum(a.x * q4.x + a.y * q4.y + a.z * q4.z + a.w * q4.w);
        const float oc = warp_sum(c.x * q4.x + c.y * q4.y + c.z * q4.z + c.w * q4.w);
        if (lane == 0) {
            o[j] = oa * scale;
            if (j1 < S) o[j1] = oc * scale;
        }
    }
    __syncthreads();
    const float x = own ? o[t] : 0.f;
    const float r = rsqrtf(block_sum(x * x) / S + eps);
    if (own) fz_q8(x * r * gw[t] * silu(z[h * S + t]), h * S + t, xq, xd, xs);
}

// Attention merge (as q35_attn_merge_d) with block sums for the xs GEMV. grid nh, block hd.
KERNEL fz_attn_merge(const float* __restrict__ part_m, const float* __restrict__ part_l,
                     const float* __restrict__ part_o, int nsp, int hd, const float* __restrict__ qf,
                     i8* xq, float* xd, float* xs) {
    const int h = blockIdx.x, t = threadIdx.x, b = h * nsp;
    float mx = NEG_INF;
    for (int sp = 0; sp < nsp; ++sp)
        if (part_l[b + sp] > 0.f) mx = fmaxf(mx, part_m[b + sp]);
    float lsum = 0.f, acc = 0.f;
    for (int sp = 0; sp < nsp; ++sp) {
        const float lp = part_l[b + sp];
        if (lp > 0.f) {
            const float w = __expf(part_m[b + sp] - mx);
            lsum += lp * w;
            acc = fmaf(part_o[(i64)(b + sp) * hd + t], w, acc);
        }
    }
    fz_q8((acc / lsum) * sigm(qf[(i64)h * 2 * hd + hd + t]), h * hd + t, xq, xd, xs);
}

// x += W in (in = q8 of the mixer output, K = 6144), then q8 of x * wn (the next norm's weight,
// without its scalar) into oq / od / os and sum(x^2) into *ss_out. 32 rows per block, 2 per warp.
// grid D/32, block 512.
KERNEL fz_gemv_res(const u8* __restrict__ w, const i8* __restrict__ xq, const float* __restrict__ xd,
                   const float* __restrict__ xs, int K, float* x, const float* wn,
                   i8* oq, float* od, float* os, float* ss_out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = K >> 9, rb = nblk * 272;
    const int r0 = blockIdx.x * 32 + 2 * warp;
    const float a0 = fz_dot(w + (i64)r0 * rb, nblk, xq, xd, xs, lane);
    const float a1 = fz_dot(w + (i64)(r0 + 1) * rb, nblk, xq, xd, xs, lane);
    const float v0 = warp_sum(a0), v1 = warp_sum(a1);
    __shared__ float nx[32];
    if (lane == 0) {
        const float x0 = x[r0] + v0, x1 = x[r0 + 1] + v1;
        x[r0] = x0;
        x[r0 + 1] = x1;
        nx[2 * warp] = x0;
        nx[2 * warp + 1] = x1;
    }
    __syncthreads();
    if (warp == 0) {
        const int i = blockIdx.x * 32 + lane;
        const float xv = nx[lane];
        fz_q8(xv * wn[i], i, oq, od, os);
        const float s2 = warp_sum(xv * xv);
        if (lane == 0) atomicAdd(ss_out, s2);
    }
}

// Sparse down projection (as llmrq_down_sparse_lq4_64) where each block finds its own active
// neurons (|h| >= rms(h) * thresh_mul) in its neuron range; the last block of each 512-column
// slice then writes q8 of x * wn for that slice and adds its sum(x^2) to *ss_next (if wn).
// grid (D/512, splits), block 128.
KERNEL fz_down(const u8* __restrict__ wT, const float* __restrict__ h_buf, int F, const float* ss_h,
               float thresh_mul, int D, float* x, const float* wn, i8* oq, float* od, float* os,
               float* ss_next, int* cnt) {
    const int split = blockIdx.y, nsp = gridDim.y, cb = blockIdx.x;
    const int n0 = (int)((i64)F * split / nsp), n1 = (int)((i64)F * (split + 1) / nsp);
    const float thr = sqrtf(*ss_h / (float)F) * thresh_mul;
    __shared__ int li[512];
    __shared__ float lv[512];
    __shared__ int na;
    __shared__ float sm[8][512];
    __shared__ int last;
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
    const int w = tid >> 4, t16 = tid & 15, p = t16 >> 2, l0 = (t16 & 3) * 16;
    const i64 rb = (i64)(D / 512) * 272;
    const u8* wc = wT + (i64)cb * 272;
    float acc0[16], acc1[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
    float bias0 = 0.f, bias1 = 0.f;
    // two neurons per step, both loads issued before either is used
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
            fz_scale(2 * p, hdr.y, hdr.z, hdr.w, s0, m0);
            fz_scale(2 * p + 1, hdr.y, hdr.z, hdr.w, s1, m1);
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
        if (n) atomicAdd(x + cb * 512 + c, s);
    }
    if (!wn) return;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(cnt + cb, 1) == nsp - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    float s2 = 0.f;
    for (int k = 0; k < 4; ++k) {
        const int i = cb * 512 + k * 128 + tid;
        const float xv = __ldcg(x + i);
        fz_q8(xv * wn[i], i, oq, od, os);
        s2 += xv * xv;
    }
    s2 = block_sum(s2);
    if (tid == 0) {
        atomicAdd(ss_next, s2);
        cnt[cb] = 0;
    }
}

// Decode attention over the KV cache for one kv head and all FZ_G query heads that share it.
// grid (nkv, nsp), block 128: each warp walks its own positions with an online softmax (no block
// barriers in the loop), lane l owns dims 8l..8l+7 of every head (hd = 256), K/V rows are read as
// 128-byte lines. Partials (max, sum, unnormalized output) go to part_* per (head, split) for
// fz_attn_merge. kv_mode: 0 f16, 1 q8, 2 q4 (per-32 f16 scales).
// 8 values of a K or V row for this lane (dims 8l..8l+7), unscaled, plus their scale.
// q4 nibbles become floats by bit pattern: 0x4B000000 | n is the float 2^23 + n.
__device__ __forceinline__ float fz_kv8(int kv_mode, const __half* c, const i8* q, const __half* s, i64 base, int lane, float* f) {
    if (kv_mode == 2) {
        const u32 w = *reinterpret_cast<const u32*>(reinterpret_cast<const u8*>(q) + (base >> 1) + 4 * lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[2 * i] = __int_as_float(0x4B000000 | ((w >> (8 * i)) & 15u)) - 8388616.f;
            f[2 * i + 1] = __int_as_float(0x4B000000 | ((w >> (8 * i + 4)) & 15u)) - 8388616.f;
        }
        return __half2float(s[(base >> 5) + (lane >> 2)]);
    } else if (kv_mode == 1) {
        const uint2 w = *reinterpret_cast<const uint2*>(q + base + 8 * lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[i] = (float)(i8)((w.x >> (8 * i)) & 255u);
            f[4 + i] = (float)(i8)((w.y >> (8 * i)) & 255u);
        }
        return __half2float(s[(base >> 5) + (lane >> 2)]);
    } else {
        const uint4 w = *reinterpret_cast<const uint4*>(c + base + 8 * lane);
        const __half2* h2 = reinterpret_cast<const __half2*>(&w);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[2 * i] = __low2float(h2[i]);
            f[2 * i + 1] = __high2float(h2[i]);
        }
        return 1.f;
    }
}

// Raw K/V bytes of one position for this lane: q4 uses k.x / v.x, q8 k.xy / v.xy, f16 all of k / v.
struct FzRaw {
    uint4 k, v;
    float sk, sv;
};
__device__ __forceinline__ void fz_raw_load(int kv_mode, const __half* kc, const i8* kq, const __half* ks,
                                            const __half* vc, const i8* vq, const __half* vs,
                                            int p, int end, int nkv, int kh, int lane, FzRaw& r) {
    if (p >= end) return;
    const i64 base = ((i64)p * nkv + kh) * 256;
    if (kv_mode == 2) {
        r.k.x = *reinterpret_cast<const u32*>(reinterpret_cast<const u8*>(kq) + (base >> 1) + 4 * lane);
        r.v.x = *reinterpret_cast<const u32*>(reinterpret_cast<const u8*>(vq) + (base >> 1) + 4 * lane);
        r.sk = __half2float(ks[(base >> 5) + (lane >> 2)]);
        r.sv = __half2float(vs[(base >> 5) + (lane >> 2)]);
    } else if (kv_mode == 1) {
        const uint2 a = *reinterpret_cast<const uint2*>(kq + base + 8 * lane);
        const uint2 b = *reinterpret_cast<const uint2*>(vq + base + 8 * lane);
        r.k.x = a.x; r.k.y = a.y; r.v.x = b.x; r.v.y = b.y;
        r.sk = __half2float(ks[(base >> 5) + (lane >> 2)]);
        r.sv = __half2float(vs[(base >> 5) + (lane >> 2)]);
    } else {
        r.k = *reinterpret_cast<const uint4*>(kc + base + 8 * lane);
        r.v = *reinterpret_cast<const uint4*>(vc + base + 8 * lane);
        r.sk = 1.f;
        r.sv = 1.f;
    }
}
__device__ __forceinline__ void fz_raw_vals(int kv_mode, const uint4& w, float* f) {
    if (kv_mode == 2) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[2 * i] = __int_as_float(0x4B000000 | ((w.x >> (8 * i)) & 15u)) - 8388616.f;
            f[2 * i + 1] = __int_as_float(0x4B000000 | ((w.x >> (8 * i + 4)) & 15u)) - 8388616.f;
        }
    } else if (kv_mode == 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[i] = (float)(i8)((w.x >> (8 * i)) & 255u);
            f[4 + i] = (float)(i8)((w.y >> (8 * i)) & 255u);
        }
    } else {
        const __half2* h2 = reinterpret_cast<const __half2*>(&w);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[2 * i] = __low2float(h2[i]);
            f[2 * i + 1] = __high2float(h2[i]);
        }
    }
}
// One position into the G running softmaxes.
template <int G>
__device__ __forceinline__ void fz_attn_pos(int kv_mode, const FzRaw& r, const float (&qr)[G][8], float (&acc)[G][8],
                                            float (&mx)[G], float (&ls)[G]) {
    float kf[8], vf[8];
    fz_raw_vals(kv_mode, r.k, kf);
    fz_raw_vals(kv_mode, r.v, vf);
    float s[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float t = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) t = fmaf(qr[g][j], kf[j], t);
        s[g] = t * r.sk;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int g = 0; g < G; ++g) s[g] += __shfl_xor_sync(0xffffffff, s[g], o);
#pragma unroll
    for (int g = 0; g < G; ++g) {
        // rescale only when the running max moves (rare after the first positions)
        if (s[g] > mx[g]) {
            const float c = __expf(mx[g] - s[g]);
            mx[g] = s[g];
            ls[g] *= c;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[g][j] *= c;
        }
        const float w = __expf(s[g] - mx[g]);
        ls[g] += w;
        const float wv = w * r.sv;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[g][j] = fmaf(wv, vf[j], acc[g][j]);
    }
}

template <int G>
__device__ __forceinline__ void fz_attn_dec_t(const float* __restrict__ q, int kv_mode, const __half* kc, const __half* vc,
                                              const i8* kq, const __half* ks, const i8* vq, const __half* vs,
                                              const int* dpos, int nkv, float scale,
                                              float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
    const int hd = 256;
    const int n = *dpos + 1;
    const int kh = blockIdx.x, sp = blockIdx.y, nsp = gridDim.y;
    const int start = (int)((i64)n * sp / nsp), end = (int)((i64)n * (sp + 1) / nsp);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float qr[G][8], acc[G][8], mx[G], ls[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        mx[g] = NEG_INF;
        ls[g] = 0.f;
        const float4 a = *reinterpret_cast<const float4*>(q + (i64)(kh * G + g) * hd + 8 * lane);
        const float4 b = *reinterpret_cast<const float4*>(q + (i64)(kh * G + g) * hd + 8 * lane + 4);
        qr[g][0] = a.x * scale; qr[g][1] = a.y * scale; qr[g][2] = a.z * scale; qr[g][3] = a.w * scale;
        qr[g][4] = b.x * scale; qr[g][5] = b.y * scale; qr[g][6] = b.z * scale; qr[g][7] = b.w * scale;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[g][j] = 0.f;
    }
    // positions in steps of 4 (one per warp), two per round; the raw bytes of the next round's
    // two are loaded before this round's are used, so 4 rows per warp are in flight
    FzRaw r0, r1, n0, n1;
    int p = start + warp;
    fz_raw_load(kv_mode, kc, kq, ks, vc, vq, vs, p, end, nkv, kh, lane, r0);
    fz_raw_load(kv_mode, kc, kq, ks, vc, vq, vs, p + 4, end, nkv, kh, lane, r1);
    for (; p < end; p += 8) {
        fz_raw_load(kv_mode, kc, kq, ks, vc, vq, vs, p + 8, end, nkv, kh, lane, n0);
        fz_raw_load(kv_mode, kc, kq, ks, vc, vq, vs, p + 12, end, nkv, kh, lane, n1);
        fz_attn_pos<G>(kv_mode, r0, qr, acc, mx, ls);
        if (p + 4 < end) fz_attn_pos<G>(kv_mode, r1, qr, acc, mx, ls);
        r0 = n0;
        r1 = n1;
    }
    // combine the 4 warps
    __shared__ float sm_m[4][G], sm_l[4][G];
    __shared__ float sm_o[4][G][256];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (lane == 0) {
            sm_m[warp][g] = mx[g];
            sm_l[warp][g] = ls[g];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) sm_o[warp][g][8 * lane + j] = acc[g][j];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < G * hd; e += blockDim.x) {
        const int g = e / hd, d = e % hd;
        float M = NEG_INF;
        for (int w = 0; w < 4; ++w)
            if (sm_l[w][g] > 0.f) M = fmaxf(M, sm_m[w][g]);
        float L = 0.f, O = 0.f;
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w][g] > 0.f) {
                const float f = __expf(sm_m[w][g] - M);
                L += sm_l[w][g] * f;
                O += sm_o[w][g][d] * f;
            }
        }
        const int idx = (kh * G + g) * nsp + sp;
        part_o[(i64)idx * hd + d] = O;
        if (d == 0) {
            part_m[idx] = M;
            part_l[idx] = L;
        }
    }
}

KERNEL fz_attn_dec4(const float* __restrict__ q, int kv_mode, const __half* kc, const __half* vc, const i8* kq, const __half* ks, const i8* vq, const __half* vs, const int* dpos, int nkv, float scale, float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
    fz_attn_dec_t<4>(q, kv_mode, kc, vc, kq, ks, vq, vs, dpos, nkv, scale, part_m, part_l, part_o);
}
KERNEL fz_attn_dec6(const float* __restrict__ q, int kv_mode, const __half* kc, const __half* vc, const i8* kq, const __half* ks, const i8* vq, const __half* vs, const int* dpos, int nkv, float scale, float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
    fz_attn_dec_t<6>(q, kv_mode, kc, vc, kq, ks, vq, vs, dpos, nkv, scale, part_m, part_l, part_o);
}
KERNEL fz_attn_dec8(const float* __restrict__ q, int kv_mode, const __half* kc, const __half* vc, const i8* kq, const __half* ks, const i8* vq, const __half* vs, const int* dpos, int nkv, float scale, float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
    fz_attn_dec_t<8>(q, kv_mode, kc, vc, kq, ks, vq, vs, dpos, nkv, scale, part_m, part_l, part_o);
}

// ---------------------------------------------------------------- fz_attn_rows: q4 KV attention
// R query rows against one kv head's q4 cache (hd = 256). A row is (head, node): decode uses the G
// heads of a kv head (node 0); tree verification uses one head and the M tree nodes, node m seeing the
// prefix plus the tree slots of its own path. grid (blocks, nsp), block 128.
// K pass: each lane scores two positions for all rows (no shuffles; q from shared memory).
// V pass: lanes own 8 output dims each and walk the round's positions with the weights in shared memory.
// Partials per (node, head, split): idx = (node * nh + head) * nsp + split.
__device__ __forceinline__ u32 fz_w4(const uint4& w, int i) { return i == 0 ? w.x : (i == 1 ? w.y : (i == 2 ? w.z : w.w)); }
__device__ __forceinline__ float fz_h(const uint4& w, int c) {
    const u32 x = fz_w4(w, c >> 1);
    return __half2float(__ushort_as_half((unsigned short)((c & 1) ? (x >> 16) : (x & 0xffffu))));
}
__device__ __forceinline__ float fz_nib(u32 w, int e) { return __int_as_float(0x4B000000 | ((w >> (4 * e)) & 15u)) - 8388616.f; }

template <int R>
__device__ __forceinline__ void fz_attn_rows_t(const float* __restrict__ q, const i8* kq, const __half* ks, const i8* vq,
                                               const __half* vs, const int* dpos, int pos0, u64 par, int ntree, int nh,
                                               int nkv, int hmul, int kdiv, int hstep, int nstep, float scale,
                                               float* __restrict__ part_m, float* __restrict__ part_l,
                                               float* __restrict__ part_o) {
    const int hd = 256;
    const int bx = blockIdx.x, sp = blockIdx.y, nsp = gridDim.y;
    const int hb = bx * hmul, kh = bx / kdiv;
    const int npre = dpos ? *dpos + 1 : pos0;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // short contexts use fewer splits (at least 128 positions each); the rest report empty partials
    const int ne = max(1, min(nsp, (npre + 127) / 128));
    if (sp >= ne) {
        for (int r = tid; r < R; r += 128) {
            const int idx = ((r * nstep) * nh + hb + r * hstep) * nsp + sp;
            part_m[idx] = NEG_INF;
            part_l[idx] = 0.f;
        }
        return;
    }
    const int start = (int)((i64)npre * sp / ne), len = (int)((i64)npre * (sp + 1) / ne) - start;
    const int cnt = len + (sp == ne - 1 ? ntree : 0);
    __shared__ float4 qs[R][64];
    __shared__ float ws[4][R][64];
    __shared__ float so[R][256];
    __shared__ u32 anc[R];
    __shared__ float sm_m[4][R], sm_l[4][R], fM[R], fL[R];
    for (int e = tid; e < R * 64; e += 128) {
        const int r = e >> 6, i = e & 63;
        const float4 v = reinterpret_cast<const float4*>(q + ((i64)(r * nstep) * nh + hb + r * hstep) * hd)[i];
        qs[r][i] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
    }
    for (int e = tid; e < R * 256; e += 128) so[e >> 8][e & 255] = 0.f;
    if (tid < R) {
        const int node = tid * nstep;
        u32 b = 1u << node;
        for (int a = node; a != 0;) {
            a = NIB(par, a);
            b |= 1u << a;
        }
        anc[tid] = b;
    }
    __syncthreads();
    const u8* kb = reinterpret_cast<const u8*>(kq);
    const u8* vb = reinterpret_cast<const u8*>(vq);
    float acc[R][8], mx[R], ls[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        mx[r] = NEG_INF;
        ls[r] = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[r][j] = 0.f;
    }
    for (int r0 = warp * 64; r0 < cnt; r0 += 256) {
        // ---- K: positions r0 + lane and r0 + 32 + lane (clamped to a real row, masked below)
        const int i0 = r0 + lane, i1 = r0 + 32 + lane;
        const i64 b0 = ((i64)(start + min(i0, cnt - 1)) * nkv + kh) * hd;
        const i64 b1 = ((i64)(start + min(i1, cnt - 1)) * nkv + kh) * hd;
        const uint4 sk0 = *reinterpret_cast<const uint4*>(ks + (b0 >> 5));
        const uint4 sk1 = *reinterpret_cast<const uint4*>(ks + (b1 >> 5));
        float s0[R], s1[R];
#pragma unroll
        for (int r = 0; r < R; ++r) { s0[r] = 0.f; s1[r] = 0.f; }
#pragma unroll 2
        for (int c = 0; c < 8; ++c) {
            const uint4 w0 = *reinterpret_cast<const uint4*>(kb + (b0 >> 1) + 16 * c);
            const uint4 w1 = *reinterpret_cast<const uint4*>(kb + (b1 >> 1) + 16 * c);
            float t0[R], t1[R];
#pragma unroll
            for (int r = 0; r < R; ++r) { t0[r] = 0.f; t1[r] = 0.f; }
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const u32 x0 = fz_w4(w0, wi), x1 = fz_w4(w1, wi);
                float f0[8], f1[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) { f0[e] = fz_nib(x0, e); f1[e] = fz_nib(x1, e); }
                const int d4 = c * 8 + wi * 2;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float4 qa = qs[r][d4], qb = qs[r][d4 + 1];
                    t0[r] += f0[0] * qa.x + f0[1] * qa.y + f0[2] * qa.z + f0[3] * qa.w + f0[4] * qb.x + f0[5] * qb.y + f0[6] * qb.z + f0[7] * qb.w;
                    t1[r] += f1[0] * qa.x + f1[1] * qa.y + f1[2] * qa.z + f1[3] * qa.w + f1[4] * qb.x + f1[5] * qb.y + f1[6] * qb.z + f1[7] * qb.w;
                }
            }
            const float c0 = fz_h(sk0, c), c1 = fz_h(sk1, c);
#pragma unroll
            for (int r = 0; r < R; ++r) { s0[r] = fmaf(c0, t0[r], s0[r]); s1[r] = fmaf(c1, t1[r], s1[r]); }
        }
        // ---- masks and the online softmax (the warp max is the same on every lane)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (i0 >= cnt || (i0 >= len && !((anc[r] >> (i0 - len)) & 1u))) s0[r] = NEG_INF;
            if (i1 >= cnt || (i1 >= len && !((anc[r] >> (i1 - len)) & 1u))) s1[r] = NEG_INF;
            float wm = fmaxf(s0[r], s1[r]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffff, wm, o));
            if (wm > mx[r]) {
                const float c = mx[r] == NEG_INF ? 0.f : __expf(mx[r] - wm);
                mx[r] = wm;
                ls[r] *= c;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[r][j] *= c;
            }
            const float w0 = s0[r] == NEG_INF ? 0.f : __expf(s0[r] - mx[r]);
            const float w1 = s1[r] == NEG_INF ? 0.f : __expf(s1[r] - mx[r]);
            ls[r] += w0 + w1;
            ws[warp][r][lane] = w0;
            ws[warp][r][32 + lane] = w1;
        }
        __syncwarp();
        // ---- V: lane owns dims 8 * lane .. + 7
        const int nv = min(64, cnt - r0);
        for (int u = 0; u < nv; u += 4) {
            u32 xv[4];
            float sv[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const i64 b = ((i64)(start + r0 + min(u + k, nv - 1)) * nkv + kh) * hd;
                xv[k] = *reinterpret_cast<const u32*>(vb + (b >> 1) + 4 * lane);
                sv[k] = u + k < nv ? __half2float(vs[(b >> 5) + (lane >> 2)]) : 0.f;
            }
            float f[4][8];
#pragma unroll
            for (int k = 0; k < 4; ++k)
#pragma unroll
                for (int e = 0; e < 8; ++e) f[k][e] = fz_nib(xv[k], e);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float4 w4 = *reinterpret_cast<const float4*>(&ws[warp][r][u]);
                const float wv[4] = {w4.x * sv[0], w4.y * sv[1], w4.z * sv[2], w4.w * sv[3]};
#pragma unroll
                for (int k = 0; k < 4; ++k)
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[r][j] = fmaf(wv[k], f[k][j], acc[r][j]);
            }
        }
        __syncwarp();
    }
    // ---- combine the 4 warps
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float l = warp_sum(ls[r]);
        if (lane == 0) {
            sm_m[warp][r] = mx[r];
            sm_l[warp][r] = l;
        }
    }
    __syncthreads();
    if (tid < R) {
        float M = NEG_INF, L = 0.f;
        for (int w = 0; w < 4; ++w)
            if (sm_l[w][tid] > 0.f) M = fmaxf(M, sm_m[w][tid]);
        for (int w = 0; w < 4; ++w)
            if (sm_l[w][tid] > 0.f) L += sm_l[w][tid] * __expf(sm_m[w][tid] - M);
        fM[tid] = M;
        fL[tid] = L;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (sm_l[warp][r] > 0.f) {
            const float f = __expf(mx[r] - fM[r]);
#pragma unroll
            for (int j = 0; j < 8; ++j) atomicAdd(&so[r][8 * lane + j], acc[r][j] * f);
        }
    }
    __syncthreads();
    for (int e = tid; e < R * 256; e += 128) {
        const int r = e >> 8, d = e & 255;
        const int idx = ((r * nstep) * nh + hb + r * hstep) * nsp + sp;
        part_o[(i64)idx * hd + d] = so[r][d];
        if (d == 0) {
            part_m[idx] = fM[r];
            part_l[idx] = fL[r];
        }
    }
}
KERNEL fz_attn_rows1(const float* __restrict__ q, const i8* kq, const __half* ks, const i8* vq, const __half* vs, const int* dpos, int pos0, u64 par, int ntree, int nh, int nkv, int hmul, int kdiv, int hstep, int nstep, float scale, float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
    fz_attn_rows_t<1>(q, kq, ks, vq, vs, dpos, pos0, par, ntree, nh, nkv, hmul, kdiv, hstep, nstep, scale, part_m, part_l, part_o);
}
KERNEL fz_attn_rows2(const float* __restrict__ q, const i8* kq, const __half* ks, const i8* vq, const __half* vs, const int* dpos, int pos0, u64 par, int ntree, int nh, int nkv, int hmul, int kdiv, int hstep, int nstep, float scale, float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
    fz_attn_rows_t<2>(q, kq, ks, vq, vs, dpos, pos0, par, ntree, nh, nkv, hmul, kdiv, hstep, nstep, scale, part_m, part_l, part_o);
}
KERNEL fz_attn_rows3(const float* __restrict__ q, const i8* kq, const __half* ks, const i8* vq, const __half* vs, const int* dpos, int pos0, u64 par, int ntree, int nh, int nkv, int hmul, int kdiv, int hstep, int nstep, float scale, float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
    fz_attn_rows_t<3>(q, kq, ks, vq, vs, dpos, pos0, par, ntree, nh, nkv, hmul, kdiv, hstep, nstep, scale, part_m, part_l, part_o);
}
KERNEL fz_attn_rows4(const float* __restrict__ q, const i8* kq, const __half* ks, const i8* vq, const __half* vs, const int* dpos, int pos0, u64 par, int ntree, int nh, int nkv, int hmul, int kdiv, int hstep, int nstep, float scale, float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
    fz_attn_rows_t<4>(q, kq, ks, vq, vs, dpos, pos0, par, ntree, nh, nkv, hmul, kdiv, hstep, nstep, scale, part_m, part_l, part_o);
}
KERNEL fz_attn_rows5(const float* __restrict__ q, const i8* kq, const __half* ks, const i8* vq, const __half* vs, const int* dpos, int pos0, u64 par, int ntree, int nh, int nkv, int hmul, int kdiv, int hstep, int nstep, float scale, float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
    fz_attn_rows_t<5>(q, kq, ks, vq, vs, dpos, pos0, par, ntree, nh, nkv, hmul, kdiv, hstep, nstep, scale, part_m, part_l, part_o);
}
KERNEL fz_attn_rows6(const float* __restrict__ q, const i8* kq, const __half* ks, const i8* vq, const __half* vs, const int* dpos, int pos0, u64 par, int ntree, int nh, int nkv, int hmul, int kdiv, int hstep, int nstep, float scale, float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
    fz_attn_rows_t<6>(q, kq, ks, vq, vs, dpos, pos0, par, ntree, nh, nkv, hmul, kdiv, hstep, nstep, scale, part_m, part_l, part_o);
}
KERNEL fz_attn_rows7(const float* __restrict__ q, const i8* kq, const __half* ks, const i8* vq, const __half* vs, const int* dpos, int pos0, u64 par, int ntree, int nh, int nkv, int hmul, int kdiv, int hstep, int nstep, float scale, float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
    fz_attn_rows_t<7>(q, kq, ks, vq, vs, dpos, pos0, par, ntree, nh, nkv, hmul, kdiv, hstep, nstep, scale, part_m, part_l, part_o);
}
KERNEL fz_attn_rows8(const float* __restrict__ q, const i8* kq, const __half* ks, const i8* vq, const __half* vs, const int* dpos, int pos0, u64 par, int ntree, int nh, int nkv, int hmul, int kdiv, int hstep, int nstep, float scale, float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
    fz_attn_rows_t<8>(q, kq, ks, vq, vs, dpos, pos0, par, ntree, nh, nkv, hmul, kdiv, hstep, nstep, scale, part_m, part_l, part_o);
}

// ---------------------------------------------------------------- fz_attn_tc: tree attention on Tensor Cores
// Tree verification over a q4 KV cache: one block per (kv head, split) takes all R = M * G query rows
// (row = node * G + head-in-group, up to 48 = 3 warps of 16) so each K/V tile is dequantized once for
// every row. K/V tiles of 32 positions go to fp16 shared memory (q4 -> half by bit pattern); the next
// tile's raw bytes are loaded into registers while the current one runs through mma.sync m16n8k16
// (S = Q K^T, online exp2 softmax with the tree mask, O += P V), as in q35_flash256_h.
// Same partials as q35_attn_tree_split (m in natural-log units) for q35_attn_tree_merge.
// grid (nkv, nsp), block 128, dynamic smem (64 + 2 * 32) * 264 * 2 = 67584 B.
__device__ __forceinline__ void fz_q4_h8(u32 w, __half2 sc, __half2* out) {
    const __half2 off = __float2half2_rn(1032.f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const u32 b = w >> (8 * i);
        const u32 x = (b & 0xFu) | ((b & 0xF0u) << 12) | 0x64006400u;
        out[i] = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&x), off), sc);
    }
}

template <int BN>
__device__ __forceinline__ void fz_attn_tc_t(const float* __restrict__ q, const i8* kq, const __half* ks, const i8* vq, const __half* vs,
                  int pos0, u64 par, int M, int nh, int nkv, int G, float scale_log2, int qrows,
                  float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
    constexpr int D = 256, LD = D + 8, NP = BN * 8 / 128;  // 16-byte pieces per thread per tile
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* sQ = reinterpret_cast<__half*>(smem_raw);
    __half* sK = sQ + qrows * LD;
    __half* sV = sK + BN * LD;
    __shared__ u32 anc[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kh = blockIdx.x, sp = blockIdx.y, nsp = gridDim.y;
    const int R = M * G;
    const int ne = max(1, min(nsp, (pos0 + 255) / 256));
    if (sp >= ne) {
        for (int r = tid; r < R; r += 128) {
            const int idx = ((r / G) * nh + kh * G + r % G) * nsp + sp;
            part_m[idx] = NEG_INF;
            part_l[idx] = 0.f;
        }
        return;
    }
    const int start = (int)((i64)pos0 * sp / ne), len = (int)((i64)pos0 * (sp + 1) / ne) - start;
    const int cnt = len + (sp == ne - 1 ? M : 0);
    const u8* kb8 = reinterpret_cast<const u8*>(kq);
    const u8* vb8 = reinterpret_cast<const u8*>(vq);

    for (int i = tid; i < qrows * (D / 4); i += 128) {
        const int r = i / (D / 4), c = (i % (D / 4)) * 4;
        __half2* dst = reinterpret_cast<__half2*>(&sQ[r * LD + c]);
        if (r < R) {
            const float4 v = *reinterpret_cast<const float4*>(q + ((i64)(r / G) * nh + kh * G + r % G) * D + c);
            dst[0] = __floats2half2_rn(v.x, v.y);
            dst[1] = __floats2half2_rn(v.z, v.w);
        } else {
            dst[0] = __floats2half2_rn(0.f, 0.f);
            dst[1] = __floats2half2_rn(0.f, 0.f);
        }
    }
    if (tid < M) {
        u32 b = 1u << tid;
        for (int a = tid; a != 0;) {
            a = NIB(par, a);
            b |= 1u << a;
        }
        anc[tid] = b;
    }

    // raw bytes of one tile: thread t holds 16-byte pieces u = t and t + 128 (row u / 8, dims (u % 8) * 32 ..)
    uint4 rk[NP], rv[NP];
    float sk[NP], sv[NP];
    auto load_raw = [&](int j) {
#pragma unroll
        for (int k = 0; k < NP; ++k) {
            const int u = tid + 128 * k, row = u >> 3, grp = u & 7, i = j * BN + row;
            if (i < cnt) {
                const i64 base = ((i64)(start + i) * nkv + kh) * D;
                rk[k] = *reinterpret_cast<const uint4*>(kb8 + (base >> 1) + grp * 16);
                rv[k] = *reinterpret_cast<const uint4*>(vb8 + (base >> 1) + grp * 16);
                sk[k] = __half2float(ks[(base >> 5) + grp]);
                sv[k] = __half2float(vs[(base >> 5) + grp]);
            } else {
                rk[k] = make_uint4(0, 0, 0, 0);
                rv[k] = make_uint4(0, 0, 0, 0);
                sk[k] = 0.f;
                sv[k] = 0.f;
            }
        }
    };

    float o[D / 8][4];
#pragma unroll
    for (int i = 0; i < D / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;
    const int wr0 = warp * 16 + (lane >> 2), wr1 = wr0 + 8;
    const bool act = warp * 16 < R;
    const int ntile = (cnt + BN - 1) / BN;
    load_raw(0);
    __syncthreads();
    for (int j = 0; j < ntile; ++j) {
#pragma unroll
        for (int k = 0; k < NP; ++k) {
            const int u = tid + 128 * k, row = u >> 3, grp = u & 7;
            const __half2 hk = __float2half2_rn(sk[k]), hv = __float2half2_rn(sv[k]);
            __half2 tk[16], tv[16];
            fz_q4_h8(rk[k].x, hk, tk);
            fz_q4_h8(rk[k].y, hk, tk + 4);
            fz_q4_h8(rk[k].z, hk, tk + 8);
            fz_q4_h8(rk[k].w, hk, tk + 12);
            fz_q4_h8(rv[k].x, hv, tv);
            fz_q4_h8(rv[k].y, hv, tv + 4);
            fz_q4_h8(rv[k].z, hv, tv + 8);
            fz_q4_h8(rv[k].w, hv, tv + 12);
            uint4* dk = reinterpret_cast<uint4*>(&sK[row * LD + grp * 32]);
            uint4* dv = reinterpret_cast<uint4*>(&sV[row * LD + grp * 32]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                dk[e] = *reinterpret_cast<const uint4*>(&tk[4 * e]);
                dv[e] = *reinterpret_cast<const uint4*>(&tv[4 * e]);
            }
        }
        __syncthreads();
        if (j + 1 < ntile) load_raw(j + 1);
        if (act) {
            constexpr int NT = BN / 8;
            float s[NT][4];
#pragma unroll
            for (int i = 0; i < NT; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < D / 16; ++kk) {
                u32 qa[4];
                ldsm_x4(qa, &sQ[(warp * 16 + (lane & 15)) * LD + kk * 16 + (lane >> 4) * 8]);
#pragma unroll
                for (int np = 0; np < NT / 2; ++np) {
                    u32 kb[4];
                    ldsm_x4(kb, &sK[(np * 16 + (lane & 7) + (lane >> 4) * 8) * LD + kk * 16 + ((lane >> 3) & 1) * 8]);
                    mma_h(s[2 * np], qa, kb[0], kb[1]);
                    mma_h(s[2 * np + 1], qa, kb[2], kb[3]);
                }
            }
            // mask: keys past the end, and tree slots off this row's path
            const bool edge = j * BN + BN > len;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = j * BN + nt * 8 + 2 * (lane & 3) + (e & 1);
                    const int row = e < 2 ? wr0 : wr1;
                    bool off = row >= R;
                    if (edge && !off) off = i >= cnt || (i >= len && !((anc[row / G] >> (i - len)) & 1u));
                    s[nt][e] = off ? NEG_INF : s[nt][e] * scale_log2;
                }
            float mx0 = m0, mx1 = m1;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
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
            for (int nt = 0; nt < NT; ++nt) {
                s[nt][0] = exp2f(s[nt][0] - r0); s[nt][1] = exp2f(s[nt][1] - r0);
                s[nt][2] = exp2f(s[nt][2] - r1); s[nt][3] = exp2f(s[nt][3] - r1);
                ps0 += s[nt][0] + s[nt][1];
                ps1 += s[nt][2] + s[nt][3];
            }
            l0 = l0 * a0 + ps0;
            l1 = l1 * a1 + ps1;
            m0 = mx0;
            m1 = mx1;
#pragma unroll
            for (int i = 0; i < D / 8; ++i) {
                o[i][0] *= a0; o[i][1] *= a0;
                o[i][2] *= a1; o[i][3] *= a1;
            }
#pragma unroll
            for (int kk = 0; kk < BN / 16; ++kk) {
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
        __syncthreads();
    }
    if (!act) return;
    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    const int idx0 = wr0 < R ? ((wr0 / G) * nh + kh * G + wr0 % G) * nsp + sp : -1;
    const int idx1 = wr1 < R ? ((wr1 / G) * nh + kh * G + wr1 % G) * nsp + sp : -1;
    if ((lane & 3) == 0) {
        if (idx0 >= 0) { part_m[idx0] = m0 == NEG_INF ? NEG_INF : m0 * 0.69314718f; part_l[idx0] = l0; }
        if (idx1 >= 0) { part_m[idx1] = m1 == NEG_INF ? NEG_INF : m1 * 0.69314718f; part_l[idx1] = l1; }
    }
#pragma unroll
    for (int dt = 0; dt < D / 8; ++dt) {
        const int col = dt * 8 + 2 * (lane & 3);
        if (idx0 >= 0) *reinterpret_cast<float2*>(&part_o[(i64)idx0 * D + col]) = make_float2(o[dt][0], o[dt][1]);
        if (idx1 >= 0) *reinterpret_cast<float2*>(&part_o[(i64)idx1 * D + col]) = make_float2(o[dt][2], o[dt][3]);
    }
}
KERNEL fz_attn_tc32(const float* __restrict__ q, const i8* kq, const __half* ks, const i8* vq, const __half* vs, int pos0, u64 par, int M, int nh, int nkv, int G, float scale_log2, int qrows, float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
    fz_attn_tc_t<32>(q, kq, ks, vq, vs, pos0, par, M, nh, nkv, G, scale_log2, qrows, part_m, part_l, part_o);
}
KERNEL fz_attn_tc16(const float* __restrict__ q, const i8* kq, const __half* ks, const i8* vq, const __half* vs, int pos0, u64 par, int M, int nh, int nkv, int G, float scale_log2, int qrows, float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
    fz_attn_tc_t<16>(q, kq, ks, vq, vs, pos0, par, M, nh, nkv, G, scale_log2, qrows, part_m, part_l, part_o);
}
