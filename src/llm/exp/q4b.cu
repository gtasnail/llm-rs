
// ================================================================ experiment `q4batch`
// Batched prompt reading for qwen4 (exp/q4b.rs): M tokens per pass instead of one. Weights are
// read once per M tokens: the dense matrices as fp16 strips through cuBLAS (as qwen35 prefill),
// the routed experts by expert (every token routed to expert e is one column of e's GEMV, so an
// expert in host memory crosses PCIe once per pass). The recurrences (DeltaNet conv / state, the
// n-gram conv) loop over the M tokens inside one kernel. Activations: [M, ...] row-major.

// token rows e [M, D] -> the hc identical streams res [M, hc, D]. grid (D/256, hc, M).
KERNEL q4b_embed(const float* e, int D, int hc, float* res) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    res[((i64)blockIdx.z * hc + blockIdx.y) * D + i] = e[(i64)blockIdx.z * D + i];
}

// Mixer step 1 for M tokens: RMSNorm of each stream * w -> xn (fp32) and xh (fp16). grid (hc, M).
KERNEL q4b_hc_norm(const float* x, const float* w, int D, int hc, float eps, float* xn, __half* xh) {
    const i64 base = ((i64)blockIdx.y * hc + blockIdx.x) * D;
    const float* wr = w + (i64)blockIdx.x * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += x[base + i] * x[base + i];
    const float r = rsqrtf(block_sum(ss) / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = x[base + i] * r * wr[i];
        xn[base + i] = v;
        xh[base + i] = __float2half(v);
    }
}

// step 2: li [M, ldl] (nlo, then hc inject values if inject) -> lo = silu(li[:nlo] * scale)
// fp16 [M, nlo], inject [M, hc]. grid M.
KERNEL q4b_hc_lo(const float* li, int ldl, int nlo, int hc, float scale, __half* lo, float* inject) {
    const int m = blockIdx.x;
    const float* l = li + (i64)m * ldl;
    for (int i = threadIdx.x; i < nlo; i += blockDim.x) lo[(i64)m * nlo + i] = __float2half(silu(l[i] * scale));
    if (inject && threadIdx.x < hc) inject[(i64)m * hc + threadIdx.x] = l[nlo + threadIdx.x] * scale;
}

// step 3: mixed = mean_s xn * sigmoid(gate): fp32, fp16 and q8 [M, D]. grid (D/256, M).
KERNEL q4b_hc_mix(const float* xn, const float* gate, int D, int hc, float* mixed, __half* mh, i8* mq, float* md) {
    const int m = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool ok = i < D;
    const i64 b = (i64)m * hc * D;
    float v = 0.f;
    if (ok) {
        for (int s = 0; s < hc; ++s) v += xn[b + (i64)s * D + i] * sigm(gate[b + (i64)s * D + i]);
        v /= hc;
        mixed[(i64)m * D + i] = v;
        mh[(i64)m * D + i] = __float2half(v);
    }
    q8_put(v, ok, (i64)m * D + i, mq, md);
}

// res[m, s, i] += out[m, i] * 2 sigmoid(inject[m, s]). grid (D/256, hc, M).
KERNEL q4b_hc_combine(float* res, const float* out, const float* inject, int D, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    const int s = blockIdx.y, m = blockIdx.z;
    res[((i64)m * hc + s) * D + i] += out[(i64)m * D + i] * 2.f * sigm(inject[(i64)m * hc + s]);
}

// DeltaNet causal conv over M tokens: x rows of stride ldx (the first C values are q|k|v),
// state [3, C] (oldest first), w [C, 4]; out [M, C] = silu(conv). One thread per channel.
KERNEL q4b_gdn_conv(const float* x, int ldx, float* state, const float* w, int C, int M, float* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = state[c], s1 = state[C + c], s2 = state[2 * C + c];
    const float* wc = w + (i64)c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    for (int m = 0; m < M; ++m) {
        const float xc = x[(i64)m * ldx + c];
        out[(i64)m * C + c] = silu(w0 * s0 + w1 * s1 + w2 * s2 + w3 * xc);
        s0 = s1;
        s1 = s2;
        s2 = xc;
    }
    state[c] = s0;
    state[C + c] = s1;
    state[2 * C + c] = s2;
}

// DeltaNet recurrence over M tokens (the q4_gdn_step math). Rows j of a head's state are
// independent given q, k, v, so block (h, y) owns rows y*32 .. y*32+31 in registers (4 warps x
// 8 rows, 4 values per lane) and loops over the tokens. grid (nv, S/32), block 128; S = 128.
// conv [M, C]: q (nk*S) | k (nk*S) | v (nv*S); ba [M, 2 nv]; out [M, nv*S].
KERNEL q4b_gdn_step(const float* conv, int C, const float* ba, const float* dt_bias, const float* ssm_a, float* state, float* out,
                    int nk, int nv, int M, float eps) {
    constexpr int S = 128;
    const int h = blockIdx.x, kh = h % nk, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int j0 = blockIdx.y * 32 + warp * 8;
    __shared__ float q[S], k[S];
    float* st = state + (i64)h * S * S;
    float sv[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int u = 0; u < 4; ++u) sv[r][u] = st[(i64)(j0 + r) * S + lane + 32 * u];
    const float scale = rsqrtf((float)S), dtb = dt_bias[h], aa = ssm_a[h];
    for (int m = 0; m < M; ++m) {
        const float* x = conv + (i64)m * C;
        const float qv = x[kh * S + t], kv = x[nk * S + kh * S + t];
        const float qs = block_sum(qv * qv);
        const float ks = block_sum(kv * kv);
        q[t] = qv * rsqrtf(qs + eps);
        k[t] = kv * rsqrtf(ks + eps);
        __syncthreads();
        const float* bm = ba + (i64)m * 2 * nv;
        const float decay = __expf(softplus(bm[nv + h] + dtb) * aa);
        const float beta = sigm(bm[h]);
        float kk[4], qq[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            kk[u] = k[lane + 32 * u];
            qq[u] = q[lane + 32 * u];
        }
        const float* v = x + 2 * nk * S + h * S;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float dk = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                sv[r][u] *= decay;
                dk += sv[r][u] * kk[u];
            }
            dk = warp_sum(dk);
            const float delta = (v[j0 + r] - dk) * beta;
            float o = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                sv[r][u] += kk[u] * delta;
                o += sv[r][u] * qq[u];
            }
            o = warp_sum(o);
            if (lane == 0) out[(i64)m * nv * S + h * S + j0 + r] = o * scale;
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int u = 0; u < 4; ++u) st[(i64)(j0 + r) * S + lane + 32 * u] = sv[r][u];
}

// DeltaNet output norm for M tokens: RMSNorm(o) * w * sigmoid(z) -> fp16. z = row m of zsrc
// (stride ldz) from column z0. grid (nv, M), block S.
KERNEL q4b_gated_norm(const float* o, const float* zsrc, int ldz, int z0, const float* w, int nv, int S, float eps, __half* out) {
    const int h = blockIdx.x, m = blockIdx.y, t = threadIdx.x;
    const i64 i = (i64)m * nv * S + h * S + t;
    const float x = o[i];
    const float r = rsqrtf(block_sum(x * x) / S + eps);
    out[i] = __float2half(x * r * w[t] * sigm(zsrc[(i64)m * ldz + z0 + h * S + t]));
}

// n-gram block (PLE), part 1, for M tokens at positions pos0..: per (stream s, token m) the gate
// from res (before the block) and kv = key [hc*D] | value [D] per token (stride (hc+1)*D);
// writes g = value * gate and n = RMSNorm(g) * nc ([M, hc*D] each). grid (hc, M), block 256.
KERNEL q4b_ple_a(const float* kv, const float* res, const float* nk, const float* nq, const float* nc, int D, int hc, float eps,
                 float* gout, float* nout) {
    const int s = blockIdx.x, m = blockIdx.y;
    const i64 W = (i64)hc * D, base = (i64)s * D;
    const float* key = kv + (i64)m * (W + D) + base;
    const float* val = kv + (i64)m * (W + D) + W;
    const float* rr = res + (i64)m * W + base;
    float sk = 0.f, sq = 0.f, sv = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sk += key[i] * key[i];
        sq += rr[i] * rr[i];
        sv += val[i] * val[i];
    }
    const float rk = rsqrtf(block_sum(sk) / D + eps);
    const float rq = rsqrtf(block_sum(sq) / D + eps);
    sv = block_sum(sv);
    float dot = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) dot += (key[i] * rk * nk[base + i]) * (rr[i] * rq * nq[base + i]);
    dot = block_sum(dot) * rsqrtf((float)D);
    const float sg = dot > 0.f ? 1.f : (dot < 0.f ? -1.f : 0.f);
    const float gate = sigm(sg * sqrtf(fmaxf(fabsf(dot), 1e-6f)));
    const float rg = rsqrtf(gate * gate * sv / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float g = val[i] * gate;
        gout[(i64)m * W + base + i] = g;
        nout[(i64)m * W + base + i] = g * rg * nc[base + i];
    }
}

// part 2: the dilated causal conv (taps t-9, t-6, t-3, t; earlier chunks from the ring hist
// [9, hc*D], slot = position % 9) and res += g + silu(conv). grid (hc*D/256, M).
KERNEL q4b_ple_b(const float* gin, const float* nin, const float* cw, const float* hist, float* res, int W, int pos0) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
    if (c >= W) return;
    const float* w = cw + (i64)c * 4;
    float conv = w[3] * nin[(i64)m * W + c];
    const int offs[3] = {9, 6, 3};
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int p = m - offs[j];
        const float x = p >= 0 ? nin[(i64)p * W + c] : hist[(i64)(((pos0 + p) % 9 + 9) % 9) * W + c];
        conv += w[j] * x;
    }
    res[(i64)m * W + c] += gin[(i64)m * W + c] + silu(conv);
}

// part 3: the last (up to 9) tokens' n into the ring. grid (W/256, min(M, 9)).
KERNEL q4b_ple_c(const float* nin, float* hist, int W, int pos0, int M) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= W) return;
    const int m = M - 1 - blockIdx.y;
    hist[(i64)((pos0 + m) % 9) * W + c] = nin[(i64)m * W + c];
}

// MoE router for M tokens (q4_router per token). grid M, block 256.
KERNEL q4b_router(const float* x, const float* w, const float* wsh, int D, int E, int k, int* ids, float* wts, float* shg) {
    __shared__ float lg[512];
    const int m = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31, nw = blockDim.x >> 5;
    const float* xm = x + (i64)m * D;
    for (int e = warp; e <= E; e += nw) {
        const float* r = e < E ? w + (i64)e * D : wsh;
        float d = 0.f;
        for (int i = lane; i < D; i += 32) d += r[i] * xm[i];
        d = warp_sum(d);
        if (lane == 0) {
            if (e < E) lg[e] = d;
            else shg[m] = d;
        }
    }
    __syncthreads();
    // softmax max / sum over the block, then k rounds of a block argmax
    float mx = NEG_INF;
    for (int e = t; e < E; e += blockDim.x) mx = fmaxf(mx, lg[e]);
    mx = block_max(mx);
    float s = 0.f;
    for (int e = t; e < E; e += blockDim.x) {
        lg[e] = __expf(lg[e] - mx);
        s += lg[e];
    }
    s = block_sum(s);
    __shared__ float bv_s[32];
    __shared__ int bi_s[32];
    __shared__ float sel_w[16];
    __shared__ int sel_i[16];
    for (int j = 0; j < k; ++j) {
        float bv = -1.f;
        int bi = 0x7fffffff;
        for (int e = t; e < E; e += blockDim.x)
            if (lg[e] > bv || (lg[e] == bv && e < bi)) {
                bv = lg[e];
                bi = e;
            }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, bv, o);
            const int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            bv_s[warp] = bv;
            bi_s[warp] = bi;
        }
        __syncthreads();
        if (t == 0) {
            float b = bv_s[0];
            int i = bi_s[0];
            for (int q = 1; q < nw; ++q)
                if (bv_s[q] > b || (bv_s[q] == b && bi_s[q] < i)) {
                    b = bv_s[q];
                    i = bi_s[q];
                }
            sel_w[j] = b / s;
            sel_i[j] = i;
            lg[i] = -2.f;
        }
        __syncthreads();
    }
    if (t == 0) {
        float tot = 0.f;
        for (int j = 0; j < k; ++j) tot += sel_w[j];
        for (int j = 0; j < k; ++j) {
            ids[(i64)m * k + j] = sel_i[j];
            wts[(i64)m * k + j] = sel_w[j] / tot;
        }
    }
}

// Group the R = M*k routes by expert: off [E+1] (slot ranges), perm[slot] = route, inv[route] =
// slot. One block of 1024 threads (E <= 1024).
KERNEL q4b_moe_sort(const int* ids, int R, int E, int* off, int* perm, int* inv) {
    __shared__ int cnt[1024], cur[1024];
    const int t = threadIdx.x;
    for (int e = t; e < E; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int r = t; r < R; r += blockDim.x) atomicAdd(&cnt[ids[r]], 1);
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int e = 0; e < E; ++e) {
            cur[e] = a;
            off[e] = a;
            a += cnt[e];
        }
        off[E] = a;
    }
    __syncthreads();
    for (int r = t; r < R; r += blockDim.x) {
        const int slot = atomicAdd(&cur[ids[r]], 1);
        perm[slot] = r;
        inv[r] = slot;
    }
}

// The q8 activations of each route's token, in slot order: xs [R, D], xsd [R, D/32]. grid R, block 128.
KERNEL q4b_moe_gather(const i8* xq, const float* xd, const int* perm, int D, int k, i8* xs, float* xsd) {
    const int slot = blockIdx.x, m = perm[slot] / k;
    const int* src = reinterpret_cast<const int*>(xq + (i64)m * D);
    int* dst = reinterpret_cast<int*>(xs + (i64)slot * D);
    for (int i = threadIdx.x; i < D / 4; i += blockDim.x) dst[i] = src[i];
    for (int i = threadIdx.x; i < D / 32; i += blockDim.x) xsd[(i64)slot * (D / 32) + i] = xd[(i64)m * (D / 32) + i];
}

template <int B>
__device__ __forceinline__ void q4b_dot(int type, const u8* r, int K, const i8* xq, const float* xd, int lane, float* acc) {
    switch (type) {
        case 0: dot_q4k<B>(r, K / 256, xq, xd, K, lane, acc); break;
        case 1: dot_q5k<B>(r, K / 256, xq, xd, K, lane, acc); break;
        case 2: dot_q6k<B>(r, K / 256, xq, xd, K, lane, acc); break;
        case 3: dot_q8_0<B>(r, K / 32, xq, xd, K, lane, acc); break;
        case 5: dot_lq4_64<B>(r, K / 512, xq, xd, K, lane, acc); break;
        default: dot_q4_0<B>(r, K / 32, xq, xd, K, lane, acc); break;
    }
}

// Routed experts, gate|up: block (row group, expert e) runs e's rows over all of e's routes,
// 8 at a time. xs has 8 spare rows at the end. y [R, 2F] in slot order. grid (2F/4, E), block 128.
KERNEL q4b_moe_gu(const unsigned long long* pg, const unsigned long long* pu, int tg, int tu, const int* off, int F, int K,
                  const i8* xs, const float* xsd, float* y, unsigned long long hlo, unsigned long long hhi) {
    const int e = blockIdx.y;
    const int a = off[e], n = off[e + 1] - a;
    if (n == 0) return;
    // hlo < hhi: only the experts in host memory [hlo, hhi) (q4b_moe_mma does the rest)
    if (hlo < hhi && (pg[e] < hlo || pg[e] >= hhi)) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= 2 * F) return;
    const bool g = row < F;
    const int type = g ? tg : tu;
    const u8* r = (const u8*)(g ? pg[e] : pu[e]) + (i64)(g ? row : row - F) * row_bytes(type, K);
    for (int c0 = 0; c0 < n; c0 += 8) {
        float acc[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[c] = 0.f;
        q4b_dot<8>(type, r, K, xs + (i64)(a + c0) * K, xsd + (i64)(a + c0) * (K / 32), lane, acc);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float v = warp_sum(acc[c]);
            if (lane == 0 && c0 + c < n) y[(i64)(a + c0 + c) * 2 * F + row] = v;
        }
    }
}

// Routed experts, down: xq [R, F] (slot order, 8 spare rows) -> y [R, D]. grid (D/4, E), block 128.
KERNEL q4b_moe_down(const unsigned long long* pd, int td, const int* off, int D, int F, const i8* xq, const float* xd, float* y,
                    unsigned long long hlo, unsigned long long hhi) {
    const int e = blockIdx.y;
    const int a = off[e], n = off[e + 1] - a;
    if (n == 0) return;
    if (hlo < hhi && (pd[e] < hlo || pd[e] >= hhi)) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= D) return;
    const u8* r = (const u8*)pd[e] + (i64)row * row_bytes(td, F);
    for (int c0 = 0; c0 < n; c0 += 8) {
        float acc[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[c] = 0.f;
        q4b_dot<8>(td, r, F, xq + (i64)(a + c0) * F, xd + (i64)(a + c0) * (F / 32), lane, acc);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float v = warp_sum(acc[c]);
            if (lane == 0 && c0 + c < n) y[(i64)(a + c0 + c) * D + row] = v;
        }
    }
}

// out[m] = sigmoid(shg[m]) ysh[m] + sum_j wts[m, j] y[inv[m*k + j]]. grid (D/256, M).
KERNEL q4b_moe_combine(const float* y, const float* wts, const int* inv, int k, const float* ysh, const float* shg, int D, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
    if (i >= D) return;
    float v = sigm(shg[m]) * ysh[(i64)m * D + i];
    for (int j = 0; j < k; ++j) v += wts[(i64)m * k + j] * y[(i64)inv[(i64)m * k + j] * D + i];
    out[(i64)m * D + i] = v;
}

// Routed experts on int8 tensor cores (LQ4_64 weights only): block (32-row tile, expert e) runs
// e's routes 8 at a time through the llmrq_gemm8_lq4 inner loop (mma m16n8k32 straight on the
// packed weights; the tile is re-read from L2 for each further group of 8). Rows: n0 of p0[e]
// then n1 of p1[e]. xq / xd / xs (per-32 sums) in slot order with 8 spare rows; y [R, ldy].
// grid (ceil((n0+n1)/32), E), block 128 = 2 groups of 16 rows x 2 halves of K. Experts in host
// memory [hlo, hhi) are skipped: through cp.async over PCIe a pass took 7x longer.
KERNEL q4b_moe_mma(const unsigned long long* p0, const unsigned long long* p1, int n0, int n1, const int* off,
                   const i8* __restrict__ xq_all, const float* __restrict__ xd_all, const float* __restrict__ xs_all,
                   float* __restrict__ y_all, int K, int ldy, unsigned long long hlo, unsigned long long hhi) {
    const int e = blockIdx.y;
    const int a = off[e], n = off[e + 1] - a;
    if (n == 0) return;
    // experts in host memory [hlo, hhi) are left to q4b_moe_gu / q4b_moe_down (cp.async over PCIe is slow)
    if (p0[e] >= hlo && p0[e] < hhi) return;
    const u8* w0 = (const u8*)p0[e];
    const u8* w1 = n1 > 0 ? (const u8*)p1[e] : w0;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3, g = lane >> 2;
    const int rows = n0 + n1, nblk = K >> 9, kb = K >> 5;
    const int ra = (blockIdx.x * 2 + (warp >> 1)) * 16 + g, rb = ra + 8;
    const i64 bytes = (i64)nblk * 272;
    auto rowp = [&](int r) -> const u8* {
        if (r >= rows) r = rows - 1;
        return r < n0 ? w0 + (i64)r * bytes : w1 + (i64)(r - n0) * bytes;
    };
    const u8 *pa = rowp(ra), *pb = rowp(rb);
    __shared__ u64 buf[4][2][16][32];
    __shared__ float sm[4][32][16];
    // one sweep of the weights serves up to 4 tiles of 8 routes (an expert gets ~16 per 512-token
    // pass; one tile per sweep read its weights twice)
    for (int c0 = 0; c0 < n; c0 += 32) {
        const int mt = min(4, (n - c0 + 7) >> 3);
        float acc[4][4];
#pragma unroll
        for (int t = 0; t < 4; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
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
                    const uint2 wa = *reinterpret_cast<const uint2*>(&buf[warp][cur][g][(p * 2 + h) * 4 + q]);
                    const uint2 wb = *reinterpret_cast<const uint2*>(&buf[warp][cur][g + 8][(p * 2 + h) * 4 + q]);
                    const u32 k = 0x0F0F0F0Fu;
                    const u32 la0 = wa.x & k, lb0 = wb.x & k, la1 = wa.y & k, lb1 = wb.y & k;
                    const u32 ua0 = (wa.x >> 4) & k, ub0 = (wb.x >> 4) & k, ua1 = (wa.y >> 4) & k, ub1 = (wb.y >> 4) & k;
                    const int bi = blk * 16 + 4 * p + h;
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < mt) {
                            const i64 r0 = a + c0 + 8 * t;
                            const i8* xq = xq_all + (r0 + g) * K + blk * 512 + p * 128 + h * 32 + q * 8;
                            const uint2 xl = *reinterpret_cast<const uint2*>(xq), xh = *reinterpret_cast<const uint2*>(xq + 64);
                            int l[4], u[4];
                            mma_u8s8(l, la0, lb0, la1, lb1, xl.x, xl.y);
                            mma_u8s8(u, ua0, ub0, ua1, ub1, xh.x, xh.y);
                            const float* d0 = xd_all + (r0 + 2 * q) * kb;
                            const float* s0 = xs_all + (r0 + 2 * q) * kb;
                            const float d0l = d0[bi], d0h = d0[bi + 2], d1l = d0[kb + bi], d1h = d0[kb + bi + 2];
                            const float s0l = s0[bi], s0h = s0[bi + 2], s1l = s0[kb + bi], s1h = s0[kb + bi + 2];
                            acc[t][0] += a0 * d0l * (float)l[0] + a1 * d0h * (float)u[0] - (na0 * s0l + na1 * s0h);
                            acc[t][1] += a0 * d1l * (float)l[1] + a1 * d1h * (float)u[1] - (na0 * s1l + na1 * s1h);
                            acc[t][2] += b0 * d0l * (float)l[2] + b1 * d0h * (float)u[2] - (nb0 * s0l + nb1 * s0h);
                            acc[t][3] += b0 * d1l * (float)l[3] + b1 * d1h * (float)u[3] - (nb0 * s1l + nb1 * s1h);
                        }
                    }
                }
            }
        }
        cp_wait0();
        __syncwarp();
#pragma unroll
        for (int t = 0; t < 4; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) sm[warp][lane][t * 4 + i] = acc[t][i];
        __syncthreads();
        if ((warp & 1) == 0) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int c = c0 + 8 * t + 2 * q + (i & 1), r = i < 2 ? ra : rb;
                    if (t < mt && c < n && r < rows) y_all[(i64)(a + c) * ldy + r] = acc[t][i] + sm[warp + 1][lane][t * 4 + i];
                }
            }
        }
        __syncthreads();
    }
}

// Expert tables for a pass with this layer's host experts staged in VRAM: pointers in
// [lo, hi) (the layer's host block) move to base + (p - lo). in/out: 3 tables of n.
KERNEL q4b_stage_tab(const unsigned long long* pg, const unsigned long long* pu, const unsigned long long* pd, int n,
                     unsigned long long lo, unsigned long long hi, unsigned long long base, unsigned long long* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * n) return;
    const unsigned long long* t = i < n ? pg : (i < 2 * n ? pu : pd);
    const unsigned long long p = t[i % n];
    out[i] = (p >= lo && p < hi) ? base + (p - lo) : p;
}
