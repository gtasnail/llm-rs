
// ================================================================ experiment `q4graph`
// qwen4 one-token decode as a CUDA graph (exp/q4g.rs): the ~1000 kernel launches of a token
// cost one graph launch. Kernels that used the position as an argument read it from the device
// (dpos) instead: the q35_*_d attention kernels (same math for f16 KV) and this n-gram block.

// q4_ple with the position read from dpos.
KERNEL q4g_ple(const float* kv, float* res, const float* nk, const float* nq, const float* nc, const float* cw, float* hist,
               const int* dpos, int D, int hc, float eps) {
    const int t = *dpos;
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
    const int s0 = t % 9, s1 = (t + 3) % 9, s2 = (t + 6) % 9, sn = t % 9;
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

// Router logits in parallel (q4_router ran 257 dot products of D in one block): one warp per
// row, rows 0..E-1 of w then wsh -> lg [E + 1]. grid ceil((E+1)/8), block 256.
KERNEL q4g_router_lg(const float* x, const float* w, const float* wsh, int D, int E, float* lg) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.x * 8 + warp;
    if (e > E) return;
    const float* r = e < E ? w + (i64)e * D : wsh;
    float d = 0.f;
    for (int i = lane * 4; i < D; i += 128) {
        const float4 a = *reinterpret_cast<const float4*>(r + i);
        const float4 b = *reinterpret_cast<const float4*>(x + i);
        d += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    d = warp_sum(d);
    if (lane == 0) lg[e] = d;
}

// softmax over lg[0..E), top-k (block argmax rounds, lowest index on ties as q4_router), the
// k weights renormalized; shg = lg[E]. One block of 256.
KERNEL q4g_router_topk(const float* lgin, int E, int k, int* ids, float* wts, float* shg) {
    __shared__ float lg[512];
    __shared__ float bv_s[8];
    __shared__ int bi_s[8];
    __shared__ float sel_w[16];
    __shared__ int sel_i[16];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, nw = blockDim.x >> 5;
    for (int e = t; e < E; e += blockDim.x) lg[e] = lgin[e];
    if (t == 0) shg[0] = lgin[E];
    __syncthreads();
    float mx = NEG_INF;
    for (int e = t; e < E; e += blockDim.x) mx = fmaxf(mx, lg[e]);
    mx = block_max(mx);
    float s = 0.f;
    for (int e = t; e < E; e += blockDim.x) {
        lg[e] = __expf(lg[e] - mx);
        s += lg[e];
    }
    s = block_sum(s);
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
            ids[j] = sel_i[j];
            wts[j] = sel_w[j] / tot;
        }
    }
}

// ---- q4graph: decode mixer in 3 launches instead of 5 (LLMRS_Q4G_MIX=0: the generic ones) ----
// The mixer's matrices are Q8_0 (36-byte blocks). llm_gemv1 put one warp on each of the 260 rows
// of the K=8192 down projection (65 blocks) and one warp on each 8-block row of the K=256 up one.

// li[r] = W[r, :] . x for Q8_0 W [rows, K]: one block of 256 per row, the 8 warps split K.
KERNEL q4g_hc_down(const u8* __restrict__ w, int K, const i8* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int nblk = K / 32, per = (nblk + nw - 1) / nw, b0 = min(warp * per, nblk), n = min(per, nblk - b0);
    const u8* row = w + (i64)blockIdx.x * nblk * 36;
    float acc[1] = {0.f};
    dot_q8_0<1>(row + (i64)b0 * 36, n, xq + b0 * 32, xd + b0, K, lane, acc);
    __shared__ float part[32];
    const float v = warp_sum(acc[0]);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < nw; ++i) s += part[i];
        y[blockIdx.x] = s;
    }
}

// lo = q8(silu(li[:nlo] * scale)) (each block makes its own copy), inject[s] = li[nlo + s] * scale
// (block 0), gate[s, i] = Wup[s*D + i, :] . lo for its 32 columns i, then
// mixed[i] = mean_s xn[s, i] sigmoid(gate[s, i]) as fp32 and q8. grid D/32, block 256,
// nlo % 32 == 0, nlo <= 1024, hc <= 8.
KERNEL q4g_hc_up_mix(const float* __restrict__ li, int nlo, int hc, float scale, float* __restrict__ inject,
                     const u8* __restrict__ wup, const float* __restrict__ xn, int D,
                     float* __restrict__ mixed, i8* __restrict__ mq, float* __restrict__ md) {
    __shared__ __align__(16) i8 lq[1024];
    __shared__ float ld[32];
    __shared__ float gate[8][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int i = threadIdx.x; i < nlo; i += blockDim.x) {
        const float v = silu(li[i] * scale);
        const float a = warp_max(fabsf(v));
        const float d = a / 127.f, id = d > 0.f ? 1.f / d : 0.f;
        lq[i] = (i8)__float2int_rn(v * id);
        if (lane == 0) ld[i / 32] = d;
    }
    if (inject && blockIdx.x == 0 && threadIdx.x < hc) inject[threadIdx.x] = li[nlo + threadIdx.x] * scale;
    __syncthreads();
    const int nb = nlo / 32, i0 = blockIdx.x * 32, sub = lane & 7;
    const i64 rb = (i64)nb * 36;
    // 4 rows per warp at a time, 8 lanes per row
    for (int rr = warp * 4 + (lane >> 3); rr < hc * 32; rr += nw * 4) {
        const int s = rr >> 5, j = rr & 31;
        const u8* row = wup + (i64)(s * D + i0 + j) * rb;
        float acc = 0.f;
        for (int b = sub; b < nb; b += 8) {
            const u8* blk = row + (i64)b * 36;
            const float d = h2f(blk);
            const int* q = reinterpret_cast<const int*>(blk + 4);
            const int* x = reinterpret_cast<const int*>(lq + b * 32);
            int sm = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) sm = __dp4a(q[t], x[t], sm);
            acc += d * ld[b] * (float)sm;
        }
        acc += __shfl_xor_sync(0xffffffff, acc, 4);
        acc += __shfl_xor_sync(0xffffffff, acc, 2);
        acc += __shfl_xor_sync(0xffffffff, acc, 1);
        if (sub == 0) gate[s][j] = acc;
    }
    __syncthreads();
    if (warp == 0) {
        const int i = i0 + lane;
        float v = 0.f;
        for (int s = 0; s < hc; ++s) v += xn[(i64)s * D + i] * sigm(gate[s][lane]);
        v /= hc;
        mixed[i] = v;
        q8_put(v, true, i, mq, md);
    }
}

// q4_hc_combine then q4_hc_norm in one launch: res[s, :] += out * 2 sigmoid(inject[s]), then the
// RMSNorm of stream s times w -> xn (fp32) and its q8. grid hc, block 1024.
KERNEL q4g_combine_norm(float* __restrict__ res, const float* __restrict__ out, const float* __restrict__ inject, const float* __restrict__ w,
                        int D, float eps, float* __restrict__ xn, i8* __restrict__ xq, float* __restrict__ xd) {
    const i64 base = (i64)blockIdx.x * D;
    const float sc = 2.f * sigm(inject[blockIdx.x]);
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float r = res[base + i] + out[i] * sc;
        res[base + i] = r;
        ss += r * r;
    }
    const float r = rsqrtf(block_sum(ss) / D + eps);
    for (int i0 = 0; i0 < D; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const bool ok = i < D;
        const float v = ok ? res[base + i] * r * w[base + i] : 0.f;
        if (ok) xn[base + i] = v;
        q8_put(v, ok, base + i, xq, xd);
    }
}
