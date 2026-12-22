
// ================================================================ experiment `mega`
// One persistent kernel runs every layer of a qwen35 (llmrq) decode step. Each block owns one SM
// and walks a fixed list of ops; op o's tile t belongs to block (t + tiles before o) % grid. In
// each block a producer warp streams the block's next tiles' weights (or DeltaNet state rows) into
// MG_NST shared-memory stages with the bulk-copy engine (and further ahead into L2) before the
// inputs they depend on exist, while 8 compute warps wait for the op they depend on (one counter
// per op) and compute from smem, so the bus keeps reading through the points where separate
// kernels drain.
// Status (2026-12-15, RTX 5080, Qwen3.5 27B): correct (logits within run-to-run noise), but
// ~19-21 ms per token for the 64 layers against ~16.8 ms for the separate kernels. Measured costs:
// dp4a math ~32% (only 8 compute warps per SM), waits at the 352 op boundaries ~15%, sparse down
// ~15%, waiting for tiles ~20%. Pitfalls found: runtime-indexed local arrays and noinline calls
// with array arguments made it 20-100x slower; taking the address of a register for k-quant scales
// spilled to local memory (use mg_scale).
// The small steps are folded into the big ones: every block recomputes the RMSNorm / gated norm
// of its input itself (no norm kernels), the causal conv runs in the qkvz epilogue, SwiGLU and
// its sum of squares in the gate/up epilogue, and each down tile compacts its own active neurons.
// Activations written inside the kernel are read with __ldcg (L1 is not coherent across SMs).

#define MG_NST 2
#define MG_STAGE (16 * 2720)

struct MgOp {
    int i[24];   // 0 kind, 1 tiles, 2 dep, 3 prologue, 4 epilogue, 5 K, 6..8 rows of segments, 9..11 per kind,
                 // 12..14 segment types, 15 tiles of all earlier ops (schedule rotation), 16 rows per tile
    float f[4];  // 0 eps, 1 per kind
    const void* p[16];
};

enum { MG_GEMV = 0, MG_GDN = 1, MG_DOWN = 2, MG_ROPE = 3, MG_ATTN = 4, MG_MERGE = 5 };

__device__ __forceinline__ void mg_bar_init(unsigned long long* b) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(smem_u32(b)));
}
__device__ __forceinline__ void mg_expect(unsigned long long* b, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mg_copy(void* dst, const void* src, u32 bytes, unsigned long long* b) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mg_wait(unsigned long long* b, u32 parity) {
    u32 ok = 0;
    while (!ok) {
        asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                     : "=r"(ok) : "r"(smem_u32(b)), "r"(parity) : "memory");
    }
}
__device__ __forceinline__ int mg_ld_acquire(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// k-quant 6-bit scale/min j of the 12 scale bytes held in words a, b, c (no address taken)
__device__ __forceinline__ u32 mg_byte(u32 a, u32 b, u32 c, int i) {
    const u32 w = i < 4 ? a : (i < 8 ? b : c);
    return (w >> ((i & 3) * 8)) & 255u;
}
__device__ __forceinline__ void mg_scale(int j, u32 a, u32 b, u32 c, int& d, int& m) {
    if (j < 4) {
        d = mg_byte(a, b, c, j) & 63;
        m = mg_byte(a, b, c, j + 4) & 63;
    } else {
        d = (mg_byte(a, b, c, j + 4) & 0xF) | ((mg_byte(a, b, c, j - 4) >> 6) << 4);
        m = (mg_byte(a, b, c, j + 4) >> 4) | ((mg_byte(a, b, c, j) >> 6) << 4);
    }
}

// The 256 compute threads (warps 0..7) sync on named barrier 1; warp 8 is the producer.
#define MG_THREADS 256
__device__ __forceinline__ void mg_sync() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }
__device__ float mg_block_sum(float v) {
    __shared__ float shs[8];
    mg_sync();
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) shs[threadIdx.x >> 5] = v;
    mg_sync();
    float r = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) r += shs[w];
    return r;
}

// Pull tile t of op o into L2 (no smem): the producer runs this `depth` tiles ahead of the stages.
__device__ __forceinline__ void mg_l2(const void* p, u32 bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(bytes) : "memory");
}
__device__ void mg_prefetch(const MgOp* o, int t) {
    const int kind = o->i[0];
    if (kind == MG_GEMV) {
        const u32 rb = (u32)(o->i[5] >> 9) * 272u;
        const int R = o->i[16];
        if (o->i[4] == 3) {
            const int hr = R / 2;
            mg_l2((const u8*)o->p[0] + (i64)hr * t * rb, hr * rb);
            mg_l2((const u8*)o->p[1] + (i64)hr * t * rb, hr * rb);
        } else {
            const int r0 = R * t;
            int base = 0;
            for (int s = 0; s < 3; ++s) {
                const int n = o->i[6 + s];
                const int lo = max(r0, base), hi = min(r0 + R, base + n);
                if (lo < hi && o->i[12 + s] != 3) mg_l2((const u8*)o->p[s] + (i64)(lo - base) * rb, (u32)(hi - lo) * rb);
                base += n;
            }
        }
    } else if (kind == MG_GDN) {
        const int S = o->i[11];
        mg_l2((const float*)o->p[4] + ((i64)(t >> 2) * S + (t & 3) * (S / 4)) * S, (u32)(S / 4) * S * 4);
    }
}

KERNEL mega_reset(int* c, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) c[i] = 0;
}

// Start streaming tile t of op o into stage st (thread 0). Ops without a prefetch just arrive.
__device__ void mg_issue(const MgOp* o, int t, u8* st, unsigned long long* bar) {
    const int kind = o->i[0];
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    if (kind == MG_GEMV) {
        const u32 rb = (u32)(o->i[5] >> 9) * 272u;
        const int R = o->i[16];
        if (o->i[4] == 3) {
            const int hr = R / 2;
            mg_expect(bar, R * rb);
            mg_copy(st, (const u8*)o->p[0] + (i64)hr * t * rb, hr * rb, bar);
            mg_copy(st + hr * rb, (const u8*)o->p[1] + (i64)hr * t * rb, hr * rb, bar);
        } else {
            // segments of type 3 (Q8_0, small) are read straight from global by mg_gemv
            const int r0 = R * t;
            u32 bytes = 0;
            int base = 0;
            for (int s = 0; s < 3; ++s) {
                const int n = o->i[6 + s];
                const int lo = max(r0, base), hi = min(r0 + R, base + n);
                if (lo < hi && o->i[12 + s] != 3) bytes += (u32)(hi - lo) * rb;
                base += n;
            }
            if (bytes == 0) {
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
                return;
            }
            mg_expect(bar, bytes);
            base = 0;
            for (int s = 0; s < 3; ++s) {
                const int n = o->i[6 + s];
                const int lo = max(r0, base), hi = min(r0 + R, base + n);
                if (lo < hi && o->i[12 + s] != 3) mg_copy(st + (u32)(lo - r0) * rb, (const u8*)o->p[s] + (i64)(lo - base) * rb, (u32)(hi - lo) * rb, bar);
                base += n;
            }
        }
    } else if (kind == MG_GDN) {
        const int S = o->i[11];
        const int h = t >> 2, qt = t & 3;
        const u32 bytes = (u32)(S / 4) * S * 4;
        mg_expect(bar, bytes);
        mg_copy(st, (const float*)o->p[4] + ((i64)h * S + qt * (S / 4)) * S, bytes, bar);
    } else {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
    }
}

// ---- prologues: build this op's q8 input (xq, xd, xs) in smem. All threads; thread b owns
// 32-value block b, so the quantization needs no shuffles.
__device__ __forceinline__ void mg_q8_block(const float* y, int b, i8* xq, float* xd, float* xs) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) a = fmaxf(a, fabsf(y[i]));
    const float d = a / 127.f, id = d > 0.f ? 1.f / d : 0.f;
    int q[32], sum = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        q[i] = __float2int_rn(y[i] * id);
        sum += q[i];
    }
    int4* dst = reinterpret_cast<int4*>(xq + b * 32);
#pragma unroll
    for (int v = 0; v < 2; ++v) {
        int w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = v * 16 + j * 4;
            w[j] = (q[k] & 255) | ((q[k + 1] & 255) << 8) | ((q[k + 2] & 255) << 16) | ((q[k + 3] & 255) << 24);
        }
        dst[v] = make_int4(w[0], w[1], w[2], w[3]);
    }
    xd[b] = d;
    xs[b] = d * (float)sum;
}

__device__ void mg_pro_norm(const MgOp* o, i8* xq, float* xd, float* xs) {
    const int K = o->i[5], b = threadIdx.x;
    const bool own = b < K / 32;
    float y[32];
    float ss = 0.f;
    if (own) {
        const float4* x4 = reinterpret_cast<const float4*>((const float*)o->p[6] + b * 32);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const float4 f = __ldcg(x4 + v);
            y[4 * v] = f.x; y[4 * v + 1] = f.y; y[4 * v + 2] = f.z; y[4 * v + 3] = f.w;
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) ss += y[i] * y[i];
    }
    const float r = rsqrtf(mg_block_sum(ss) / K + o->f[0]);
    if (!own) return;
    const float* w = (const float*)o->p[7] + b * 32;   // norm weights: not necessarily 16-byte aligned
#pragma unroll
    for (int i = 0; i < 32; ++i) y[i] *= r * w[i];
    mg_q8_block(y, b, xq, xd, xs);
}

// DeltaNet output: per value head RMSNorm(o) * w * silu(z). K = nv * S, S = 128 (4 blocks per head).
__device__ void mg_pro_gated(const MgOp* o, i8* xq, float* xd, float* xs, float* red) {
    const int K = o->i[5], S = o->i[11], b = threadIdx.x;
    const bool own = b < K / 32;
    float y[32];
    float ss = 0.f;
    if (own) {
        const float4* g4 = reinterpret_cast<const float4*>((const float*)o->p[6] + b * 32);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const float4 f = __ldcg(g4 + v);
            y[4 * v] = f.x; y[4 * v + 1] = f.y; y[4 * v + 2] = f.z; y[4 * v + 3] = f.w;
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) ss += y[i] * y[i];
    }
    // the 4 blocks of a head are 4 adjacent lanes
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    if (!own) return;
    const float r = rsqrtf(ss / S + o->f[0]);
    const float4* z4 = reinterpret_cast<const float4*>((const float*)o->p[7] + b * 32);
    const float* w = (const float*)o->p[8] + (b * 32) % S;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const float4 z = __ldcg(z4 + v);
        y[4 * v] *= r * w[4 * v] * silu(z.x); y[4 * v + 1] *= r * w[4 * v + 1] * silu(z.y);
        y[4 * v + 2] *= r * w[4 * v + 2] * silu(z.z); y[4 * v + 3] *= r * w[4 * v + 3] * silu(z.w);
    }
    mg_q8_block(y, b, xq, xd, xs);
}

// Ready q8 input from global (attention output): copy and add the block sums.
__device__ void mg_pro_load(const MgOp* o, i8* xq, float* xd, float* xs) {
    const int K = o->i[5];
    const i8* gq = (const i8*)o->p[6];
    const float* gd = (const float*)o->p[7];
    for (int b = threadIdx.x; b < K / 32; b += MG_THREADS) {
        const int4 a = __ldcg(reinterpret_cast<const int4*>(gq + b * 32));
        const int4 c = __ldcg(reinterpret_cast<const int4*>(gq + b * 32 + 16));
        reinterpret_cast<int4*>(xq + b * 32)[0] = a;
        reinterpret_cast<int4*>(xq + b * 32)[1] = c;
        int s = 0;
        s = __dp4a(a.x, 0x01010101, s); s = __dp4a(a.y, 0x01010101, s);
        s = __dp4a(a.z, 0x01010101, s); s = __dp4a(a.w, 0x01010101, s);
        s = __dp4a(c.x, 0x01010101, s); s = __dp4a(c.y, 0x01010101, s);
        s = __dp4a(c.z, 0x01010101, s); s = __dp4a(c.w, 0x01010101, s);
        const float d = __ldcg(gd + b);
        xd[b] = d;
        xs[b] = d * (float)s;
    }
}

// ---- tiles
__device__ __forceinline__ float mg_dot(const u8* r, int nblk, const i8* xq, const float* xd, const float* xs, int lane) {
    const int t16 = lane & 15, p = t16 >> 2, q16 = t16 & 3, h32 = q16 >> 1, l0 = q16 * 16;
    const bool do_min = (q16 & 1) == 0;
    float acc = 0.f;
#pragma unroll 2
    for (int blk = lane >> 4; blk < nblk; blk += 2) {
        const u8* b = r + blk * 272;
        const uint4 hdr = *reinterpret_cast<const uint4*>(b);
        const uint4 q = *reinterpret_cast<const uint4*>(b + 16 + p * 64 + l0);
        int s0, m0, s1, m1;
        mg_scale(2 * p, hdr.y, hdr.z, hdr.w, s0, m0);
        mg_scale(2 * p + 1, hdr.y, hdr.z, hdr.w, s1, m1);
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

// Write output row R (index over the concatenated segments) = v. Lane 0 only.
__device__ void mg_out(const MgOp* o, int R, float v) {
    const int epi = o->i[4];
    int s = 0;
    if (R >= o->i[6]) {
        R -= o->i[6];
        s = 1;
        if (R >= o->i[7]) {
            R -= o->i[7];
            s = 2;
        }
    }
    float* out = (float*)o->p[3 + s];
    if (epi == 1) {
        out[R] = __ldcg(out + R) + v;
    } else if (epi == 2 && s < o->i[9]) {
        const int pr = s == 0 ? R : o->i[6] + R, C = o->i[10];
        if (pr < C) {
            float* cs = (float*)o->p[9];
            const float4 w4 = reinterpret_cast<const float4*>(o->p[10])[pr];
            const float s0 = cs[pr], s1 = cs[C + pr], s2 = cs[2 * C + pr];
            ((float*)o->p[11])[pr] = silu(w4.x * s0 + w4.y * s1 + w4.z * s2 + w4.w * v);
            cs[pr] = s1;
            cs[C + pr] = s2;
            cs[2 * C + pr] = v;
        } else {
            out[R] = v;
        }
    } else {
        out[R] = v;
    }
}

// The global row of output row R if its segment is Q8_0, else null.
__device__ __forceinline__ const u8* mg_q8_row(const MgOp* o, int R, int K) {
    int s = 0;
    if (R >= o->i[6]) {
        R -= o->i[6];
        s = 1;
        if (R >= o->i[7]) {
            R -= o->i[7];
            s = 2;
        }
    }
    const int ty = s == 0 ? o->i[12] : (s == 1 ? o->i[13] : o->i[14]);
    const u8* w = s == 0 ? (const u8*)o->p[0] : (s == 1 ? (const u8*)o->p[1] : (const u8*)o->p[2]);
    return ty == 3 ? w + (i64)R * (K / 32) * 36 : nullptr;
}
__device__ __forceinline__ float mg_dot_q8(const u8* row, int K, const i8* xq, const float* xd, int lane) {
    float a = 0.f;
    dot_q8_0<1>(row, K / 32, xq, xd, K, lane, &a);
    return a;
}

// R rows (R = 8 or 16, op slot 16) of LQ4_64 from smem, R/8 per warp, against the q8 input in smem.
__device__ void mg_gemv(const MgOp* o, int t, const u8* st, const i8* xq, const float* xd, const float* xs, float* red) {
    const int K = o->i[5], nblk = K >> 9, rb = nblk * 272, R = o->i[16];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int epi = o->i[4];
    float v0, v1 = 0.f;
    if (epi == 3) {
        // stage rows 0..R/2-1 = gate, R/2..R-1 = up
        if (R == 16) {
            v0 = mg_dot(st + (2 * warp) * rb, nblk, xq, xd, xs, lane);
            v1 = mg_dot(st + (2 * warp + 1) * rb, nblk, xq, xd, xs, lane);
        } else {
            v0 = mg_dot(st + warp * rb, nblk, xq, xd, xs, lane);
        }
        v0 = warp_sum(v0);
        v1 = warp_sum(v1);
        if (lane == 0) {
            red[(R / 8) * warp] = v0;
            if (R == 16) red[2 * warp + 1] = v1;
        }
        mg_sync();
        const int hr = R / 2;
        if (threadIdx.x < 32) {
            float hv = 0.f;
            if (lane < hr) {
                hv = silu(red[lane]) * red[hr + lane];
                ((float*)o->p[3])[hr * t + lane] = hv;
            }
            const float sq = warp_sum(hv * hv);
            if (lane == 0) atomicAdd((float*)o->p[9], sq);
        }
        return;
    }
    const int rpw = R / 8, row0 = R * t + rpw * warp;
    const u8* r = st + (rpw * warp) * rb;
    // rows of Q8_0 segments (beta/alpha) are not staged: dot them from global
    const u8* q0 = mg_q8_row(o, row0, K);
    v0 = q0 ? mg_dot_q8(q0, K, xq, xd, lane) : mg_dot(r, nblk, xq, xd, xs, lane);
    if (rpw == 2) {
        const u8* q1 = mg_q8_row(o, row0 + 1, K);
        v1 = q1 ? mg_dot_q8(q1, K, xq, xd, lane) : mg_dot(r + rb, nblk, xq, xd, xs, lane);
    }
    v0 = warp_sum(v0);
    v1 = warp_sum(v1);
    if (lane == 0) {
        mg_out(o, row0, v0);
        if (rpw == 2) mg_out(o, row0 + 1, v1);
    }
}

// One quarter (S/4 rows of S^T) of a Gated DeltaNet head; state rows already in smem.
__device__ void mg_gdn(const MgOp* o, int t, const float* st, float* qk, float* red) {
    const int nk = o->i[9], nv = o->i[10], S = o->i[11];
    const int h = t >> 2, qt = t & 3, kh = h % nk;
    const float* qkv = (const float*)o->p[0];
    const float* ba = (const float*)o->p[1];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tid = threadIdx.x;
    const float val = tid < S ? __ldcg(qkv + kh * S + tid) : __ldcg(qkv + nk * S + kh * S + tid - S);
    const float s = warp_sum(val * val);
    if (lane == 0) red[warp] = s;
    mg_sync();
    const int hw = (tid >> 7) * 4;
    qk[tid] = val * rsqrtf(red[hw] + red[hw + 1] + red[hw + 2] + red[hw + 3] + o->f[0]);
    mg_sync();
    const float decay = __expf(softplus(__ldcg(ba + nv + h) + ((const float*)o->p[2])[h]) * ((const float*)o->p[3])[h]);
    const float beta = sigm(__ldcg(ba + h));
    const float scale = rsqrtf((float)S);
    const float4 q4 = reinterpret_cast<const float4*>(qk)[lane];
    const float4 k4 = reinterpret_cast<const float4*>(qk + S)[lane];
    float* state = (float*)o->p[4];
    float* out = (float*)o->p[5];
    const int rows = S / 4, per = rows / 8;
    for (int u = 0; u < per; ++u) {
        const int jl = warp * per + u, j = qt * rows + jl;
        float4 sv = reinterpret_cast<const float4*>(st + jl * S)[lane];
        sv.x *= decay; sv.y *= decay; sv.z *= decay; sv.w *= decay;
        const float dk = warp_sum(sv.x * k4.x + sv.y * k4.y + sv.z * k4.z + sv.w * k4.w);
        const float delta = (__ldcg(qkv + 2 * nk * S + h * S + j) - dk) * beta;
        sv.x += k4.x * delta; sv.y += k4.y * delta; sv.z += k4.z * delta; sv.w += k4.w * delta;
        reinterpret_cast<float4*>(state + ((i64)h * S + j) * S)[lane] = sv;
        const float ov = warp_sum(sv.x * q4.x + sv.y * q4.y + sv.z * q4.z + sv.w * q4.w);
        if (lane == 0) out[h * S + j] = ov * scale;
    }
}

// Sparse down projection for 512 output columns x 512 neurons; the tile finds its own active neurons.
__device__ void mg_down(const MgOp* o, int t, u8* st, int* cnt) {
    const int F = o->i[9], D = o->i[10];
    const int nch = (F + 511) / 512, cb = t / nch, ch = t % nch;
    const float mul = o->f[1];
    const float* hb = (const float*)o->p[1];
    const float thr = sqrtf(__ldcg((const float*)o->p[2]) / (float)F) * mul;
    int* li = (int*)st;
    float* lv = (float*)(st + 2048);
    float* sm = (float*)(st + 4096);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid == 0) *cnt = 0;
    mg_sync();
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int n = ch * 512 + k * 256 + tid;
        const float v = n < F ? __ldcg(hb + n) : 0.f;
        const bool keep = n < F && (mul <= 0.f ? v != 0.f : fabsf(v) >= thr);
        const u32 m = __ballot_sync(0xffffffff, keep);
        int base = 0;
        if (lane == 0 && m) base = atomicAdd(cnt, __popc(m));
        base = __shfl_sync(0xffffffff, base, 0);
        if (keep) {
            const int off = base + __popc(m & ((1u << lane) - 1u));
            li[off] = n;
            lv[off] = v;
        }
    }
    mg_sync();
    const int na = *cnt;
    const int g = tid >> 4, t16 = tid & 15, p = t16 >> 2, l0 = (t16 & 3) * 16;
    const i64 rb = (i64)(D / 512) * 272;
    const u8* wT = (const u8*)o->p[0] + (i64)cb * 272;
    float acc0[16], acc1[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
    float bias0 = 0.f, bias1 = 0.f;
#pragma unroll 2
    for (int a = g; a < na; a += 16) {
        const float hv = lv[a];
        const u8* b = wT + (i64)li[a] * rb;
        const uint4 hdr = *reinterpret_cast<const uint4*>(b);
        const uint4 qv = *reinterpret_cast<const uint4*>(b + 16 + p * 64 + l0);
        const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
        const float d = __low2float(dd), dmin = __high2float(dd);
        int s0, m0, s1, m1;
        mg_scale(2 * p, hdr.y, hdr.z, hdr.w, s0, m0);
        mg_scale(2 * p + 1, hdr.y, hdr.z, hdr.w, s1, m1);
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
    bias0 += __shfl_xor_sync(0xffffffff, bias0, 16);
    bias1 += __shfl_xor_sync(0xffffffff, bias1, 16);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc0[i] += __shfl_xor_sync(0xffffffff, acc0[i], 16);
        acc1[i] += __shfl_xor_sync(0xffffffff, acc1[i], 16);
    }
    if (lane < 16) {
        const int c0 = p * 128 + l0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            sm[warp * 512 + c0 + i] = acc0[i] + bias0;
            sm[warp * 512 + c0 + 64 + i] = acc1[i] + bias1;
        }
    }
    mg_sync();
    float* x = (float*)o->p[3];
    for (int c = tid; c < 512; c += 256) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += sm[w * 512 + c];
        if (na) atomicAdd(x + cb * 512 + c, s);
    }
}

// q / k head RMSNorm + NEOX rope, k and v into the cache (as q35_qk_rope_d). block = hd = 256.
__device__ void mg_rope(const MgOp* o, int b, float* sh) {
    const int nh = o->i[9], nkv = o->i[10], hd = o->i[11], n_rot = o->i[12], kvm = o->i[13];
    const int pos = __ldcg((const int*)o->p[5]);
    const int t = threadIdx.x;
    const bool isq = b < nh;
    const float x = isq ? __ldcg((const float*)o->p[0] + (i64)b * 2 * hd + t) : __ldcg((const float*)o->p[1] + (i64)(b - nh) * hd + t);
    const float r = rsqrtf(mg_block_sum(x * x) / hd + o->f[0]);
    const float y = x * r * (isq ? ((const float*)o->p[3])[t] : ((const float*)o->p[4])[t]);
    sh[t] = y;
    mg_sync();
    float ov = y;
    const int half = n_rot / 2;
    if (t < n_rot) {
        const int i = t < half ? t : t - half;
        const float th = (float)pos * powf(o->f[1], -2.f * i / n_rot);
        float sn, cs;
        __sincosf(th, &sn, &cs);
        ov = t < half ? sh[t] * cs - sh[t + half] * sn : sh[t - half] * sn + sh[t] * cs;
    }
    if (isq) {
        ((float*)o->p[6])[(i64)b * hd + t] = ov;
        return;
    }
    const i64 c = ((i64)pos * nkv + (b - nh)) * hd + t;
    const float vv = __ldcg((const float*)o->p[2] + (i64)(b - nh) * hd + t);
    if (kvm == 1 || kvm == 2) {
        const float lim = kvm == 1 ? 127.f : 7.f;
        const float dk = warp_max(fabsf(ov)) / lim, dv = warp_max(fabsf(vv)) / lim;
        const int qk = __float2int_rn(ov * (dk > 0.f ? 1.f / dk : 0.f));
        const int qv = __float2int_rn(vv * (dv > 0.f ? 1.f / dv : 0.f));
        i8* kq = (i8*)o->p[9];
        i8* vq = (i8*)o->p[11];
        if (kvm == 1) {
            kq[c] = (i8)qk;
            vq[c] = (i8)qv;
        } else {
            const int k4 = max(-8, min(7, qk)) + 8, v4 = max(-8, min(7, qv)) + 8;
            const int k4h = __shfl_xor_sync(0xffffffff, k4, 1), v4h = __shfl_xor_sync(0xffffffff, v4, 1);
            if ((t & 1) == 0) {
                reinterpret_cast<u8*>(kq)[c >> 1] = (u8)((k4 & 15) | ((k4h & 15) << 4));
                reinterpret_cast<u8*>(vq)[c >> 1] = (u8)((v4 & 15) | ((v4h & 15) << 4));
            }
        }
        if ((t & 31) == 0) {
            ((__half*)o->p[10])[c >> 5] = __float2half(dk);
            ((__half*)o->p[12])[c >> 5] = __float2half(dv);
        }
    } else {
        ((__half*)o->p[7])[c] = __float2half(ov);
        ((__half*)o->p[8])[c] = __float2half(vv);
    }
}

__device__ __forceinline__ float mg_h(const __half* p, i64 i) {
    unsigned short u = __ldcg(reinterpret_cast<const unsigned short*>(p) + i);
    return __half2float(__ushort_as_half(u));
}

// Split-k decode attention part (as q35_attn_dec_split_d). block = hd = 256.
__device__ void mg_attn(const MgOp* o, int t, float* qs, float* stt) {
    const int nkv = o->i[9], hd = o->i[10], group = o->i[11], kvm = o->i[12], nsp = o->i[13];
    const int n = __ldcg((const int*)o->p[7]) + 1;
    const int h = t / nsp, sp = t % nsp;
    const int start = (n * sp) / nsp, end = (n * (sp + 1)) / nsp;
    const int idx = h * nsp + sp;
    const int tid = threadIdx.x;
    float* part_m = (float*)o->p[8];
    float* part_l = (float*)o->p[9];
    float* part_o = (float*)o->p[10];
    if (start >= end) {
        if (tid == 0) {
            part_m[idx] = NEG_INF;
            part_l[idx] = 0.f;
        }
        return;
    }
    const __half* kc = (const __half*)o->p[1];
    const __half* vc = (const __half*)o->p[2];
    const i8* kq = (const i8*)o->p[3];
    const __half* ks = (const __half*)o->p[4];
    const i8* vq = (const i8*)o->p[5];
    const __half* vs = (const __half*)o->p[6];
    const int kh = h / group, warp = tid >> 5, lane = tid & 31, nw = 8;
    qs[tid] = __ldcg((const float*)o->p[0] + (i64)h * hd + tid) * o->f[1];
    mg_sync();
    float mx = NEG_INF, lsum = 0.f, acc = 0.f;
    const int g32_t = tid >> 5;
    for (int p0 = start; p0 < end; p0 += nw) {
        const int p = p0 + warp;
        float d = NEG_INF;
        if (p < end) {
            const i64 base = ((i64)p * nkv + kh) * hd;
            float s = 0.f;
            if (kvm == 1) {
                for (int g = 0; g < hd / 32; ++g) s = fmaf(mg_h(ks, (base >> 5) + g) * (float)__ldcg(kq + base + g * 32 + lane), qs[g * 32 + lane], s);
            } else if (kvm == 2) {
                const u8* kq4 = reinterpret_cast<const u8*>(kq) + (base >> 1);
                for (int g = 0; g < hd / 32; ++g) {
                    const int ii = g * 32 + lane;
                    const int v4 = ((__ldcg(kq4 + (ii >> 1)) >> ((lane & 1) * 4)) & 15) - 8;
                    s = fmaf(mg_h(ks, (base >> 5) + g) * (float)v4, qs[ii], s);
                }
            } else {
                for (int i = lane; i < hd; i += 32) s = fmaf(mg_h(kc, base + i), qs[i], s);
            }
            d = warp_sum(s);
        }
        if (lane == 0) stt[warp] = d;
        mg_sync();
        const int cntp = (end - p0 < nw) ? (end - p0) : nw;
        float tmx = mx;
        for (int u = 0; u < cntp; ++u) tmx = fmaxf(tmx, stt[u]);
        const float resc = (mx == NEG_INF) ? 0.f : __expf(mx - tmx);
        lsum *= resc;
        acc *= resc;
        mx = tmx;
        for (int u = 0; u < cntp; ++u) {
            const float w = __expf(stt[u] - mx);
            lsum += w;
            const i64 base = ((i64)(p0 + u) * nkv + kh) * hd;
            const float vv = kvm == 1 ? mg_h(vs, (base >> 5) + g32_t) * (float)__ldcg(vq + base + tid)
                           : kvm == 2 ? mg_h(vs, (base >> 5) + g32_t) * (float)(((__ldcg(reinterpret_cast<const u8*>(vq) + ((base + tid) >> 1)) >> ((tid & 1) * 4)) & 15) - 8)
                                      : mg_h(vc, base + tid);
            acc = fmaf(w, vv, acc);
        }
        mg_sync();
    }
    if (tid == 0) {
        part_m[idx] = mx;
        part_l[idx] = lsum;
    }
    part_o[(i64)idx * hd + tid] = acc;
}

// Merge the split partials of head h, apply the output gate, q8 to global (as q35_attn_merge_d).
__device__ void mg_merge(const MgOp* o, int h) {
    const int nsp = o->i[9], hd = o->i[10], t = threadIdx.x;
    const float* pm = (const float*)o->p[0];
    const float* pl = (const float*)o->p[1];
    const float* po = (const float*)o->p[2];
    float mx = NEG_INF;
    for (int sp = 0; sp < nsp; ++sp)
        if (__ldcg(pl + h * nsp + sp) > 0.f) mx = fmaxf(mx, __ldcg(pm + h * nsp + sp));
    float lsum = 0.f, acc = 0.f;
    for (int sp = 0; sp < nsp; ++sp) {
        const float lp = __ldcg(pl + h * nsp + sp);
        if (lp > 0.f) {
            const float w = __expf(__ldcg(pm + h * nsp + sp) - mx);
            lsum += lp * w;
            acc = fmaf(__ldcg(po + (i64)(h * nsp + sp) * hd + t), w, acc);
        }
    }
    const float ov = (acc / lsum) * sigm(__ldcg((const float*)o->p[3] + (i64)h * 2 * hd + hd + t));
    q8_put(ov, true, (i64)h * hd + t, (i8*)o->p[4], (float*)o->p[5]);
}

// grid = number of SMs (all resident), block 256, dynamic smem = MG_NST * MG_STAGE + 7680.
KERNEL __launch_bounds__(288, 1) mega_decode(const MgOp* __restrict__ ops, int nops, int* __restrict__ unused, int* __restrict__ done,
                   unsigned long long* prof, int depth) {
    extern __shared__ __align__(128) u8 mg_smem[];
    u8* stages = mg_smem;
    i8* axq = (i8*)(mg_smem + MG_NST * MG_STAGE);
    float* axd = (float*)(axq + 6144);
    float* axs = axd + 192;
    __shared__ __align__(8) unsigned long long full[MG_NST], empty[MG_NST];
    __shared__ int q_op[MG_NST], q_tile[MG_NST];
    __shared__ int cnt;
    __shared__ float red[192];
    __shared__ __align__(16) float sh[512];
    const int tid = threadIdx.x;
    const int G = gridDim.x;
    if (tid == 0) {
        for (int s = 0; s < MG_NST; ++s) {
            mg_bar_init(&full[s]);
            mg_bar_init(&empty[s]);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    if (tid >= MG_THREADS) {
        // ---- producer (warp 8, one lane): walk this block's tiles in schedule order (op o's tile t
        // goes to block (t + o.rot) % G, rot = tiles of all earlier ops), stream each into a free stage.
        if (tid != MG_THREADS) return;
        int n = 0;
        // second cursor, `depth` tiles ahead, prefetching into L2
        int po = 0, ptile = (blockIdx.x - ops[0].i[15] % G + G) % G, ahead = 0;
        auto pf_step = [&]() {
            while (po < nops && ptile >= ops[po].i[1]) {
                ++po;
                if (po < nops) ptile = (blockIdx.x - ops[po].i[15] % G + G) % G;
            }
            if (po < nops) {
                mg_prefetch(ops + po, ptile);
                ptile += G;
            }
        };
        for (; ahead < depth; ++ahead) pf_step();
        for (int oi = 0; oi <= nops; ++oi) {
            const int nt = oi < nops ? ops[oi].i[1] : 1;
            int t = oi < nops ? (blockIdx.x - ops[oi].i[15] % G + G) % G : 0;
            for (; t < nt; t += G) {
                const int slot = n % MG_NST;
                if (n >= MG_NST) mg_wait(&empty[slot], (u32)((n / MG_NST) - 1) & 1u);
                q_op[slot] = oi < nops ? oi : -1;   // -1: end
                q_tile[slot] = t;
                if (oi < nops) {
                    mg_issue(ops + oi, t, stages + slot * MG_STAGE, &full[slot]);
                    if (depth > 0) pf_step();
                }
                else asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(&full[slot])) : "memory");
                ++n;
                if (oi == nops) break;
            }
        }
        return;
    }

    // ---- compute warps 0..7
    long long pt[12] = {0};
    long long c0 = clock64(), c1;
    const long long cstart = c0;
    unsigned long long gstart;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gstart));
#define MG_T(k) if (prof && threadIdx.x == 0) { c1 = clock64(); pt[k] += c1 - c0; c0 = c1; }
    int pro_op = -1, ok_dep = -1;
    for (int n = 0;; ++n) {
        const int slot = n % MG_NST;
        mg_wait(&full[slot], (u32)(n / MG_NST) & 1u);
        MG_T(3)
        const int oi = q_op[slot], t = q_tile[slot];
        if (oi < 0) break;
        const MgOp* o = ops + oi;
        const int dep = o->i[2];
        if (dep > ok_dep) {   // ops complete in order, so one satisfied wait covers every earlier op
            if (tid == 0) {
                const int need = min(G, ops[dep].i[1]);   // blocks that had tiles in it
                while (mg_ld_acquire(done + dep) < need) __nanosleep(32);
            }
            ok_dep = dep;
            mg_sync();
        }
        MG_T(1)
        const int kind = o->i[0];
        if (kind == MG_GEMV && pro_op != oi) {
            const int pro = o->i[3];
            if (pro == 0) mg_pro_norm(o, axq, axd, axs);
            else if (pro == 1) mg_pro_gated(o, axq, axd, axs, red);
            else mg_pro_load(o, axq, axd, axs);
            pro_op = oi;
            mg_sync();
        }
        MG_T(2)
        u8* st = stages + slot * MG_STAGE;
        switch (kind) {
            case MG_GEMV: mg_gemv(o, t, st, axq, axd, axs, red); break;
            case MG_GDN: mg_gdn(o, t, (const float*)st, sh, red); break;
            case MG_DOWN: mg_down(o, t, st, &cnt); break;
            case MG_ROPE: mg_rope(o, t, sh); break;
            case MG_ATTN: mg_attn(o, t, sh, red); break;
            default: mg_merge(o, t); break;
        }
        mg_sync();
        MG_T(4 + min(kind, 3))
        if (tid == 0) {
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(&empty[slot])) : "memory");
            if (t + G >= o->i[1]) {   // this block's last tile of the op
                __threadfence();
                atomicAdd(done + oi, 1);
            }
        }
        MG_T(8)
        if (prof && tid == 0) pt[9 + min(kind, 2)] += 1;
    }
    if (prof && tid == 0) {
        for (int k = 0; k < 12; ++k) atomicAdd(prof + k, (unsigned long long)pt[k]);
        unsigned long long gend;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gend));
        if (blockIdx.x == 0) {
            prof[12] = (unsigned long long)(clock64() - cstart);
            prof[13] = gend - gstart;
        }
    }
#undef MG_T
}
