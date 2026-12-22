
// ================================================================ experiment `q4hot`
// qwen4: count each layer's expert routings on the device (exp/q4h.rs moves the most used
// experts into VRAM).

// counts[ids[i]] += 1 for i < n. grid ceil(n/256).
KERNEL q4h_count(const int* ids, int n, unsigned int* counts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&counts[ids[i]], 1u);
}

// Swap the contents of item pairs: items [n][3] = (VRAM pointer, mapped host pointer, bytes,
// bytes % 64 == 0). One launch for a whole rebalance keeps PCIe busy both ways; separate
// copies (D2D to a spare buffer, H2D, D2H) per expert part took ~280 us per expert.
// grid (blocks per item, n), block 256.
KERNEL q4h_swap(const unsigned long long* __restrict__ items, int n) {
    const int it = blockIdx.y;
    uint4* __restrict__ v = (uint4*)items[3 * it];
    uint4* __restrict__ h = (uint4*)items[3 * it + 1];
    const long long cnt = (long long)(items[3 * it + 2] / 16);
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < cnt; i += 4 * stride) {
        uint4 a[4], b[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const long long j = i + u * stride;
            if (j < cnt) { a[u] = v[j]; b[u] = h[j]; }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const long long j = i + u * stride;
            if (j < cnt) { v[j] = b[u]; h[j] = a[u]; }
        }
    }
}
