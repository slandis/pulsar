// A single token's or a window's large products on a pair of cards (`--pairs`): both cards of a pair hold the same layers and run the
// same passes, and each makes half of the row groups of a product. `mmp` makes this card's rows rg0 .. rg0 + blocks - 1,
// as `mm` would make them, and copies them also to their place in the other card's mailbox; each block then raises a
// flag there. `pair_take` waits for the other card's blocks and copies their rows in, so both cards end with the whole
// product, bit for bit what one card makes.
// A window (TB 4 or 8) is one token block, so a row's TB values lie together: the other card's rows are one stretch.
// A mailbox is uncached memory on its card, in words: values [2][R], then flags [2][R / 64], the halves taken by turns
// (seq & 1). A card cannot be two exchanges ahead of the other: it waits for each of the other's products, which come
// after that card's last take. Included by engine.hip.
#pragma once

// The block's rows, TB values each, just stored in Y, to the same place in `far` in 16 bytes a lane, so that what
// crosses the bus is whole lines and not words 4 TB bytes apart.
template <int TB> INL void pair_send(const float* Y, float* far, int rg) {
    const float4* from = (const float4*) (Y + (size_t) rg * 64 * TB);
    float4* to = (float4*) (far + (size_t) rg * 64 * TB);
    for (int i = threadIdx.x; i < 16 * TB; i += blockDim.x) to[i] = from[i];
}
#define MMP(TY, TB, S)                                                                                                 \
    KERNEL __launch_bounds__(64 * S) mmp_##TY##_##TB##_##S(const u32* W, const float* X, float* Y, int cols, int rgs,   \
                                                          int rg0, float* far, int* flags, int seq) {                  \
        mm_body<TY, TB, S, 4>(W, X, Y, cols, 1, rgs, rg0);                                                             \
        __syncthreads();                                                                                               \
        pair_send<TB>(Y, far, rg0 + blockIdx.x);                                                                       \
        __threadfence_system();                                                                                        \
        __syncthreads();                                                                                               \
        if (threadIdx.x == 0) __hip_atomic_store(flags + blockIdx.x, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM); \
    }
#define MMPS(TY) MMP(TY, 1, 4) MMP(TY, 1, 8) MMP(TY, 4, 4) MMP(TY, 4, 8) MMP(TY, 8, 4) MMP(TY, 8, 8)
MMPS(0) MMPS(8) MMPS(12) MMPS(13) MMPS(14) MMPS(30)
#undef MMPS
#undef MMP

// The other card's row groups rg0 .., a block each, TB values a row, from this card's mailbox into Y. Gives up after some 20 s, or at once
// when another wait has: the host looks at `bad`.
KERNEL __launch_bounds__(64) pair_take(float* Y, const float* mine, const int* flags, int rg0, int tb, int seq, volatile int* bad) {
    if (threadIdx.x == 0) {
        const int* f = flags + blockIdx.x;
        for (int i = 0;; ++i) {
            if (__hip_atomic_load(f, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq >= 0) break;
            if ((i & 255) == 255 && *bad) break;
            if (i == 1 << 26) {
                *bad = 1;
                break;
            }
        }
    }
    __syncthreads();
    const int r = (rg0 + blockIdx.x) * 64 * tb + threadIdx.x;
    for (int i = 0; i < tb; ++i) Y[r + i * 64] = mine[r + i * 64];
}

// A window's experts on a pair. The window's different experts, by number, are dealt out: the first two to card 1, as
// card 0 has the shared expert, which is Q8_0 and weighs about two; then by turns. So an expert's picks, which a job
// takes together, are all on one card. `out`: `sel` with the other card's picks struck (-1). One block of 64: T TOPK
// <= 64 picks
KERNEL __launch_bounds__(64) pair_strike(const int* sel, int* out, int k, int T) {
    __shared__ int es[64], firsts[64];
    const int i = threadIdx.x, n = T * TOPK;
    const int e = i < n ? sel[i] : INT_MAX;
    es[i] = e;
    __syncthreads();
    bool first = true;
    for (int j = 0; j < i; ++j) first &= es[j] != e;
    firsts[i] = first;
    __syncthreads();
    // e's place among the window's different experts: the smaller ones, each counted at its first pick
    int place = 0;
    for (int j = 0; j < n; ++j) place += firsts[j] && es[j] < e;
    const int owner = place < 2 ? 1 : place & 1;
    if (i < n) out[i] = owner == k ? e : -1;
}
// Then each card sends the rows of jy that it made (row token * PICKS + rank, N values) to their place in the other's
// mailbox and takes the others from its own, so that both sum all picks as one card would. Blocks (T * PICKS) of 256
// (`mine`: the picks as pair_strike leaves them)
KERNEL __launch_bounds__(256) pair_rows(float* jy, const int* mine_sel, int k, float* far, int* far_flags, const float* mine,
                                        const int* flags, int seq, volatile int* bad) {
    const int j = blockIdx.x, t = j / PICKS, rank = j % PICKS;
    const bool own = rank == TOPK ? k == 0 : mine_sel[t * TOPK + rank] >= 0;
    float4* row = (float4*) (jy + (size_t) j * N);
    if (own) {
        float4* to = (float4*) (far + (size_t) j * N);
        for (int i = threadIdx.x; i < N / 4; i += 256) to[i] = row[i];
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) __hip_atomic_store(far_flags + j, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        return;
    }
    if (threadIdx.x == 0) {
        const int* f = flags + j;
        for (int i = 0;; ++i) {
            if (__hip_atomic_load(f, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq >= 0) break;
            if ((i & 255) == 255 && *bad) break;
            if (i == 1 << 26) {
                *bad = 1;
                break;
            }
        }
    }
    __syncthreads();
    const float4* from = (const float4*) (mine + (size_t) j * N);
    for (int i = threadIdx.x; i < N / 4; i += 256) row[i] = from[i];
}
