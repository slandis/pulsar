// A single token's large products on a pair of cards (`--pairs`): both cards of a pair hold the same layers and run the
// same passes, and each makes half of the row groups of a product. `mmp` makes this card's rows rg0 .. rg0 + blocks - 1,
// as `mm` would make them, and stores every row also at its place in the other card's mailbox; each block then raises a
// flag there. `pair_take` waits for the other card's blocks and copies their rows in, so both cards end with the whole
// product, bit for bit what one card makes.
// A mailbox is uncached memory on its card, in words: values [2][R], then flags [2][R / 64], the halves taken by turns
// (seq & 1). A card cannot be two exchanges ahead of the other: it waits for each of the other's products, which come
// after that card's last take. Included by engine.hip.
#pragma once

#define MMP(TY, S)                                                                                                     \
    KERNEL __launch_bounds__(64 * S) mmp_##TY##_##S(const u32* W, const float* X, float* Y, int cols, int rgs,          \
                                                   int rg0, float* far, int* flags, int seq) {                         \
        mm_body<TY, 1, S, 4, true>(W, X, Y, cols, 1, rgs, rg0, far);                                                   \
        __threadfence_system();                                                                                        \
        __syncthreads();                                                                                               \
        if (threadIdx.x == 0) __hip_atomic_store(flags + blockIdx.x, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM); \
    }
MMP(0, 4) MMP(0, 8) MMP(8, 4) MMP(8, 8) MMP(12, 4) MMP(12, 8) MMP(13, 4) MMP(13, 8) MMP(14, 4) MMP(14, 8) MMP(30, 4) MMP(30, 8)
#undef MMP

// The other card's row groups rg0 .., a block each, from this card's mailbox into Y. Gives up after some 20 s, or at once
// when another wait has: the host looks at `bad`.
KERNEL __launch_bounds__(64) pair_take(float* Y, const float* mine, const int* flags, int rg0, int seq, volatile int* bad) {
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
    const int r = (rg0 + blockIdx.x) * 64 + threadIdx.x;
    Y[r] = mine[r];
}
