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

// Thread 0 waits until the other card has raised `flag` to seq, then the block goes on. Gives up after some 20 s, or at
// once when another wait has: the host looks at `bad`.
INL void pair_wait(const int* flag, int seq, volatile int* bad) {
    if (threadIdx.x == 0)
        for (int i = 0;; ++i) {
            if (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq >= 0) break;
            if ((i & 255) == 255 && *bad) break;
            if (i == 1 << 26) {
                *bad = 1;
                break;
            }
        }
    __syncthreads();
}
// After a block's stores to the other card: its flag there
INL void pair_raise(int* flags, int seq) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) __hip_atomic_store(flags + blockIdx.x, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}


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
        pair_raise(flags, seq);                                                                                        \
    }
#define MMPS(TY) MMP(TY, 1, 4) MMP(TY, 1, 8) MMP(TY, 4, 4) MMP(TY, 4, 8) MMP(TY, 8, 4) MMP(TY, 8, 8)
MMPS(0) MMPS(8) MMPS(12) MMPS(13) MMPS(14) MMPS(30)
#undef MMPS
#undef MMP

// The other card's row groups rg0 .., a block each, TB values a row, from this card's mailbox into Y
KERNEL __launch_bounds__(64) pair_take(float* Y, const float* mine, const int* flags, int rg0, int tb, int seq, volatile int* bad) {
    pair_wait(flags + blockIdx.x, seq, bad);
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
        pair_raise(far_flags, seq);
        return;
    }
    pair_wait(flags + j, seq, bad);
    const float4* from = (const float4*) (mine + (size_t) j * N);
    for (int i = threadIdx.x; i < N / 4; i += 256) row[i] = from[i];
}

// A single token's experts on a pair, by rows: card k makes half the row groups of every pick's gate | up (k FRG / 2 ..)
// and sends them, then from the whole h half of y's row groups, which `pair_take` brings over. Every value as one card
// makes it.
#define MOEP(TY, TS)                                                                                                   \
    KERNEL __launch_bounds__(GUB) moe_gu1p_##TY##_##TS(const u32* G, const u32* U, const u32* sG, const u32* sU,       \
                                                       const int* sel, const float* x, float* h, int k, float* far,    \
                                                       int* flags, int seq) {                                          \
        moe_gu_body<TY, TS>(G, U, sG, sU, sel, x, h, k, far);                                                          \
        pair_raise(flags, seq);                                                                                        \
    }                                                                                                                  \
    KERNEL __launch_bounds__(64 * PICKS) moe_down1p_##TY##_##TS(const u32* Dn, const u32* sD, const int* sel,           \
                                                               const float* ws, const float* h, float* y, int rg0,     \
                                                               float* far, int* flags, int seq) {                      \
        moe_down_body<TY, TS>(Dn, sD, sel, ws, h, y, rg0, far);                                                        \
        pair_raise(flags, seq);                                                                                        \
    }
MOEP(8, 8) MOEP(12, 8) MOEP(13, 8) MOEP(14, 8) MOEP(13, 13)
#undef MOEP
// The other card's half of h (its k): blocks (PICKS FRG / 2) of 64, as moe_gu1p's
KERNEL __launch_bounds__(64) pair_take_h(float* h, const float* mine, const int* flags, int k, int seq, volatile int* bad) {
    pair_wait(flags + blockIdx.x, seq, bad);
    const size_t at = (size_t) (blockIdx.x / (FRG / 2)) * FF + (k * (FRG / 2) + blockIdx.x % (FRG / 2)) * 64 + threadIdx.x;
    h[at] = mine[at];
}
