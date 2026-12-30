// One token's experts on all P cards at once, each card a 1/P of every expert's rows (stage 1 of a layer split,
// ARCHITECTURE.md). Card k holds row groups k * FRG / P .. of each expert's gate and up (and of the shared expert's), and row
// groups k * NG / P .. of each down. Two kernels a card a layer:
//   moe_gup: on the layer's card (`home`) block 0 first posts the token, its picks and their weights to the others; on the
//     others every block waits for them. Each block posts its 64 rows of h to every card.
//   moe_downp: waits for all of h, makes this card's rows of y; the others post theirs to the layer's card, which takes them in.
// Every number is computed by one card in the order the one-card kernels use, so y is theirs bit for bit.
// A mailbox is uncached memory on its card that the other cards write into; every block raises a flag of its own, with
// plain stores (no atomics across the bus). Included by engine.hip.
#pragma once

constexpr int MB_CARDS = 4, MB_BLOCKS = PICKS * FRG / 2;   // at most, with 2 cards
// a mailbox, in words: the token, the picks and their weights from the layer's card; h from every card; y for the layer's
// card; then the flags: token posted [sender], h posted [sender][block], y posted [sender][row group]
constexpr int MB_X = 0, MB_SEL = N, MB_WS = N + 64, MB_H = N + 128, MB_Y = MB_H + PICKS * FF, MB_FLAGS = MB_Y + N;
constexpr int MB_FX = MB_FLAGS, MB_FH = MB_FX + MB_CARDS, MB_FY = MB_FH + MB_CARDS * MB_BLOCKS, MB_WORDS = MB_FY + MB_CARDS * NG;

struct Boxes {
    float* m[MB_CARDS];
};

// a pointer the whole block has alike, in scalar registers
INL const float* uni(const float* p) {
    const unsigned long long v = (unsigned long long) p;
    const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned) v), hi = __builtin_amdgcn_readfirstlane((unsigned) (v >> 32));
    return (const float*) (((unsigned long long) hi << 32) | lo);
}
INL void mb_raise(float* mb, int at, int seq) {
    __hip_atomic_store((int*) mb + at, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
// The block's threads wait, one a flag, for flags at + s * stride + j, j < per, of senders s < P but `skip`, to reach seq.
// Gives up after some 20 s, or at once when another wait has: the host looks at `bad`.
INL void mb_wait(const float* mb, int at, int P, int per, int stride, int skip, int seq, volatile int* bad) {
    for (int j = threadIdx.x; j < P * per; j += blockDim.x) {
        if (j / per == skip) continue;
        const int* f = (const int*) mb + at + j / per * stride + j % per;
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
}
// after a block's writes to other cards: raises flag `at` in the mailboxes of the others, or of card `to` alone
INL void mb_done(const Boxes* bx, int P, int me, int at, int seq, int to /* -1: all others */) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0)
        for (int d = 0; d < P; ++d)
            if (d != me && (to < 0 || d == to)) mb_raise(bx->m[d], at, seq);
}

// One token: this card's FRG / P row groups of each expert's h; G, U, sG, sU hold only those. sel, x, ws: on the layer's card
// the token's; on the others where to copy the picks and weights to. Blocks (PICKS * FRG / P) of GUB
template <int TY, int TS>
INL void moe_gup_body(const u32* G, const u32* U, const u32* sG, const u32* sU, int* sel, const float* x, float* ws,
                      const Boxes* bx, int P, int k, int home, int seq, volatile int* bad) {
    const int frg = FRG / P, e = blockIdx.x / frg, rl = blockIdx.x % frg, rg = k * frg + rl, w = wave(), l = lane(), cs = (w % NH) * 2;
    __shared__ float part[2 * NH][64];
    float* mine = bx->m[k];
    const float* in = uni(k == home ? x : mine + MB_X);
    const int* picks = (const int*) uni(k == home ? (const float*) sel : mine + MB_SEL);
    if (k == home) {
        if (blockIdx.x == 0) {
            const int i = threadIdx.x;
            for (int d = 0; d < P; ++d) {
                if (d == k) continue;
                float* m = bx->m[d];
                for (int c = i; c < N; c += GUB) m[MB_X + c] = x[c];
                if (i < TOPK) ((int*) m)[MB_SEL + i] = sel[i];
                if (i < PICKS) m[MB_WS + i] = ws[i];
            }
            mb_done(bx, P, k, MB_FX + k, seq, -1);
        }
    } else {
        mb_wait(mine, MB_FX + home, 1, 1, 1, -1, seq, bad);
        if (blockIdx.x == 0) {
            if (threadIdx.x < TOPK) sel[threadIdx.x] = picks[threadIdx.x];
            if (threadIdx.x < PICKS) ws[threadIdx.x] = mine[MB_WS + threadIdx.x];
        }
    }
    TABLE(TY, tab)
    cfloat* xs = K(in) + cs * 256;
    if (e < TOPK) part[w][l] = row_sum<TY, 8>((w < NH ? G : U) + (((size_t) picks[e] * frg + rl) * (2 * NH) + cs) * sw<TY>() * 64 + l, xs, tab);
    else part[w][l] = row_sum<TS, 8>((w < NH ? sG : sU) + ((size_t) rl * (2 * NH) + cs) * sw<TS>() * 64 + l, xs, tab);
    __syncthreads();
    if (w == 0) {
        auto sum = PART_SUM([l], );
        const float v = silu(sum(0)) * sum(NH);
        for (int d = 0; d < P; ++d) bx->m[d][MB_H + e * FF + rg * 64 + l] = v;
    }
    mb_done(bx, P, k, MB_FH + k * MB_BLOCKS + blockIdx.x, seq, -1);
}
// This card's NG / P row groups of each down, from all of h; on the layer's card into y, with the others' rows after them, on
// the others to the layer's card. Blocks (NG / P) of 64 * PICKS
template <int TY, int TS>
INL void moe_downp_body(const u32* Dn, const u32* sD, const int* sel, const float* ws, float* y, const Boxes* bx, int P, int k,
                        int home, int seq, volatile int* bad) {
    const int ng = NG / P, rl = blockIdx.x, rg = k * ng + rl, w = wave(), l = lane();
    __shared__ float part[PICKS][64];
    float* mine = bx->m[k];
    mb_wait(mine, MB_FH, P, PICKS * FRG / P, MB_BLOCKS, k, seq, bad);
    cfloat* xs = K(uni(mine + MB_H)) + (size_t) w * FF;
    float a;
    if (w < TOPK) a = row_sum<TY, FRG>(Dn + ((size_t) K(sel)[w] * ng + rl) * down_words<TY>() * 64 + l, xs, nullptr);
    else a = row_sum<TS, FRG>(sD + (size_t) rl * down_words<TS>() * 64 + l, xs, nullptr);
    part[w][l] = a * K(ws)[w];
    __syncthreads();
    if (w == 0) {
        float s = part[0][l];
#pragma unroll
        for (int q = 1; q < PICKS; ++q) s += part[q][l];
        if (k == home) y[rg * 64 + l] = s;
        else bx->m[home][MB_Y + rg * 64 + l] = s;
    }
    if (k != home) {
        mb_done(bx, P, k, MB_FY + k * NG + rl, seq, home);
        return;
    }
    // the others' rows: this block takes their row group rl
    mb_wait(mine, MB_FY, P, ng, NG, k, seq, bad);
    for (int s = 0; s < P; ++s) {
        if (s == k) continue;
        const int r = (s * ng + rl) * 64;
        if (threadIdx.x < 64) y[r + threadIdx.x] = mine[MB_Y + r + threadIdx.x];
    }
}
#define RS_GU(TY, TS)                                                                                                  \
    KERNEL __launch_bounds__(GUB) moe_gup_##TY##_##TS(const u32* G, const u32* U, const u32* sG, const u32* sU,        \
                                                      int* sel, const float* x, float* ws, const Boxes* bx, int P,     \
                                                      int k, int home, int seq, volatile int* bad) {                  \
        moe_gup_body<TY, TS>(G, U, sG, sU, sel, x, ws, bx, P, k, home, seq, bad);                                      \
    }                                                                                                                  \
    KERNEL __launch_bounds__(64 * PICKS) moe_downp_##TY##_##TS(const u32* Dn, const u32* sD, const int* sel,            \
                                                              const float* ws, float* y, const Boxes* bx, int P,      \
                                                              int k, int home, int seq, volatile int* bad) {          \
        moe_downp_body<TY, TS>(Dn, sD, sel, ws, y, bx, P, k, home, seq, bad);                                          \
    }
#ifndef FLASH
RS_GU(8, 8) RS_GU(12, 8) RS_GU(13, 8) RS_GU(14, 8) RS_GU(13, 13)
#endif
#undef RS_GU
