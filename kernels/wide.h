// One token's gate | up (moe_gu_body's work) with each row group's columns over two blocks: 144 blocks instead of 72, so that
// the 64 compute units share the work evenly, and each wave a single 256-column block. Block (e, rg, q) does the column
// blocks q NH .. q NH + NH - 1 of the gate and of the up; the second of the two to finish adds their parts and makes h. The
// sums are added in another order than moe_gu_body's. Qwen4-35B-A3B only. Included by engine.hip.
#pragma once

#ifndef FLASH
// parts: [PICKS * FRG][2][gate, up][64], then a count [PICKS * FRG] that each launch leaves at 0
constexpr int GUQ_PARTS = PICKS * FRG * 2 * 2 * 64, GUQ_WORDS = GUQ_PARTS + PICKS * FRG;
// Blocks (PICKS * FRG * 2) of 128 NH; waves 0 .. NH - 1 the gate's, the others the up's
template <int TY, int TS>
INL void moe_guq_body(const u32* G, const u32* U, const u32* sG, const u32* sU, const int* sel, const float* x, float* h, float* gq) {
    const int b = blockIdx.x / 2, q = blockIdx.x % 2, e = b / FRG, rg = b % FRG, w = wave(), l = lane(), cs = q * NH + w % NH;
    const bool up = w >= NH;
    unsigned* count = (unsigned*) gq + GUQ_PARTS;
    __shared__ float part[2 * NH][64];
    __shared__ bool last;
    TABLE(TY, tab)
    cfloat* xs = K(x) + cs * 256;
    if (e < TOPK) part[w][l] = row_sum<TY, 4>((up ? U : G) + (((size_t) K(sel)[e] * FRG + rg) * (2 * NH) + cs) * sw<TY>() * 64 + l, xs, tab);
    else part[w][l] = row_sum<TS, 4>((up ? sU : sG) + ((size_t) rg * (2 * NH) + cs) * sw<TS>() * 64 + l, xs, tab);
    __syncthreads();
    if (w == 0) {
        float g = part[0][l], u = part[NH][l];
#pragma unroll
        for (int s = 1; s < NH; ++s) g += part[s][l], u += part[NH + s][l];
        gq[((b * 2 + q) * 2) * 64 + l] = g;
        gq[((b * 2 + q) * 2 + 1) * 64 + l] = u;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&count[b], 1u) == 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (w == 0) {
        // the other block's parts are in L2, not in this unit's L1
        auto get = [&](int i) { return __int_as_float(__hip_atomic_load((int*) gq + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)); };
        const float g = get(b * 256 + l) + get(b * 256 + 128 + l), u = get(b * 256 + 64 + l) + get(b * 256 + 192 + l);
        h[(size_t) e * FF + rg * 64 + l] = silu(g) * u;
    }
    if (threadIdx.x == 0) count[b] = 0;
}
#define GUQ(TY, TS)                                                                                                    \
    KERNEL __launch_bounds__(GUB) moe_guq_##TY##_##TS(const u32* G, const u32* U, const u32* sG, const u32* sU,        \
                                                      const int* sel, const float* x, float* h, float* gq) {           \
        moe_guq_body<TY, TS>(G, U, sG, sU, sel, x, h, gq);                                                             \
    }
GUQ(8, 8) GUQ(12, 8) GUQ(13, 8) GUQ(14, 8) GUQ(13, 13)
#undef GUQ
#endif
