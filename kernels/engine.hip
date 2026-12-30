// The forward pass of qwen4exp (Qwen4-35B-A3B, Qwen3.8-Flash-Next) for one sequence, one card's layers. Math: llama.cpp's qwen4exp graph as
// restated by mi-scream's q4e_kern.cuh; kernels written for gfx900. Layouts: common.h.
#include "common.h"
#include "half.h"

// ================================================================ matrix products
// Y[seg][row] = W[row][cols of seg] . X[cols of seg]. Block: (row group * segs + seg, token block); S waves share the
// columns and meet in LDS. Y: [token block][segs][rows][TB]. C other than 4: a wave takes just C times 64 columns. The time of a
// small product is that of one wave, so with several tokens more and shorter waves are faster
// rg0: the blocks are row groups rg0 .. (kernels/pair.h)
template <int TY, int TB, int S, int C = 4>
INL void mm_body(const u32* W, const float* X, float* Y, int cols, int segs, int rgs, int rg0 = 0) {
    const int rg = rg0 + blockIdx.x / segs, seg = blockIdx.x % segs, tb = blockIdx.y, w = wave(), l = lane();
    const int cells = cols / 64, per = C != 4 ? 1 : cells / 4 / S, mine = C != 4 ? C : per * 4;
    // weights in words a lane; a multiple of 256 columns before wave 0
    const u32* p = W + (((size_t) rg * segs + seg) * cells * sw<TY>() / 4 + w * mine * sw<TY>() / 4) * 64 + l;
    cfloat* x = K(X) + ((size_t) tb * segs * cols + seg * cols + w * mine * 64) * TB;
    float a[TB] = {};
#pragma unroll 1
    for (int i = 0; i < per; ++i) super256<TY, TB, 4, C>(a, p + (size_t) i * sw<TY>() * 64, x + i * 256 * TB, rg);
    float* y = Y + (((size_t) tb * segs + seg) * rgs * 64 + rg * 64 + l) * TB;
    if constexpr (S > 1) {
        __shared__ float part[S][64][TB];
#pragma unroll
        for (int t = 0; t < TB; ++t) part[w][l][t] = a[t];
        __syncthreads();
        if (w == 0) {
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                float s = part[0][l][t];
#pragma unroll
                for (int k = 1; k < S; ++k) s += part[k][l][t];
                y[t] = s;
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < TB; ++t) y[t] = a[t];
    }
}
#define MM(TY, TB, S)                                                                                                  \
    KERNEL __launch_bounds__(64 * S) mm_##TY##_##TB##_##S(const u32* W, const float* X, float* Y, int cols, int segs,  \
                                                         int rgs) {                                                    \
        mm_body<TY, TB, S>(W, X, Y, cols, segs, rgs);                                                                  \
    }
#define MMS(TY) MM(TY, 1, 4) MM(TY, 1, 8) MM(TY, 4, 2) MM(TY, 4, 4) MM(TY, 4, 8) MM(TY, 8, 4) MM(TY, 8, 8) MM(TY, 16, 1) MM(TY, 16, 4)
#ifdef FLASH   // 2560 columns are 10 times 256
#define MMF(TY) MMS(TY) MM(TY, 1, 10) MM(TY, 4, 10) MM(TY, 8, 10) MM(TY, 16, 5)
MMF(0) MMF(8) MMF(12) MMF(14) MMF(30)
#else
MMS(0) MMS(8) MMS(12) MMS(13) MMS(14) MMS(30)
#endif
#define MF(TY, TB, S, C)                                                                                               \
    KERNEL __launch_bounds__(64 * S) mf_##TY##_##TB##_##S##_##C(const u32* W, const float* X, float* Y, int cols,      \
                                                               int segs, int rgs) {                                    \
        mm_body<TY, TB, S, C>(W, X, Y, cols, segs, rgs);                                                               \
    }
#define MFS(TY)                                                                                                        \
    MF(TY, 1, 8, 1) MF(TY, 4, 8, 1) MF(TY, 8, 8, 1) MF(TY, 4, 16, 2) MF(TY, 8, 16, 2)
MFS(0) MFS(8) MFS(30)

// host rows [T][C] -> [T/TB][C][TB]; tokens past T read as zero
template <int TB> INL void to_tb_body(const float* in, float* out, int C, int T) {
    const int c = blockIdx.x * 64 + threadIdx.x, tb = blockIdx.y;
#pragma unroll
    for (int i = 0; i < TB; ++i) {
        const int t = tb * TB + i;
        out[((size_t) tb * C + c) * TB + i] = t < T ? in[(size_t) t * C + c] : 0.f;
    }
}
// 1: one token, 4 and 8: a window of drafts, 16: a prompt
#define FEW(X) X(1) X(4) X(8)
#define TBS(X) FEW(X) X(16)
#define F(TB) KERNEL to_tb_##TB(const float* in, float* out, int C, int T) { to_tb_body<TB>(in, out, C, T); }
TBS(F)
#undef F

// ================================================================ hyper-connections
// Finishes one sublayer and prepares the next one's mixer, in one launch:
//   mode 0: res[s] = y for every stream (y: the embedding)      mode 1: res[s] += y * inj[s]      mode 2: res as it is
// then xr = res * norm (not yet divided by the stream's rms) and ssq = the streams' sums of squares, in two parts each.
// Blocks (8, token blocks) of N / 8: half a stream a block. The lanes of a wave cover 64 / TB channels by TB tokens, so
// that every load and store is 256 contiguous bytes (one token a lane would touch 64 cache lines an instruction).
template <int TB>
INL void hc_combine_body(float* __restrict__ res, const float* __restrict__ y, const float* inj, const float* __restrict__ norm,
                         float* __restrict__ xr, float* ssq, int mode) {
    const int b = blockIdx.x, tb = blockIdx.y, s = b >> 1, w = wave(), l = lane(), t = l % TB, cl = l / TB;
    constexpr int WV = N / 512;
    __shared__ float part[WV][64];
    float sq = 0.f;
    const float ij = mode == 1 ? inj[((size_t) tb * HC + s) * TB + t] : 0.f;
    // the loads of 4 steps are issued together (see Words)
    const int c0 = b * (N / 2) + w * 256 + cl;
    const size_t at = ((size_t) tb * D + c0) * TB + t, yat = ((size_t) tb * N + c0 % N) * TB + t;
    // every block begins at a multiple of 16 KB, which is the same memory channel: waves start at different steps
    const int rot = TB == 16 ? (w + 4 * b + 5 * tb) & 15 : 0;
#pragma unroll 1
    for (int i = 0; i < TB; ++i) {
        const int k = ((i + rot) & (TB - 1)) * 4;
        float v[4] = {}, u[4] = {}, m[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) m[e] = norm[c0 + (k + e) * (64 / TB)];
        if (mode != 2)
#pragma unroll
            for (int e = 0; e < 4; ++e) u[e] = y[yat + (k + e) * 64];
        if (mode != 0)
#pragma unroll
            for (int e = 0; e < 4; ++e) v[e] = res[at + (k + e) * 64];
        asm volatile("" : "+v"(v[0]), "+v"(v[1]), "+v"(v[2]), "+v"(v[3]), "+v"(u[0]), "+v"(u[1]), "+v"(u[2]), "+v"(u[3]),
                     "+v"(m[0]), "+v"(m[1]), "+v"(m[2]), "+v"(m[3]));
        const float f = mode == 0 ? 1.f : ij;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (mode != 2) v[e] = mode == 0 ? u[e] : v[e] + u[e] * f;
            if (mode != 2) res[at + (k + e) * 64] = v[e];
            xr[at + (k + e) * 64] = v[e] * m[e];
            sq += v[e] * v[e];
        }
    }
    if constexpr (TB == 1) {
        sq = wsum(sq);
        if (l == 0) part[w][0] = sq;
    } else part[w][l] = sq;
    __syncthreads();
    if (threadIdx.x < TB) {
        float v = 0.f;
        for (int k = 0; k < (TB == 1 ? 1 : 64 / TB); ++k)
#pragma unroll
            for (int e = 0; e < WV; ++e) v += part[e][k * TB + threadIdx.x];
        ssq[((size_t) tb * 8 + b) * TB + threadIdx.x] = v;
    }
}
#define F(TB)                                                                                                          \
    KERNEL hc_combine_##TB(float* res, const float* y, const float* inj, const float* norm, float* xr, float* ssq,     \
                           int mode) {                                                                                 \
        hc_combine_body<TB>(res, y, inj, norm, xr, ssq, mode);                                                         \
    }
TBS(F)
#undef F

// The low-rank gate and the mix. P: [token block][4 streams][DROWS][TB], the streams' partial products of the down
// matrix (mm with segs 4). lo = silu(mean_s P_s / rms_s); gate = up . lo; mixed[i] = mean_s xn[s][i] sigmoid(gate[s][i]);
// With TB 4 and 8 the mix is also left as rows [t][N], for the experts. inj = 2 sigmoid(mean_s Pi_s[i] / rms_s); Pi: as P, the
// products of the 4 rows of hc_*_inject, IR rows a stream. Blocks (N / 64, token blocks) of 256 H: wave s takes stream s, 64 values of i; with H = 2 wave 4 + s takes the second half of
// up's columns.
constexpr int LC = LR / 64;   // times 64 columns of up
template <int TY, int TB> INL constexpr int hc_halves() { return TY == Q8 && (TB == 1 || TB == 4 || TB == 8) ? 2 : 1; }
// SQ: parts of each stream's sum of squares in ssq (hc_combine: 2; hc_step_8_1: 8, added as hc_combine adds its waves')
template <int TY, int TB, int SQ = 2>
INL void hc_up_body(const u32* W, const float* P, const float* Pi, int IR, const float* xr, const float* ssq, float* mixed, float* inj,
                     float* rows) {
    constexpr int H = hc_halves<TY, TB>();
    const int g = blockIdx.x, tb = blockIdx.y, w = wave() & 3, half = wave() >> 2, l = lane();
    __shared__ float lo[LR][TB];
    __shared__ float part[4][64][TB];
    cfloat* sq = K(ssq) + (size_t) tb * HC * SQ * TB;
    auto sum_sq = [&](int st, int t) __attribute__((always_inline)) {
        float h[2] = {};
#pragma unroll
        for (int j = 0; j < SQ; ++j) h[j / (SQ / 2)] += sq[(SQ * st + j) * TB + t];
        return h[0] + h[1];
    };
    const float* p = P + (size_t) tb * HC * DROWS * TB;
    const float* pi = Pi + (size_t) tb * HC * IR * TB;
    float rs[HC][TB], mine[TB];   // mine: this wave's stream (rs[w] would put the array in memory)
#pragma unroll
    for (int t = 0; t < TB; ++t) mine[t] = rsq(sum_sq(w, t) * (1.f / N) + EPS);
#pragma unroll
    for (int s = 0; s < HC; ++s)
#pragma unroll
        for (int t = 0; t < TB; ++t) rs[s][t] = rsq(sum_sq(s, t) * (1.f / N) + EPS);
    for (int r = threadIdx.x; r < LR; r += 256 * H)
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            float v = 0.f;
#pragma unroll
            for (int s = 0; s < HC; ++s) v += p[(s * DROWS + r) * TB + t] * rs[s][t];
            lo[r][t] = silu(v * (1.f / HC));
        }
    if (g == 0 && threadIdx.x < HC) {
        float* o = inj + ((size_t) tb * HC + threadIdx.x) * TB;
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            float v = 0.f;
#pragma unroll
            for (int s = 0; s < HC; ++s) v += pi[(s * IR + threadIdx.x) * TB + t] * rs[s][t];
            o[t] = 2.f * sigm(v * (1.f / HC));
        }
    }
    __syncthreads();
    float a[TB] = {};
    const u32* wp = W + ((size_t) w * (N / 64) + g) * LC * sw<TY>() / 4 * 64 + l;
    // the LDS address is the same for all lanes; super256 wants a constant-space pointer, so the columns are unpacked here
    constexpr int C1 = H == 2 ? (LC + 1) / 2 : LC;   // times 64 columns of the first half
    const int c0 = half * C1 * 64;
    auto add = [&](int c, float v) __attribute__((always_inline)) {
#pragma unroll
        for (int t = 0; t < TB; ++t) a[t] = fmaf(v, lo[c0 + c][t], a[t]);
    };
    if constexpr (H == 2) {
        if constexpr (LC % 2 == 0) unpack256<TY, C1>(wp + half * C1 * sw<TY>() / 4 * 64, add);
        else if (half) unpack256<TY, LC - C1>(wp + C1 * sw<TY>() / 4 * 64, add);
        else unpack256<TY, C1>(wp, add);
    } else unpack256<TY, LC>(wp, add, TB == 1 ? g : 0);
    if constexpr (H == 2) {
        if (half)
#pragma unroll
            for (int t = 0; t < TB; ++t) part[w][l][t] = a[t];
        __syncthreads();
        if (half) { __syncthreads(); return; }
#pragma unroll
        for (int t = 0; t < TB; ++t) a[t] += part[w][l][t];
    }
    const float* xs = xr + ((size_t) tb * D + w * N + g * 64 + l) * TB;
#pragma unroll
    for (int t = 0; t < TB; ++t) part[w][l][t] = xs[t] * mine[t] * sigm(a[t]);
    __syncthreads();
    if (w == 0) {
        float* o = mixed + ((size_t) tb * N + g * 64 + l) * TB;
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            o[t] = (part[0][l][t] + part[1][l][t] + part[2][l][t] + part[3][l][t]) * (1.f / HC);
            if constexpr (TB == 4 || TB == 8) rows[(size_t) (tb * TB + t) * N + g * 64 + l] = o[t];
        }
    }
}
#define F2(TY, TB)                                                                                                     \
    KERNEL __launch_bounds__((256 * hc_halves<TY, TB>())) hc_up_##TY##_##TB(const u32* W, const float* P, const float* Pi, int IR, const float* xr, const float* ssq,   \
                                                    float* mixed, float* inj, float* rows) {                           \
        hc_up_body<TY, TB>(W, P, Pi, IR, xr, ssq, mixed, inj, rows);                                                            \
    }
#ifdef FLASH
#define F(TB) F2(8, TB) F2(6, TB)
#else
#define F(TB) F2(8, TB) F2(13, TB)
#endif
FEW(F)
#undef F

#ifndef FLASH
// Waits until all nb blocks of the launch have come here (they must all be resident at once: nb at most the compute
// units). cnt only grows: a block's goal is the next multiple of nb after its own arrival.
INL void grid_bar(unsigned* cnt, unsigned nb) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned goal = (atomicAdd(cnt, 1u) / nb + 1) * nb;
        for (int spins = 0; (int) (__hip_atomic_load(cnt, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) - goal) < 0 && spins < (1 << 22); ++spins)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
}
// A single token's hc_combine, the down product (mm_8_1_8, segs 4) and hc_up_8_1 in one launch, with grid barriers
// between them instead of two kernel boundaries. Blocks N / 64 of 512; ssq in HC * 8 parts, a block's 256 channels each,
// summed as hc_combine_1 sums them, so that the result is hc_combine_1's to the bit.
// Only where inject is part of the down matrix (IR 320).
constexpr int HCB = N / 64;
KERNEL __launch_bounds__(512) hc_step_8_1(float* res, const float* y, float* inj, const float* norm, float* xr, float* ssq, int mode,
                                          const u32* Wd, float* P, const u32* Wu, float* mixed, unsigned* cnt) {
    static_assert(D / HCB == 256 && N % 256 == 0 && HCB * 64 == N);
    const int b = blockIdx.x;
    constexpr int DB = (DROWS / 64) * HC;   // the down product's blocks
    if (threadIdx.x < 64) {   // the combine: wave 0 does what wave b % 4 of hc_combine_1's block b / 4 does, rounded alike
        const int l = threadIdx.x, c0 = b * 256 + l, s = c0 / N;
        const float f = mode == 0 ? 1.f : mode == 1 ? inj[s] : 0.f;
        float sq = 0.f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int c = c0 + e * 64;
            const float m = norm[c], u = mode != 2 ? y[c % N] : 0.f;
            float v = mode != 0 ? res[c] : 0.f;
            if (mode != 2) v = mode == 0 ? u : v + u * f;
            if (mode != 2) res[c] = v;
            xr[c] = v * m;
            sq += v * v;
        }
        sq = wsum(sq);
        if (l == 0) ssq[b] = sq;
    }
    grid_bar(cnt, HCB);
    // the down product: blocks (row group, stream) as mm's
    if (b < DB) mm_body<Q8, 1, 8>(Wd, xr, P, N, HC, DROWS / 64);
    grid_bar(cnt, HCB);
    hc_up_body<Q8, 1, 8>(Wu, P, P + (DROWS - 64), DROWS, xr, ssq, mixed, inj, nullptr);
}
#endif

// ================================================================ gated DeltaNet
constexpr int HS = 128, VAL = VH * HS, CONV = 4096 + VAL;   // value channels; q | k | v channels, q and k with 16 heads
#ifdef FLASH
constexpr int YROWS = CONV + VAL;        // rows of q | k | v | z
#else
constexpr int YROWS = CONV + VAL + 64;   // of q | k | v | z | beta | alpha
#endif
// Causal conv of kernel 4 over the q | k | v channels, silu, and for q and k the L2 norm of each head.
// y: [tb][YROWS][TB]; ba: the beta and alpha rows [tb][BR][TB]; st0: past inputs [CONV][STW], oldest first; the 3 before this call are entries off .. off + 2.
// st1: the last 3 inputs after it, or with spec (some of these tokens may be taken back) the 3 before it and all of its
// own, so that after keeping n tokens off = n. out: [t][GC]: 32 + VH heads x 128, then the beta and alpha rows as they are.
// Blocks (33 + VH, token blocks) of 128.
constexpr int STW = 11, GC = CONV + (2 * VH + 63) / 64 * 64;
template <int TB>
INL void gdn_conv_body(const float* y, const float* ba, int BR, const float* cw, const float* st0, float* st1, float* out, int T, int off, int spec) {
    const int h = blockIdx.x, tb = blockIdx.y, c = h * HS + threadIdx.x, w = wave();
    if (h == 32 + VH) {
        if (threadIdx.x < 2 * VH)
#pragma unroll
            for (int i = 0; i < TB; ++i)
                if (tb * TB + i < T) out[(size_t) (tb * TB + i) * GC + CONV + threadIdx.x] = ba[((size_t) tb * BR + threadIdx.x) * TB + i];
        return;
    }
    __shared__ float part[2][TB];
    float x[TB + 3];   // x[i + 3]: token tb * TB + i
#pragma unroll
    for (int i = 0; i < TB + 3; ++i) {
        const int t = tb * TB + i - 3;
        x[i] = t < 0 ? st0[STW * c + off + t + 3] : t < T ? y[ix<TB>(t, c, YROWS)] : 0.f;
    }
    const float4 k = *(const float4*) (cw + 4 * c);
    float o[TB];
#pragma unroll
    for (int i = 0; i < TB; ++i) o[i] = silu(k.x * x[i] + k.y * x[i + 1] + k.z * x[i + 2] + k.w * x[i + 3]);
    if (h < 32) {
#pragma unroll
        for (int i = 0; i < TB; ++i) {
            const float s = wsum(o[i] * o[i]);
            if (lane() == 0) part[w][i] = s;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < TB; ++i) o[i] *= rsq(part[0][i] + part[1][i] + EPS);
    }
#pragma unroll
    for (int i = 0; i < TB; ++i) {
        const int t = tb * TB + i;
        if (t < T) out[(size_t) t * GC + c] = o[i];
    }
    if (tb == 0) {
#pragma unroll
        for (int i = 0; i < (TB == 4 || TB == 8 ? 3 + TB : 3); ++i) {
            const int t = (spec ? 0 : T) - 3 + i;
            if (t < T) st1[STW * c + i] = t < 0 ? st0[STW * c + off + t + 3] : y[ix<TB>(t, c, YROWS)];
        }
    }
}
#define F(TB)                                                                                                          \
    KERNEL gdn_conv_##TB(const float* y, const float* ba, int BR, const float* cw, const float* st0, float* st1, float* out, int T, int off,    \
                            int spec) {                                                                                \
        gdn_conv_body<TB>(y, ba, BR, cw, st0, st1, out, T, off, spec);                                                                 \
    }
TBS(F)
#undef F

// The recurrence: one block of 128 a value head, thread j owns S[.][j] in registers over the whole chunk.
// S *= g; d = (v - S^T k) beta; S += k d^T; o = S^T q / sqrt(128); then rms norm, weight, sigmoid(z).
// S: [VH][128 i][128 j]. out: the input of ssm_out, [tb][VAL][TB].
// Cp, np: the inputs of the np last tokens that S does not hold yet (an earlier call with spec whose tokens were kept);
// they are applied first. spec: this call's own tokens may be taken back, so S is stored without them.
template <int TB>
INL void gdn_core_body(float* S, const float* Cp, int np, const float* C, const float* y, const float* dt, const float* sa,
                       const float* nw, float* out, int T, int spec) {
    const int h = blockIdx.x, kh = h & 15, j = threadIdx.x, w = wave();
    __shared__ float part[2];
    float* Sh = S + (size_t) h * HS * HS + j;
    float s[HS];
#pragma unroll
    for (int i = 0; i < HS; ++i) s[i] = Sh[i * HS];
    const float dth = K(dt)[h], sah = K(sa)[h], wj = nw[j];
    // A token's inputs: q and k sit in registers, two values a lane, handed out by readlane (scalar loads would wait on
    // memory 16 times)
    struct In {
        float q[2], k[2], v, z, beta, g;
    };
    auto load = [&](const float* c, int t, bool own) __attribute__((always_inline)) {
        const float* qp = c + kh * HS + lane();
        In r = {};
        r.k[0] = qp[2048], r.k[1] = qp[2048 + 64], r.v = c[4096 + h * HS + j], r.beta = c[CONV + h], r.g = c[CONV + VH + h];
        if (own) r.q[0] = qp[0], r.q[1] = qp[64], r.z = y[ix<TB>(t, CONV + h * HS + j, YROWS)];
        return r;
    };
    auto step = [&](In r, float* sq) __attribute__((always_inline)) {
        const float a = r.g + dth, g = __expf((a > 20.f ? a : log1pf(__expf(a))) * sah);
        float sk = 0.f;
#pragma unroll
        for (int i = 0; i < HS; ++i) {
            s[i] *= g;
            sk = fmaf(s[i], rl(r.k[i >> 6], i & 63), sk);
        }
        const float d = (r.v - sk) * sigm(r.beta);
        // hide that these are the same values: the compiler would keep all 128 scalars from above, far more than fit
        asm volatile("" : "+v"(r.k[0]), "+v"(r.k[1]));
#pragma unroll
        for (int i = 0; i < HS; ++i) {
            s[i] = fmaf(rl(r.k[i >> 6], i & 63), d, s[i]);
            if (sq) *sq = fmaf(s[i], rl(r.q[i >> 6], i & 63), *sq);
        }
    };
    auto finish = [&](int t, In r, float sq) __attribute__((always_inline)) {
        sq *= 0.08838834764831845f;
        const float ss = wsum(sq * sq);
        if (lane() == 0) part[w] = ss;
        __syncthreads();
        const float q = rsq((part[0] + part[1]) * (1.f / HS) + EPS);
        __syncthreads();
        out[ix<TB>(t, h * HS + j, VAL)] = sq * q * wj * sigm(r.z);
    };
    // each token's inputs are asked for while the token before it is worked on
    if (np) {
        In r = load(Cp, 0, false);
#pragma unroll 1
        for (int t = 0; t < np; ++t) {
            const In next = load(Cp + (size_t) min(t + 1, np - 1) * GC, 0, false);
            step(r, nullptr);
            r = next;
        }
    }
    if (spec && np)
#pragma unroll
        for (int i = 0; i < HS; ++i) Sh[i * HS] = s[i];
    if (T) {
        In r = load(C, 0, true);
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
            const int n = min(t + 1, T - 1);
            const In next = load(C + (size_t) n * GC, n, true);
            float sq = 0.f;
            step(r, &sq);
            finish(t, r, sq);
            r = next;
        }
    }
    if (!spec)
#pragma unroll
        for (int i = 0; i < HS; ++i) Sh[i * HS] = s[i];
}
#define F(TB)                                                                                                          \
    KERNEL __launch_bounds__(128) gdn_core_##TB(float* S, const float* Cp, int np, const float* C, const float* y,      \
                                                const float* dt, const float* sa, const float* nw, float* out, int T,   \
                                                int spec) {                                                            \
        gdn_core_body<TB>(S, Cp, np, C, y, dt, sa, nw, out, T, spec);                                                  \
    }
FEW(F)
#undef F

// The same recurrence for a prompt, spread wider. Blocks (2 * VH, 1) of 256: half a head's j a block, a quarter of its i a wave.
// One loop over i finishes token t (S += k d^T, S^T q) and begins token t + 1 (S *= g, S^T k), so the waves meet once a
// token. raw [t][VAL]: S^T q / sqrt(128).
KERNEL __launch_bounds__(256) gdn_scan(float* S, const float* C, const float* dt, const float* sa, float* raw, int T) {
    constexpr int Q = HS / 4;
    const int h = blockIdx.x >> 1, kh = h & 15, l = lane(), j = (blockIdx.x & 1) * 64 + l, w = wave();
    __shared__ float2 part[2][4][64];
    float* Sh = S + ((size_t) h * HS + w * Q) * HS + j;
    float s[Q];
#pragma unroll
    for (int i = 0; i < Q; ++i) s[i] = Sh[i * HS];
    const float dth = K(dt)[h], sah = K(sa)[h];
    struct In {
        float kq, v, beta, g;   // kq: lane i holds k[i], lane 32 + i q[i], of this wave's i
    };
    auto load = [&](int t) __attribute__((always_inline)) {
        const float* c = C + (size_t) t * GC;
        return In{c[(l < Q ? 2048 : 0) + kh * HS + w * Q + (l & (Q - 1))], c[4096 + h * HS + j], c[CONV + h], c[CONV + VH + h]};
    };
    auto gain = [&](float v) __attribute__((always_inline)) {
        const float a = v + dth;
        return __expf((a > 20.f ? a : log1pf(__expf(a))) * sah);
    };
    In r = load(0);
    float sk = 0.f, sq = 0.f;
    {
        const float g = gain(r.g);
#pragma unroll
        for (int i = 0; i < Q; ++i) s[i] *= g, sk = fmaf(s[i], rl(r.kq, i), sk);
    }
#pragma unroll 1
    for (int t = 0; t <= T; ++t) {
        const In next = load(min(t + 1, T - 1));
        float2(&m)[4][64] = part[t & 1];
        m[w][l] = make_float2(sk, sq);
        __syncthreads();
        const float2 a = m[0][l], b = m[1][l], c = m[2][l], e = m[3][l];
        if (w == 0 && t) raw[(size_t) (t - 1) * VAL + h * HS + j] = ((a.y + b.y) + (c.y + e.y)) * 0.08838834764831845f;
        if (t == T) break;
        const float d = (r.v - ((a.x + b.x) + (c.x + e.x))) * sigm(r.beta), g = t + 1 < T ? gain(next.g) : 1.f;
        sk = sq = 0.f;
#pragma unroll
        for (int i = 0; i < Q; ++i) {
            const float v = fmaf(rl(r.kq, i), d, s[i]);
            sq = fmaf(v, rl(r.kq, Q + i), sq);
            s[i] = v * g;
            sk = fmaf(s[i], rl(next.kq, i), sk);
        }
        r = next;
    }
#pragma unroll
    for (int i = 0; i < Q; ++i) Sh[i * HS] = s[i];
}
// What follows it: each head's rms norm, weight, sigmoid(z); the input of ssm_out in 16 bits. Blocks (VH, token blocks) of 128
KERNEL __launch_bounds__(128) gdn_norm(const float* raw, const float* y, const float* nw, _Float16* o, float* os, int T) {
    const int h = blockIdx.x, tb = blockIdx.y, j = threadIdx.x, w = wave();
    __shared__ float part[2][16];
    float v[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) v[t] = tb * 16 + t < T ? raw[(size_t) (tb * 16 + t) * VAL + h * HS + j] : 0.f;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        const float s = wsum(v[t] * v[t]);
        if (lane() == 0) part[w][t] = s;
    }
    __syncthreads();
    const float wj = nw[j];
#pragma unroll
    for (int t = 0; t < 16; ++t)
        v[t] *= rsq((part[0][t] + part[1][t]) * (1.f / HS) + EPS) * wj * sigm(y[((size_t) tb * YROWS + CONV + h * HS + j) * 16 + t]);
    put_halves(v, o + ((size_t) tb * VAL + h * HS + w * 64) * 16, os + ((size_t) tb * (VAL / 64) + h * 2 + w) * 16);
}

// ================================================================ attention
constexpr int QKV = NQ * 512 + 1024, HD = 256, NKV = 2, QSA_TOP = 512, QSA_DENSE = 4 * QSA_TOP + 3;
constexpr int QG = NQ % 16 ? 6 : 8, AG = NQ / QG;   // query heads a block of `attn` takes, and how many such groups
INL float rope_freq(int p) { return powf(1e7f, -(float) (2 * p) / 64.f); }
// value i (< 64: rotated NEOX style, pairs i, i + 32) of a normed head; get(i) is the normed value before the rotary
template <class G> INL float roped(int i, int pos, G&& get) {
    if (i >= 64) return get(i);
    const int p = i & 31;
    float sn, cs;
    sincosf((float) pos * rope_freq(p), &sn, &cs);
    const float a = get(p), b = get(p + 32);
    return i < 32 ? a * cs - b * sn : a * sn + b * cs;
}
// q heads normed and roped into Q [t][NQ][256]; k normed, roped and v as they are into the cache (f16, [pos][2][256]).
// y: [tb][QKV][TB], rows NQ x [q 256 | gate 256], k 2 x 256, v 2 x 256. Blocks (NQ + 4, T) of 64, 4 values a lane.
template <int TB>
INL void attn_prep_body(const float* y, const float* qn, const float* kn, float* Q, _Float16* Kc, _Float16* Vc, int pos0) {
    const int h = blockIdx.x, t = blockIdx.y, pos = pos0 + t;
    const int row = h < NQ ? h * 512 : NQ * 512 + (h - NQ) * HD;
    if (h >= NQ + 2) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = threadIdx.x * 4 + k;
            Vc[((size_t) pos * NKV + h - NQ - 2) * HD + i] = (_Float16) y[ix<TB>(t, row + i, QKV)];
        }
        return;
    }
    const float* nw = h < NQ ? qn : kn;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float v = y[ix<TB>(t, row + threadIdx.x * 4 + k, QKV)];
        s += v * v;
    }
    const float r = rsq(wsum(s) * (1.f / HD) + EPS);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x * 4 + k;
        const float v = roped(i, pos, [&](int e) { return y[ix<TB>(t, row + e, QKV)] * r * nw[e]; });
        if (h < NQ) Q[((size_t) t * NQ + h) * HD + i] = v;
        else Kc[((size_t) pos * NKV + h - NQ) * HD + i] = (_Float16) v;
    }
}
#define F(TB)                                                                                                          \
    KERNEL attn_prep_##TB(const float* y, const float* qn, const float* kn, float* Q, _Float16* Kc, _Float16* Vc,      \
                          int pos0) {                                                                                  \
        attn_prep_body<TB>(y, qn, kn, Q, Kc, Vc, pos0);                                                                \
    }
TBS(F)
#undef F

// Softmax attention of QG of the query heads of one K/V head. Blocks (AG * parts, T) of one wave; a block takes every
// parts-th run of 64 positions and leaves its maximum, sum and weighted values (attn_fin merges them).
// K phase: a lane a position. V phase: a lane 4 dims, the weights read across lanes.
// sel: [t][512] block numbers (4 positions each) for tokens whose context is past QSA_DENSE, else every position.
KERNEL __launch_bounds__(64) attn(const float* Q, const _Float16* Kc, const _Float16* Vc, const int* sel, int pos0, int parts,
                                  float* A, float* ML) {
    const int grp = blockIdx.x / parts, kv = grp * NKV / AG, pt = blockIdx.x % parts, t = blockIdx.y, l = threadIdx.x;
    const int ctx = pos0 + t + 1;
    const bool sparse = ctx / 4 > QSA_TOP;
    const int ntail = ctx & 3, n = sparse ? 4 * QSA_TOP + ntail : ctx;
    const int* sl = sel + (size_t) t * QSA_TOP;
    cfloat* q = K(Q) + ((size_t) t * NQ + grp * QG) * HD;
    float m[QG], ls[QG], acc[QG][4];
#pragma unroll
    for (int h = 0; h < QG; ++h) {
        m[h] = -INFINITY, ls[h] = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[h][k] = 0.f;
    }
#pragma unroll 1
    for (int a0 = pt * 64; a0 < n; a0 += parts * 64) {
        const int a = a0 + l;
        const bool ok = a < n;
        const int ac = ok ? a : n - 1;
        const int p = !sparse ? ac : ac < 4 * QSA_TOP ? 4 * sl[min(ac >> 2, QSA_TOP - 1)] + (ac & 3) : ctx - ntail + ac - 4 * QSA_TOP;
        const _Float16* kr = Kc + ((size_t) p * NKV + kv) * HD;
        float s[QG] = {};
#pragma unroll 4
        for (int c = 0; c < HD; c += 8) {
            const uint4 u = *(const uint4*) (kr + c);
            const u32 uu[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float kx = half_lo(uu[e >> 1] >> (16 * (e & 1)));
#pragma unroll
                for (int h = 0; h < QG; ++h) s[h] = fmaf(q[h * HD + c + e], kx, s[h]);
            }
        }
#pragma unroll
        for (int h = 0; h < QG; ++h) {
            s[h] = ok ? s[h] * (1.f / 16.f) : -INFINITY;
            const float mn = fmaxf(m[h], wmax(s[h]));
            const float f = __expf(m[h] - mn);
            m[h] = mn;
            s[h] = ok ? __expf(s[h] - mn) : 0.f;
            ls[h] = ls[h] * f + wsum(s[h]);
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[h][k] *= f;
        }
#pragma unroll 8
        for (int j = 0; j < 64; ++j) {
            const int pj = rl(p, j);
            const uint2 u = *(const uint2*) (Vc + ((size_t) pj * NKV + kv) * HD + 4 * l);
            const float v[4] = {half_lo(u.x), half_lo(u.x >> 16), half_lo(u.y), half_lo(u.y >> 16)};
#pragma unroll
            for (int h = 0; h < QG; ++h) {
                const float al = rl(s[h], j);
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[h][k] = fmaf(al, v[k], acc[h][k]);
            }
        }
    }
    const size_t o = ((size_t) t * AG + grp) * parts + pt;
#pragma unroll
    for (int h = 0; h < QG; ++h) {
        float* ap = A + (o * QG + h) * HD + 4 * l;
#pragma unroll
        for (int k = 0; k < 4; ++k) ap[k] = acc[h][k];
        if (l == 0) ML[(o * QG + h) * 2] = m[h], ML[(o * QG + h) * 2 + 1] = ls[h];
    }
}
// merges attn's parts, applies the head's gate: the input of attn_output, [tb][NQ * 256][TB]. Blocks (NQ, T) of 64
template <int TB> INL void attn_fin_body(const float* A, const float* ML, const float* y, float* out, int parts) {
    const int h = blockIdx.x, t = blockIdx.y, l = threadIdx.x;
    const size_t o = ((size_t) t * AG + h / QG) * parts;
    cfloat* ml = K(ML);
    float M = -INFINITY;
    for (int p = 0; p < parts; ++p) M = fmaxf(M, ml[((o + p) * QG + h % QG) * 2]);
    float tot = 0.f, v[4] = {};
    for (int p = 0; p < parts; ++p) {
        const size_t e = (o + p) * QG + h % QG;
        const float f = __expf(ml[e * 2] - M);
        tot += ml[e * 2 + 1] * f;
        const float* ap = A + e * HD + 4 * l;
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] += ap[k] * f;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = 4 * l + k;
        out[ix<TB>(t, h * HD + i, NQ * HD)] = v[k] / tot * sigm(y[ix<TB>(t, h * 512 + HD + i, QKV)]);
    }
}
#define F(TB)                                                                                                          \
    KERNEL attn_fin_##TB(const float* A, const float* ML, const float* y, float* out, int parts) {                     \
        attn_fin_body<TB>(A, ML, y, out, parts);                                                                       \
    }
TBS(F)
#undef F

// ---------------------------------------------------------------- the attention's sparse index (QSA)
// y: [tb][640][TB], 4 query heads x 128 then the key. Blocks (5, T) of 64, 2 values a lane. Parts 0..3: a query head,
// normed and roped. Part 4: the raw key, and at every 4th position the block's pooled key (mean of 4 raw keys, normed,
// roped at the block's first position).
template <int TB>
INL void idx_prep_body(const float* y, const float* qn, const float* kn, float* iq, _Float16* raw, _Float16* pool, int pos0) {
    const int h = blockIdx.x, t = blockIdx.y, pos = pos0 + t, l = threadIdx.x;
    if (h < 4) {
        auto g = [&](int e) { return y[ix<TB>(t, h * 128 + e, 640)]; };
        const float a = g(2 * l), b = g(2 * l + 1);
        const float r = rsq(wsum(a * a + b * b) * (1.f / 128) + EPS);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int i = 2 * l + k;
            iq[((size_t) t * 4 + h) * 128 + i] = roped(i, pos, [&](int e) { return g(e) * r * qn[e]; });
        }
        return;
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) raw[(size_t) pos * 128 + 2 * l + k] = (_Float16) y[ix<TB>(t, 512 + 2 * l + k, 640)];
    if ((pos & 3) != 3) return;
    const int b0 = pos - 3;
    auto g = [&](int e) {
        float s = 0.f;
#pragma unroll
        for (int m = 0; m < 4; ++m)
            s += b0 + m >= pos0 ? f2h2f(y[ix<TB>(b0 + m - pos0, 512 + e, 640)]) : (float) raw[(size_t) (b0 + m) * 128 + e];
        return s * 0.25f;
    };
    const float a = g(2 * l), b = g(2 * l + 1);
    const float r = rsq(wsum(a * a + b * b) * (1.f / 128) + EPS);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = 2 * l + k;
        pool[(size_t) (pos >> 2) * 128 + i] = (_Float16) roped(i, b0, [&](int e) { return g(e) * r * kn[e]; });
    }
}
#define F(TB)                                                                                                          \
    KERNEL idx_prep_##TB(const float* y, const float* qn, const float* kn, float* iq, _Float16* raw, _Float16* pool,   \
                         int pos0) {                                                                                   \
        idx_prep_body<TB>(y, qn, kn, iq, raw, pool, pos0);                                                             \
    }
TBS(F)
#undef F
// score[t][b] = sum over heads of relu(q_h . key_b) / sqrt(128) for the blocks token t sees. Blocks (max/64, T) of 64
KERNEL idx_score(const float* iq, const _Float16* pool, float* sc, int stride, int pos0) {
    const int t = blockIdx.y, nv = (pos0 + t + 1) >> 2, j = blockIdx.x * 64 + threadIdx.x;
    if (nv <= QSA_TOP || (int) blockIdx.x * 64 >= nv) return;
    const _Float16* kr = pool + (size_t) min(j, nv - 1) * 128;
    cfloat* q = K(iq) + (size_t) t * 512;
    float d[4] = {};
#pragma unroll 4
    for (int c = 0; c < 128; c += 8) {
        const uint4 u = *(const uint4*) (kr + c);
        const u32 uu[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float kx = half_lo(uu[e >> 1] >> (16 * (e & 1)));
#pragma unroll
            for (int h = 0; h < 4; ++h) d[h] = fmaf(q[h * 128 + c + e], kx, d[h]);
        }
    }
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < 4; ++h) s += fmaxf(d[h], 0.f) * 0.08838834764831845f;
    if (j < nv) sc[(size_t) t * stride + j] = s;
}
// the 512 highest scores' blocks in ascending order, the lower block on a tie. The 512th value by radix counting on
// the bits of the (non-negative) scores, then a compaction. Blocks (1, T) of 1024
KERNEL __launch_bounds__(1024) idx_sel(const float* sc, int stride, int* sel, int pos0) {
    const int t = blockIdx.x, nv = (pos0 + t + 1) >> 2, tid = threadIdx.x, w = wave();
    if (nv <= QSA_TOP) return;
    const u32* v = (const u32*) (sc + (size_t) t * stride);
    __shared__ int hist[256];
    __shared__ int cg[16], ce[16];
    u32 prefix = 0;
    int need = QSA_TOP;   // how many to take among the values that share the prefix so far
#pragma unroll 1
    for (int sh = 24; sh >= 0; sh -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < nv; i += 1024)
            if (sh == 24 || (v[i] >> (sh + 8)) == prefix) atomicAdd(&hist[(v[i] >> sh) & 255u], 1);
        __syncthreads();
        int b = 255;
        for (; b > 0 && hist[b] < need; --b) need -= hist[b];
        prefix = (prefix << 8) | (u32) b;
        __syncthreads();
    }
    int eq0 = 0, out0 = 0;   // equal values seen, entries written
    for (int i0 = 0; i0 < nv; i0 += 1024) {
        const int i = i0 + tid;
        const u32 x = i < nv ? v[i] : 0u;
        const bool gt = i < nv && x > prefix, eq = i < nv && x == prefix;
        const unsigned long long be = __ballot(eq);
        if (lane() == 0) ce[w] = __popcll(be);
        __syncthreads();
        int er = eq0 + __mbcnt_hi((u32) (be >> 32), __mbcnt_lo((u32) be, 0)), et = 0;
        for (int k = 0; k < 16; ++k) {
            if (k < w) er += ce[k];
            et += ce[k];
        }
        const bool keep = gt || (eq && er < need);
        const unsigned long long bk = __ballot(keep);
        if (lane() == 0) cg[w] = __popcll(bk);
        __syncthreads();
        int o = out0 + __mbcnt_hi((u32) (bk >> 32), __mbcnt_lo((u32) bk, 0)), kt = 0;
        for (int k = 0; k < 16; ++k) {
            if (k < w) o += cg[k];
            kt += cg[k];
        }
        if (keep && o < QSA_TOP) sel[(size_t) t * QSA_TOP + o] = i;
        eq0 += et, out0 += kt;
        __syncthreads();
    }
}

// ================================================================ mixture of experts
// top TOPK of the EXPERTS router logits (the lower expert on a tie), weights = their softmax. y: [tb][parts][RROWS][TB], to be
// summed; w[t][TOPK] is the shared expert's sigmoid gate. Blocks (T) of 64, EXPERTS / 64 experts a lane
template <int TB> INL void route_body(const float* y, int* sel, float* ws, int parts) {
    const int t = blockIdx.x, l = threadIdx.x;
    constexpr int NP = N / 512, EL = EXPERTS / 64;
    auto logit = [&](int c) __attribute__((always_inline)) {
        const float* q = y + ix<TB>(t, c, parts * RROWS);
        if (parts == 1) return q[0];
        const float s = (q[0] + q[RROWS * TB]) + (q[2 * RROWS * TB] + q[3 * RROWS * TB]);   // 1 or NP
        return NP == 5 ? s + q[4 * RROWS * TB] : s;
    };
    float v[EL];
#pragma unroll
    for (int k = 0; k < EL; ++k) v[k] = logit(EL * l + k);
    float p[TOPK], tot = 0.f;
#pragma unroll 1
    for (int r = 0; r < TOPK; ++r) {
        float lm = v[0];
        int k = 0;
#pragma unroll
        for (int i = 1; i < EL; ++i) k = v[i] > lm ? i : k, lm = fmaxf(lm, v[i]);
        const float m = wmax(lm);
        const int at = __ffsll(__ballot(lm == m)) - 1;
        const int kk = rl(k, at);
        if (l == at) {
            sel[(size_t) t * TOPK + r] = EL * at + kk;
            v[kk] = -INFINITY;
        }
        p[r] = m;
    }
#pragma unroll
    for (int r = 0; r < TOPK; ++r) tot += __expf(p[r] - p[0]);
    if (l == 0) {
#pragma unroll
        for (int r = 0; r < TOPK; ++r) ws[(size_t) t * PICKS + r] = __expf(p[r] - p[0]) / tot;
        ws[(size_t) t * PICKS + TOPK] = sigm(logit(EXPERTS));
    }
}
#define F(TB) KERNEL route_##TB(const float* y, int* sel, float* ws, int parts) { route_body<TB>(y, sel, ws, parts); }
TBS(F)
#undef F

// does nothing: what a launch costs
KERNEL nothing() {}

// n words, within a card or to and from system RAM. Blocks of 256
KERNEL copy_words(const u32* a, u32* b, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) b[i] = a[i];
}

constexpr int FRG = FF / 64, NG = N / 64, NH = N / 512, GUB = 128 * NH;   // row groups; GUB: threads of a gate | up block
// sum_c W[this lane's row][c] x[c] over n times 64 columns: a[k] for row at[k] (stride C) of x
template <int TY, int n, int K> INL void cols_n(const u32* p, const float* x, const int (&row)[4], int C, int c0, float (&out)[4], const u32* tab) {
    cfloat* xs[K];
#pragma unroll
    for (int k = 0; k < K; ++k) xs[k] = ::K(x) + (size_t) (u32) __builtin_amdgcn_readfirstlane(row[k]) * C;   // the same in all lanes
    float a[K] = {};
    if constexpr (n % 4 == 0)
#pragma unroll 1
        for (int i = 0; i < n / 4; ++i) rows256<TY, K>(a, p + i * sw<TY>() * 64, xs, c0 + i * 256, tab);
    else rows256<TY, K, n>(a, p, xs, c0, tab);
#pragma unroll
    for (int k = 0; k < K; ++k) out[k] = a[k];
}
template <int TY, int n> INL void moe_rows(int k, const u32* p, const float* x, const int (&row)[4], int C, int c0, float (&out)[4], const u32* tab) {
    if (k == 1) cols_n<TY, n, 1>(p, x, row, C, c0, out, tab);
    else if (k == 2) cols_n<TY, n, 2>(p, x, row, C, c0, out, tab);
    else if (k == 3) cols_n<TY, n, 3>(p, x, row, C, c0, out, tab);
    else cols_n<TY, n, 4>(p, x, row, C, c0, out, tab);
}
// the same for one x
template <int TY, int n> INL float row_sum(const u32* p, cfloat* x, const u32* tab) {
    float a[1] = {};
    if constexpr (n % 4 == 0)
#pragma unroll
        for (int i = 0; i < n / 4; ++i) super256<TY, 1, 2>(a, p + i * sw<TY>() * 64, x + i * 256, 0, tab);
    else super256<TY, 1, 2, n>(a, p, x, 0, tab);
    return a[0];
}
// the waves' parts: the gate's are 0 .. NH - 1, the up's follow
#define PART_SUM(first, rest)                                                                                          \
    [&](int s) {                                                                                                       \
        const float q = (part[s] first rest + part[s + 1] first rest) + (part[s + 2] first rest + part[s + 3] first rest); \
        return NH == 5 ? q + part[s + NH - 1] first rest : q;                                                          \
    }
// One token: h[e] = silu(gate_e . x) * (up_e . x), e < TOPK routed, e = TOPK the shared expert; sel: where they are in G, U and
// Dn. x: [N]. Blocks (PICKS * FRG) of GUB; waves 0 .. NH - 1 the gate's parts of 512 columns, the others the up's
template <int TY, int TS>
// k >= 0 (kernels/pair.h): half the row groups of each expert, k FRG / 2 ..; each row also to `far`
INL void moe_gu_body(const u32* G, const u32* U, const u32* sG, const u32* sU, const int* sel, const float* x, float* h,
                     int k = -1, float* far = nullptr) {
    const int e = k < 0 ? blockIdx.x / FRG : blockIdx.x / (FRG / 2), w = wave(), l = lane(), cs = (w % NH) * 2;
    const int rg = k < 0 ? blockIdx.x % FRG : k * (FRG / 2) + blockIdx.x % (FRG / 2);
    __shared__ float part[2 * NH][64];
    TABLE(TY, tab)
    cfloat* xs = K(x) + cs * 256;
    if (e < TOPK) part[w][l] = row_sum<TY, 8>((w < NH ? G : U) + (((size_t) K(sel)[e] * FRG + rg) * (2 * NH) + cs) * sw<TY>() * 64 + l, xs, tab);
    else part[w][l] = row_sum<TS, 8>((w < NH ? sG : sU) + ((size_t) rg * (2 * NH) + cs) * sw<TS>() * 64 + l, xs, tab);
    __syncthreads();
    if (w == 0) {
        auto sum = PART_SUM([l], );
        const float v = silu(sum(0)) * sum(NH);
        h[(size_t) e * FF + rg * 64 + l] = v;
        if (far) far[(size_t) e * FF + rg * 64 + l] = v;
    }
}
template <int TY> INL constexpr int down_words() { return FRG * sw<TY>() / 4; }   // a lane's words of a row of `down`
// y = sum_e ws[e] down_e . h[e]. Blocks (NG) of 64 * PICKS: a wave an expert
template <int TY, int TS>
// rg0, far: as in moe_gu_body
INL void moe_down_body(const u32* Dn, const u32* sD, const int* sel, const float* ws, const float* h, float* y,
                       int rg0 = 0, float* far = nullptr) {
    const int rg = rg0 + blockIdx.x, w = wave(), l = lane();
    __shared__ float part[PICKS][64];
    cfloat* xs = K(h) + (size_t) w * FF;
    float a;
    if (w < TOPK) a = row_sum<TY, FRG>(Dn + ((size_t) K(sel)[w] * NG + rg) * down_words<TY>() * 64 + l, xs, nullptr);
    else a = row_sum<TS, FRG>(sD + (size_t) rg * down_words<TS>() * 64 + l, xs, nullptr);
    part[w][l] = a * K(ws)[w];
    __syncthreads();
    if (w == 0) {
        float s = part[0][l];
#pragma unroll
        for (int k = 1; k < PICKS; ++k) s += part[k][l];
        y[rg * 64 + l] = s;
        if (far) far[rg * 64 + l] = s;
    }
}
// moe_down_body's work over twice the blocks, so that all 64 compute units read: (NG * 2) of 64 * PICKS, block 2 rg + c the
// columns c FF / 2 .. of every pick. Each writes its sum to half[c]; the second of the two to finish adds half[0] + half[1]
// into y. cnt[rg] goes up by 2 a launch.
template <int TY, int TS>
INL void moe_down2_body(const u32* Dn, const u32* sD, const int* sel, const float* ws, const float* h, float* y, float* half,
                        unsigned* cnt) {
    const int rg = blockIdx.x >> 1, c = blockIdx.x & 1, w = wave(), l = lane();
    __shared__ float part[PICKS][64];
    __shared__ bool last;
    cfloat* xs = K(h) + (size_t) w * FF + c * (FF / 2);
    float a;
    if (w < TOPK) a = row_sum<TY, FRG / 2>(Dn + (((size_t) K(sel)[w] * NG + rg) * down_words<TY>() + c * (down_words<TY>() / 2)) * 64 + l, xs, nullptr);
    else a = row_sum<TS, FRG / 2>(sD + ((size_t) rg * down_words<TS>() + c * (down_words<TS>() / 2)) * 64 + l, xs, nullptr);
    part[w][l] = a * K(ws)[w];
    __syncthreads();
    if (w == 0) {
        float s = part[0][l];
#pragma unroll
        for (int k = 1; k < PICKS; ++k) s += part[k][l];
        half[c * N + rg * 64 + l] = s;
        __threadfence();
        if (l == 0) last = atomicAdd(cnt + rg, 1u) & 1u;
    }
    __syncthreads();
    if (w == 0 && last) {
        __threadfence();
        // the other block's half is in L2, not in this unit's L1
        auto get = [&](int i) { return __int_as_float(__hip_atomic_load((int*) half + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)); };
        y[rg * 64 + l] = get(rg * 64 + l) + get(N + rg * 64 + l);
    }
}
// A window's T <= 8 tokens often want the same experts (35 different ones among the 64 picks of 8 tokens), so there a
// weight is read once for up to 4 tokens. Job i < TOPK T belongs to pick i (token * TOPK + rank) and does the picks of the same
// expert from i on; it is empty when an earlier job has pick i. Jobs TOPK T + j: the shared expert for tokens 4 j to 4 j + 3.
// Picks below 0 are skipped (share.h). at: rows of h, token * PICKS + rank (rank TOPK: the shared expert). Returns how many.
INL int moe_job(const int* sel, int i, int T, int (&at)[4]) {
    if (i >= TOPK * T) {
        const int t = (i - TOPK * T) * 4, n = min(4, T - t);
#pragma unroll
        for (int k = 0; k < 4; ++k) at[k] = (t + k) * PICKS + TOPK;
        return n;
    }
    const int l = lane(), mine = K(sel)[i];
    if (mine < 0) return 0;   // another card's
    unsigned long long m[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) m[k] = TOPK * 8 > 64 * k ? __ballot(l + 64 * k < TOPK * T && sel[l + 64 * k < TOPK * T ? l + 64 * k : 0] == mine) : 0ull;
    const unsigned long long below = (1ull << (i & 63)) - 1;
    const int before = i < 64 ? __popcll(m[0] & below) : __popcll(m[0]) + __popcll(m[1] & below);
    if (before & 3) return 0;
    if (i < 64) m[0] &= ~below;
    else m[0] = 0, m[1] &= ~below;
    int n = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        at[k] = 0;
        if (m[0] | m[1]) {
            const int q = m[0] ? 0 : 1, j = __ffsll(m[q]) - 1 + 64 * q;
            at[k] = j / TOPK * PICKS + j % TOPK;
            m[q] &= m[q] - 1, ++n;
        }
    }
    return n;
}
// blocks (jobs * FRG) of GUB: waves as in moe_gu_body
template <int TY, int TS>
INL void moe_guw_body(const u32* G, const u32* U, const u32* sG, const u32* sU, const int* sel, const float* rows, float* h, int T) {
    const int i = blockIdx.x / FRG, rg = blockIdx.x % FRG, w = wave(), l = lane(), cs = (w % NH) * 2;
    __shared__ float part[2 * NH][64][4];
    int at[4], tok[4];
    const int n = moe_job(sel, i, T, at);
    if (!n) return;
    TABLE(TY, tab)
#pragma unroll
    for (int k = 0; k < 4; ++k) tok[k] = at[k] / PICKS;
    float a[4] = {};
    if (i < TOPK * T) moe_rows<TY, 8>(n, (w < NH ? G : U) + (((size_t) K(sel)[i] * FRG + rg) * (2 * NH) + cs) * sw<TY>() * 64 + l, rows, tok, N, cs * 256, a, tab);
    else moe_rows<TS, 8>(n, (w < NH ? sG : sU) + ((size_t) rg * (2 * NH) + cs) * sw<TS>() * 64 + l, rows, tok, N, cs * 256, a, tab);
    for (int k = 0; k < n; ++k) part[w][l][k] = a[k];
    __syncthreads();
    if (w == 0)
        for (int k = 0; k < n; ++k) {
            auto sum = PART_SUM([l], [k]);
            h[(size_t) at[k] * FF + rg * 64 + l] = silu(sum(0)) * sum(NH);
        }
}
// jy[token * PICKS + rank][N] = down_e . h of the same row. Blocks (NG, jobs) of 128: a
// wave takes half of the columns
template <int TY, int TS>
INL void moe_downw_body(const u32* Dn, const u32* sD, const int* sel, const float* h, float* jy, int T) {
    const int rg = blockIdx.x, i = blockIdx.y, w = wave(), l = lane();
    __shared__ float part[64][4];
    int at[4];
    const int n = moe_job(sel, i, T, at);
    if (!n) return;
    float a[4] = {};
    if (i < TOPK * T) moe_rows<TY, FRG / 2>(n, Dn + (((size_t) K(sel)[i] * NG + rg) * 2 + w) * (down_words<TY>() / 2) * 64 + l, h, at, FF, w * FF / 2, a, nullptr);
    else moe_rows<TS, FRG / 2>(n, sD + ((size_t) rg * 2 + w) * (down_words<TS>() / 2) * 64 + l, h, at, FF, w * FF / 2, a, nullptr);
    if (w == 1) for (int k = 0; k < n; ++k) part[l][k] = a[k];
    __syncthreads();
    if (w == 0) for (int k = 0; k < n; ++k) jy[(size_t) at[k] * N + rg * 64 + l] = a[k] + part[l][k];
}
// y[c][t] = sum_e ws[t][e] jy[t][e][c]. Blocks (NG, T) of 64
KERNEL __launch_bounds__(64) moe_sumw(const float* __restrict__ jy, const float* ws, float* __restrict__ y, int TB) {
    const int c = blockIdx.x * 64 + threadIdx.x, t = blockIdx.y;
    float v[PICKS];
#pragma unroll
    for (int k = 0; k < PICKS; ++k) v[k] = jy[(size_t) (t * PICKS + k) * N + c];
    float s = v[0] * K(ws)[t * PICKS];
#pragma unroll
    for (int k = 1; k < PICKS; ++k) s += v[k] * K(ws)[t * PICKS + k];
    y[c * TB + t] = s;
}
#define MOEGU(TY, TS)                                                                                                  \
    KERNEL __launch_bounds__(GUB) moe_guw_##TY##_##TS(const u32* G, const u32* U, const u32* sG, const u32* sU,        \
                                                      const int* sel, const float* rows, float* h, int T) {            \
        moe_guw_body<TY, TS>(G, U, sG, sU, sel, rows, h, T);                                                           \
    }                                                                                                                  \
    KERNEL __launch_bounds__(GUB) moe_gu1_##TY##_##TS(const u32* G, const u32* U, const u32* sG, const u32* sU,        \
                                                      const int* sel, const float* x, float* h) {                      \
        moe_gu_body<TY, TS>(G, U, sG, sU, sel, x, h);                                                                  \
    }
#define MOEDN(TY, TS)                                                                                                  \
    KERNEL __launch_bounds__(128) moe_downw_##TY##_##TS(const u32* Dn, const u32* sD, const int* sel, const float* h,   \
                                                       float* jy, int T) {                                             \
        moe_downw_body<TY, TS>(Dn, sD, sel, h, jy, T);                                                                 \
    }                                                                                                                  \
    KERNEL __launch_bounds__(64 * PICKS) moe_down2_##TY##_##TS(const u32* Dn, const u32* sD, const int* sel,            \
                                                              const float* ws, const float* h, float* y, float* half,  \
                                                              unsigned* cnt) {                                         \
        moe_down2_body<TY, TS>(Dn, sD, sel, ws, h, y, half, cnt);                                                      \
    }
#ifdef FLASH
// the types in Unsloth's UD-IQ4_XS and in the draft layer's Q4_K_M and Q8_0
MOEGU(18, 14) MOEGU(22, 14) MOEGU(23, 14) MOEGU(18, 8) MOEGU(22, 8) MOEGU(23, 8) MOEGU(12, 12) MOEGU(12, 8) MOEGU(8, 8)
MOEDN(6, 8) MOEDN(8, 8) MOEDN(20, 8) MOEDN(42, 8)
#else
#define MOEFS(TY, TS) MOEGU(TY, TS) MOEDN(TY, TS)
MOEFS(8, 8) MOEFS(12, 8) MOEFS(13, 8) MOEFS(14, 8) MOEFS(13, 13)
#endif

// ---------------------------------------------------------------- many tokens
// Sorts the chunk's T * TOPK (token, expert) pairs into jobs of up to 16 pairs of one expert; a pair whose sel is below 0 waits.
// jobs[0]: how many; jexp [job]: sel; jpair [job][16]: token * TOPK + rank, or -1. One block of EXPERTS
KERNEL __launch_bounds__(EXPERTS) moe_jobs(const int* sel, int T, int* njobs, int* jexp, int* jpair) {
    __shared__ int cnt[EXPERTS], base[EXPERTS];
    const int i = threadIdx.x;
    cnt[i] = 0;
    __syncthreads();
    for (int p = i; p < T * TOPK; p += EXPERTS)
        if (sel[p] >= 0) atomicAdd(&cnt[sel[p]], 1);
    __syncthreads();
    if (i == 0) {
        int b = 0;
        for (int e = 0; e < EXPERTS; ++e) base[e] = b, b += (cnt[e] + 15) >> 4;
        njobs[0] = b;
    }
    __syncthreads();
    for (int j = 0; j < (cnt[i] + 15) >> 4; ++j) {
        jexp[base[i] + j] = i;
        for (int s = 0; s < 16; ++s) jpair[(base[i] + j) * 16 + s] = -1;
    }
    __syncthreads();
    cnt[i] = 0;
    __syncthreads();
    for (int p = i; p < T * TOPK; p += EXPERTS) {
        const int e = sel[p];
        if (e < 0) continue;
        const int k = atomicAdd(&cnt[e], 1);
        jpair[(base[e] + (k >> 4)) * 16 + (k & 15)] = p;
    }
}
// the shared expert's h from its stacked gate | up product [tb][2 * FF][16]. Blocks (FRG, token blocks) of 64
KERNEL swiglu16(const float* gu, float* h) {
    const int r = blockIdx.x * 64 + threadIdx.x, tb = blockIdx.y;
#pragma unroll
    for (int s = 0; s < 16; ++s)
        h[((size_t) tb * FF + r) * 16 + s] = silu(gu[((size_t) tb * 2 * FF + r) * 16 + s]) * gu[((size_t) tb * 2 * FF + FF + r) * 16 + s];
}

// ================================================================ the engram (PLE) layer
// y: [tb][D + N][TB]: the key's 4 x N rows, then the value's N. For stream c: score = key_c . query_c / sqrt(N)
// (key and the residual rms-normed), gated = value * sigmoid(sign(score) sqrt|score|), gn = the conv's normed input.
// Blocks (4, T) of 64, 32 values a lane; gated, gn: [t][D]
template <int TB>
INL void ple_gate_body(const float* y, const float* res, const float* nk, const float* nq, const float* nc, float* gated, float* gn) {
    const int c = blockIdx.x, t = blockIdx.y, l = threadIdx.x;
    float sk = 0.f, sq = 0.f, kq = 0.f, sv = 0.f;
#pragma unroll 4
    for (int i = c * N + l; i < (c + 1) * N; i += 64) {
        const float k = y[ix<TB>(t, i, D + N)], r = res[ix<TB>(t, i, D)], v = y[ix<TB>(t, D + i % N, D + N)];
        sk += k * k, sq += r * r, kq += (k * nk[i]) * (r * nq[i]), sv += v * v;
    }
    sk = wsum(sk), sq = wsum(sq), kq = wsum(kq), sv = wsum(sv);
    const float s = kq * rsq(sk * (1.f / N) + EPS) * rsq(sq * (1.f / N) + EPS) * rsq((float) N);
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float g = sigm(s > 0.f ? mag : s < 0.f ? -mag : 0.f);
    const float r = rsq(sv * g * g * (1.f / N) + EPS);
#pragma unroll 4
    for (int i = c * N + l; i < (c + 1) * N; i += 64) {
        const float v = y[ix<TB>(t, D + i % N, D + N)] * g;
        gated[(size_t) t * D + i] = v;
        gn[(size_t) t * D + i] = v * r * nc[i];
    }
}
// res += gated + silu(conv(gn)): depthwise, kernel 4, dilation 3. h0 / h1: the 9 inputs before / after this chunk,
// newest first, [9 + 7][D]; the first skip of h0 were taken back. Blocks (D / 64, T) of 64; the first row's blocks also leave h1
template <int TB> INL void ple_conv_body(const float* gated, const float* gn, const float* cw, const float* h0, float* h1, float* res, int T,
                                        int skip, int spec) {
    const int i = blockIdx.x * 64 + threadIdx.x, t = blockIdx.y;
    auto in = [&](int u) { return u >= 0 ? gn[(size_t) u * D + i] : h0[(size_t) (-u - 1 + skip) * D + i]; };
    const float4 w = *(const float4*) (cw + 4 * i);
    const float o = w.x * in(t - 9) + w.y * in(t - 6) + w.z * in(t - 3) + w.w * in(t);
    res[ix<TB>(t, i, D)] += gated[(size_t) t * D + i] + silu(o);
    if (t == 0)
        for (int k = 0; k < (spec ? 8 + T : 9); ++k) h1[(size_t) k * D + i] = in(T - 1 - k);
}
#define F(TB)                                                                                                          \
    KERNEL ple_gate_##TB(const float* y, const float* res, const float* nk, const float* nq, const float* nc,          \
                         float* gated, float* gn) {                                                                    \
        ple_gate_body<TB>(y, res, nk, nq, nc, gated, gn);                                                              \
    }                                                                                                                  \
    KERNEL ple_conv_##TB(const float* gated, const float* gn, const float* cw, const float* h0, float* h1, float* res, \
                         int T, int skip, int spec) {                                                                  \
        ple_conv_body<TB>(gated, gn, cw, h0, h1, res, T, skip, spec);                                                  \
    }
TBS(F)
#undef F

// ================================================================ output
// argmax_TB, then argmax_all. For each token t of v [n][TB]: the index of the largest of n logits, the lowest on a tie, in
// out[t][0]. For token `share` (-1: none) also its softmax share among the n, as a float's bits, in out[share][1].
// First every block's largest, its index and its sum of exp(value - largest): part [TB][AB]. Blocks (AB) of 64
constexpr int AB = 256;   // blocks
template <int TB> INL void argmax_body(const float* v, int n, int share, float4* part) {
    const int l = lane(), t = l % TB, all = n * TB;
    float m = -INFINITY, sum = 0.f;   // sum: of exp(value - m)
    int at = 0x7fffffff;
#pragma unroll 1
    for (int i = blockIdx.x * 64 + l; i < all; i += 4 * AB * 64) {
        float x[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) x[k] = v[i + k * AB * 64 < all ? i + k * AB * 64 : i];
        asm volatile("" : "+v"(x[0]), "+v"(x[1]), "+v"(x[2]), "+v"(x[3]));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = i + k * AB * 64;
            if (j >= all) break;
            const float d = x[k] - m;
            if (share >= 0) sum = d > 0.f ? sum * __expf(-d) + 1.f : sum + __expf(d);
            if (d > 0.f) m = x[k], at = j / TB;
        }
    }
#pragma unroll
    for (int k = 0; k < TB; ++k) {
        const float wm = wmax(t == k ? m : -INFINITY);
        int mn = 0x7fffffff;
        for (unsigned long long b = __ballot(t == k && m == wm); b; b &= b - 1) mn = min(mn, rl(at, __ffsll(b) - 1));
        const float s = share == k ? wsum(t == k ? sum * __expf(m - wm) : 0.f) : 0.f;
        if (l == 0) part[k * AB + blockIdx.x] = make_float4(wm, __builtin_bit_cast(float, mn), s, 0.f);
    }
}
KERNEL __launch_bounds__(64) argmax_1(const float* v, int n, int share, float4* part) { argmax_body<1>(v, n, share, part); }
KERNEL __launch_bounds__(64) argmax_4(const float* v, int n, int share, float4* part) { argmax_body<4>(v, n, share, part); }
KERNEL __launch_bounds__(64) argmax_8(const float* v, int n, int share, float4* part) { argmax_body<8>(v, n, share, part); }
// The blocks' results together. Blocks (T) of 64
KERNEL __launch_bounds__(64) argmax_all(const float4* part, int share, int* out) {
    const int l = lane(), t = blockIdx.x;
    float4 p[AB / 64];
    float m = -INFINITY, sum = 0.f;
#pragma unroll
    for (int k = 0; k < AB / 64; ++k) p[k] = part[t * AB + k * 64 + l], m = fmaxf(m, p[k].x);
    const float top = wmax(m);
    int at = 0x7fffffff;
#pragma unroll
    for (int k = 0; k < AB / 64; ++k) {
        if (p[k].x == top) at = min(at, __builtin_bit_cast(int, p[k].y));
        sum += p[k].z * __expf(p[k].x - top);
    }
    int mn = 0x7fffffff;
    for (unsigned long long b = __ballot(m == top); b; b &= b - 1) mn = min(mn, rl(at, __ffsll(b) - 1));
    sum = wsum(sum);
    if (l == 0) {
        out[2 * t] = mn;
        if (t == share) out[2 * t + 1] = __builtin_bit_cast(int, 1.f / sum);
    }
}
// logits [n][TB] -> [t][n]. Blocks (n / 64) of 64
KERNEL __launch_bounds__(64) logit_rows(const float* __restrict__ v, int TB, float* __restrict__ o, int n, int T) {
    const int i = blockIdx.x * 64 + threadIdx.x;
    for (int t = 0; t < T; ++t) o[(size_t) t * n + i] = v[(size_t) i * TB + t];
}

// ================================================================ the draft layer (MTP)
// row r of a residual [tb][D][TB] as [D]. Blocks (D / 64) of 64
KERNEL take_row(const float* h, int TB, int r, float* o) {
    const int c = blockIdx.x * 64 + threadIdx.x;
    o[c] = h[((size_t) (r / TB) * D + c) * TB + r % TB];
}
// The input of eh_proj for T (token, hidden state before it) pairs, a stream at a time:
// x [tb][4 streams][2 N][TB] = [rms-normed embedding * enorm | rms-normed stream * hnorm].
// e: [t][N]. Token t's hidden state is row t + first of h ([tb][D][HTB]); before row 0 it is h0 [D].
// Blocks (5, T) of 64: a stream each, then the embedding
template <int TB>
INL void mtp_in_body(const float* e, const float* h, int HTB, int first, const float* h0, const float* en, const float* hn, float* x) {
    const int b = blockIdx.x, t = blockIdx.y, r = t + first;
    auto at = [&](int c) {
        return b == HC ? e[(size_t) t * N + c] : r < 0 ? h0[b * N + c] : h[((size_t) (r / HTB) * D + b * N + c) * HTB + r % HTB];
    };
    float s = 0.f;
#pragma unroll 4
    for (int c = threadIdx.x; c < N; c += 64) {
        const float v = at(c);
        s += v * v;
    }
    const float q = rsq(wsum(s) * (1.f / N) + EPS);
    auto to = [&](int stream, int c) { return ((size_t) ((t / TB) * HC + stream) * 2 * N + c) * TB + t % TB; };
#pragma unroll 4
    for (int c = threadIdx.x; c < N; c += 64) {
        const float v = at(c) * q;
        if (b < HC) x[to(b, N + c)] = v * hn[b * N + c];
        else
#pragma unroll
            for (int k = 0; k < HC; ++k) x[to(k, c)] = v * en[c];
    }
}
#define F(TB)                                                                                                          \
    KERNEL mtp_in_##TB(const float* e, const float* h, int HTB, int first, const float* h0, const float* en,           \
                       const float* hn, float* x) {                                                                    \
        mtp_in_body<TB>(e, h, HTB, first, h0, en, hn, x);                                                              \
    }
TBS(F)
#undef F

#include "dflash.h"
#ifdef FLASH
#include "cache.h"
#else
#include "share.h"
#include "rows.h"
#include "wide.h"
#include "pair.h"
#endif
