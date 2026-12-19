// Matrix products in packed 16-bit floats, for prompts (16 tokens a block): gfx900 multiplies and adds two of them a lane
// and clock. Inputs are stored as [token block][columns][16] halves next to a scale for every 64 columns and token,
// [token block][columns / 64][16] floats: a power of two that puts the largest of them between 128 and 256, so that
// products with a weight stay clear of the numbers below 6e-5, where halves lose digits. 16 products are summed up in 16
// bits, then the sums in 32.
#pragma once
#include "common.h"

typedef _Float16 half2 __attribute__((ext_vector_type(2)));
typedef const __attribute__((address_space(4))) _Float16 chalf;
INL chalf* K(const _Float16* p) { return (chalf*) p; }

// the power of two a group of values with this largest magnitude is divided by
INL float half_scale(float most) {
    return most > 0.f && most < 3e38f ? __builtin_ldexpf(1.f, __builtin_amdgcn_frexp_exp(most) - 8) : 1.f;
}
constexpr int RUN = 16;   // products a sum takes in 16 bits; longer runs are hardly faster and less exact
// a[t] += W[row of this lane][CELLS * 64 columns] . x[t] for the first 2 P of the 16 tokens
template <int TY, int P = 8, int CELLS = 4> INL void superh(float (&a)[16], const u32* p, chalf* x, cfloat* sc, const u32* tab = nullptr) {
    f32x16 v[4];
    half2 b[P] = {};
    unpack256<TY, CELLS>(p, [&](int c, auto w) __attribute__((always_inline)) {
        const int k = c & 7;
        if (k == 0) {
            cf32x16* q = (cf32x16*) (x + c * 16);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = q[i];
            asm volatile("" : "+s"(v[0]), "+s"(v[1]), "+s"(v[2]), "+s"(v[3]));
        }
        const half2 h = (half2) (_Float16) w;
#pragma unroll
        for (int i = 0; i < P; ++i) b[i] = __builtin_elementwise_fma(h, __builtin_bit_cast(half2, (float) v[k >> 1][(k & 1) * 8 + i]), b[i]);
        if ((c & (RUN - 1)) == RUN - 1) {
            const f32x16 s = *(cf32x16*) (sc + (c >> 6) * 16);
#pragma unroll
            for (int i = 0; i < P; ++i) {
                asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel_hi:[1,0,0]" : "+v"(a[2 * i]) : "v"(b[i]), "s"(s[2 * i]));
                asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(a[2 * i + 1]) : "v"(b[i]), "s"(s[2 * i + 1]));
            }
#pragma unroll
            for (int i = 0; i < P; ++i) b[i] = (half2) (_Float16) 0.f;
        }
    }, 0, tab);
}
// [tb][C][16] floats -> halves and their scales. Blocks (C / 64, token blocks) of 64
KERNEL __launch_bounds__(64) to_half(const float* __restrict__ x, _Float16* __restrict__ o, float* __restrict__ sc, int C) {
    const int cell = blockIdx.x, tb = blockIdx.y, l = threadIdx.x;
    const size_t at = ((size_t) tb * C + cell * 64) * 16 + l;
    float v[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) v[k] = x[at + k * 64];
    float m = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) m = fmaxf(m, fabsf(v[k]));
    // lanes l, l + 16, l + 32 and l + 48 hold the same token
    __shared__ float most[64];
    most[l] = m;
    __syncthreads();
    const int t = l & 15;
    m = fmaxf(fmaxf(most[t], most[t + 16]), fmaxf(most[t + 32], most[t + 48]));
    const float s = half_scale(m), r = 1.f / s;
    if (l < 16) sc[((size_t) tb * (C / 64) + cell) * 16 + l] = s;
#pragma unroll
    for (int k = 0; k < 16; ++k) o[at + k * 64] = (_Float16) (v[k] * r);
}
// As mm, for halves. Blocks (token blocks, row groups * segs): all that need the same weights run together and find them
// in the cache
template <int TY, int S, int C = 4> INL void mh_body(const u32* W, const _Float16* X, const float* Sc, float* Y, int cols, int segs, int rgs) {
    const int rg = blockIdx.y / segs, seg = blockIdx.y % segs, tb = blockIdx.x, w = wave(), l = lane();
    const int cells = cols / 64, per = C != 4 ? 1 : cells / 4 / S, mine = C != 4 ? C : per * 4;   // C other than 4: as in mm_body
    const u32* p = W + (((size_t) rg * segs + seg) * cells * sw<TY>() / 4 + w * mine * sw<TY>() / 4) * 64 + l;
    const size_t col = (size_t) tb * segs * cols + seg * cols + w * mine * 64;
    chalf* x = K(X) + col * 16;
    cfloat* sc = K(Sc) + col / 4;
    float a[16] = {};
#pragma unroll 1
    for (int i = 0; i < per; ++i) superh<TY, 8, C>(a, p + (size_t) i * sw<TY>() * 64, x + i * 4096, sc + i * 64);
    float* y = Y + (((size_t) tb * segs + seg) * rgs * 64 + rg * 64 + l) * 16;
    if constexpr (S > 1) {
        __shared__ float part[S][64][16];
#pragma unroll
        for (int t = 0; t < 16; ++t) part[w][l][t] = a[t];
        __syncthreads();
        if (w == 0) {
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                float s = part[0][l][t];
#pragma unroll
                for (int k = 1; k < S; ++k) s += part[k][l][t];
                y[t] = s;
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < 16; ++t) y[t] = a[t];
    }
}
#define MH(TY, S)                                                                                                      \
    KERNEL __launch_bounds__(64 * S) mh_##TY##_##S(const u32* W, const _Float16* X, const float* Sc, float* Y,         \
                                                   int cols, int segs, int rgs) {                                      \
        mh_body<TY, S>(W, X, Sc, Y, cols, segs, rgs);                                                                  \
    }
#define MHS(TY) MH(TY, 1) MH(TY, 2) MH(TY, 4)
#ifdef FLASH
#define MHF(TY) MHS(TY) MH(TY, 5)
MHF(0) MHF(8) MHF(12) MHF(14) MHF(30)
KERNEL __launch_bounds__(128) mh_8_2_5(const u32* W, const _Float16* X, const float* Sc, float* Y, int cols, int segs, int rgs) {
    mh_body<8, 2, 5>(W, X, Sc, Y, cols, segs, rgs);
}
#else
MHS(0) MHS(8) MHS(12) MHS(13) MHS(14) MHS(30)
#endif

// 64 values of one wave's lanes for each of 16 tokens, as halves at o [64][16] and their scales at sc [16]
INL void put_halves(const float (&v)[16], _Float16* o, float* sc) {
    const int l = lane();
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        const float s = half_scale(wmax(fabsf(v[t])));
        if (l == 0) sc[t] = s;
        o[l * 16 + t] = (_Float16) (v[t] * (1.f / s));
    }
}

// ---------------------------------------------------------------- the low-rank gate and the mix (see hc_up in engine.hip)
// lo = silu(mean_s P_s / rms_s) as halves, and inj. Blocks (token blocks, 1) of LR
KERNEL __launch_bounds__(LR) hc_lo(const float* P, const float* Pi, int IR, const float* ssq, _Float16* lo, float* los, float* inj) {
    const int tb = blockIdx.x, w = wave(), r = threadIdx.x;
    cfloat* sq = K(ssq) + (size_t) tb * 8 * 16;
    const float* p = P + (size_t) tb * HC * DROWS * 16;
    const float* pi = Pi + (size_t) tb * HC * IR * 16;
    float a[16] = {}, b[16] = {};
#pragma unroll
    for (int s = 0; s < HC; ++s)
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const float q = rsq((sq[2 * s * 16 + t] + sq[(2 * s + 1) * 16 + t]) * (1.f / N) + EPS);
            a[t] += p[(s * DROWS + r) * 16 + t] * q;
            if (r < HC) b[t] += pi[(s * IR + r) * 16 + t] * q;
        }
#pragma unroll
    for (int t = 0; t < 16; ++t) a[t] = silu(a[t] * (1.f / HC));
    put_halves(a, lo + ((size_t) tb * LR + w * 64) * 16, los + ((size_t) tb * (LR / 64) + w) * 16);
    if (r < HC)
#pragma unroll
        for (int t = 0; t < 16; ++t) inj[((size_t) tb * HC + r) * 16 + t] = 2.f * sigm(b[t] * (1.f / HC));
}
// mixed[i] = mean_s xn[s][i] sigmoid(up_s . lo). Blocks (token blocks, N / 64) of 256: a wave a stream
template <int TY> INL void hc_mix_body(const u32* W, const _Float16* lo, const float* los, const float* xr, const float* ssq, float* mixed) {
    const int g = blockIdx.y, tb = blockIdx.x, w = wave(), l = lane();
    __shared__ float part[4][64][16];
    float a[16] = {};
    superh<TY, 8, LR / 64>(a, W + ((size_t) w * (N / 64) + g) * (LR / 64) * sw<TY>() / 4 * 64 + l, K(lo) + (size_t) tb * LR * 16, K(los) + (size_t) tb * (LR / 4));
    cfloat* sq = K(ssq) + ((size_t) tb * 8 + 2 * w) * 16;
    const float* xs = xr + ((size_t) tb * D + w * N + g * 64 + l) * 16;
#pragma unroll
    for (int t = 0; t < 16; ++t) part[w][l][t] = xs[t] * rsq((sq[t] + sq[16 + t]) * (1.f / N) + EPS) * sigm(a[t]);
    __syncthreads();
    if (w == 0) {
        float* o = mixed + ((size_t) tb * N + g * 64 + l) * 16;
#pragma unroll
        for (int t = 0; t < 16; ++t) o[t] = (part[0][l][t] + part[1][l][t] + part[2][l][t] + part[3][l][t]) * (1.f / HC);
    }
}
#define F(TY)                                                                                                          \
    KERNEL __launch_bounds__(256) hc_mix_##TY(const u32* W, const _Float16* lo, const float* los, const float* xr,     \
                                              const float* ssq, float* mixed) {                                        \
        hc_mix_body<TY>(W, lo, los, xr, ssq, mixed);                                                                   \
    }
#ifdef FLASH
F(8) F(6)
#else
F(8) F(13)
#endif
#undef F

// ---------------------------------------------------------------- the experts, 16 (token, rank) pairs of one expert a job
// halves [tb][C][16] -> [t][C]. Blocks (C / 64, token blocks) of 64, transposed in LDS so that memory sees whole lines
KERNEL __launch_bounds__(64) to_rows16(const _Float16* __restrict__ x, _Float16* __restrict__ o, int C) {
    const int c0 = blockIdx.x * 64, tb = blockIdx.y, l = threadIdx.x;
    __shared__ _Float16 m[16][64];
#pragma unroll
    for (int k = 0; k < 16; ++k) m[l & 15][k * 4 + (l >> 4)] = x[((size_t) tb * C + c0 + k * 4) * 16 + l];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 16; ++k) o[(size_t) (tb * 16 + k) * C + c0 + l] = m[k][l];
}
// the jobs' inputs [job][N][16] and scales [job][N / 64][16] from the rows [t][N] and the scales [tb][N / 64][16].
// Blocks (N / 64, jobs) of 64
KERNEL __launch_bounds__(64) moe_gather(const _Float16* __restrict__ x, const float* __restrict__ sc, const int* njobs, const int* jpair,
                                        _Float16* __restrict__ jx, float* __restrict__ js) {
    const int j = blockIdx.y, cell = blockIdx.x, c0 = cell * 64, l = threadIdx.x;
    if (j >= K(njobs)[0]) return;
    __shared__ _Float16 m[64][16];
    cint* pr = K(jpair) + j * 16;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        const int p = pr[s];
        m[l][s] = p < 0 ? (_Float16) 0.f : x[(size_t) (p / TOPK) * N + c0 + l];
    }
    if (l < 16) {
        const int p = jpair[j * 16 + l];
        js[((size_t) j * (N / 64) + cell) * 16 + l] = p < 0 ? 1.f : sc[((size_t) (p / TOPK / 16) * (N / 64) + cell) * 16 + p / TOPK % 16];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 16; ++k) jx[((size_t) j * N + c0 + k * 4) * 16 + l] = m[k * 4 + (l >> 4)][l & 15];
}
// n times 64 columns for a job's pairs. Its first slots are the ones in use: a job of few pairs takes fewer sums
template <int TY, int n> INL void job_sum(float (&a)[16], cint* pr, const u32* p, chalf* x, cfloat* sc, const u32* tab) {
    auto run = [&]<int P>() __attribute__((always_inline)) {
        if constexpr (n % 4 == 0)
#pragma unroll 1
            for (int i = 0; i < n / 4; ++i) superh<TY, P>(a, p + i * sw<TY>() * 64, x + i * 4096, sc + i * 64, tab);
        else superh<TY, P, n>(a, p, x, sc, tab);
    };
    if (pr[4] < 0) run.template operator()<2>();
    else if (pr[8] < 0) run.template operator()<4>();
    else run.template operator()<8>();
}
// jh [job][FF][16] = silu(gate . x) * (up . x), scales [job][FF / 64][16]. Blocks (FF / 64, jobs) of 256: waves 0 and 1 the gate's
// halves of the columns, 2 and 3 the up's
template <int TY> INL void moe_gu16_body(const u32* G, const u32* U, const int* njobs, const int* jexp, const int* jpair, const _Float16* jx,
                                         const float* js, _Float16* jh, float* hs) {
    const int j = blockIdx.y, rg = blockIdx.x, l = lane(), w = wave(), c0 = (w & 1) * (N / 512);
    if (j >= K(njobs)[0]) return;
    TABLE(TY, tab)
    __shared__ float part[4][64][16];
    const u32* p = (w < 2 ? G : U) + (((size_t) K(jexp)[j] * (FF / 64) + rg) * (N / 256) + c0) * sw<TY>() * 64 + l;
    chalf* x = K(jx) + ((size_t) j * N + c0 * 256) * 16;
    cfloat* sc = K(js) + ((size_t) j * (N / 64) + c0 * 4) * 16;
    float a[16] = {};
    job_sum<TY, N / 128>(a, K(jpair) + j * 16, p, x, sc, tab);
#pragma unroll
    for (int s = 0; s < 16; ++s) part[w][l][s] = a[s];
    __syncthreads();
    if (w == 0) {
#pragma unroll
        for (int s = 0; s < 16; ++s) a[s] = silu(part[0][l][s] + part[1][l][s]) * (part[2][l][s] + part[3][l][s]);
        put_halves(a, jh + ((size_t) j * FF + rg * 64) * 16, hs + ((size_t) j * (FF / 64) + rg) * 16);
    }
}
// jy [pair][N] = down . h. Blocks (N / 64, jobs) of 64
template <int TY> INL void moe_down16_body(const u32* Dn, const int* njobs, const int* jexp, const int* jpair, const _Float16* jh, const float* hs,
                                           float* jy) {
    const int j = blockIdx.y, rg = blockIdx.x, l = threadIdx.x;
    if (j >= K(njobs)[0]) return;
    const size_t o = ((size_t) K(jexp)[j] * (N / 64) + rg) * (FF / 64 * sw<TY>() / 4) * 64 + l;
    chalf* x = K(jh) + (size_t) j * FF * 16;
    cfloat* sc = K(hs) + (size_t) j * (FF / 64) * 16;
    float a[16] = {};
    cint* pr = K(jpair) + j * 16;
    job_sum<TY, FF / 64>(a, pr, Dn + o, x, sc, nullptr);
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        const int p = pr[s];
        if (p >= 0) jy[(size_t) p * N + rg * 64 + l] = a[s];
    }
}
#define GU16(TY)                                                                                                       \
    KERNEL __launch_bounds__(256) moe_gu16_##TY(const u32* G, const u32* U, const int* njobs, const int* jexp,         \
                                                const int* jpair, const _Float16* jx, const float* js, _Float16* jh, float* hs) {        \
        moe_gu16_body<TY>(G, U, njobs, jexp, jpair, jx, js, jh, hs);                                                          \
    }
#define DN16(TY)                                                                                                       \
    KERNEL __launch_bounds__(64) moe_down16_##TY(const u32* Dn, const int* njobs, const int* jexp, const int* jpair,   \
                                                 const _Float16* jh, const float* hs, float* jy) {                     \
        moe_down16_body<TY>(Dn, njobs, jexp, jpair, jh, hs, jy);                                                       \
    }
#ifdef FLASH
GU16(8) GU16(12) GU16(18) GU16(22) GU16(23) DN16(6) DN16(8) DN16(20) DN16(42)
#else
GU16(8) GU16(12) GU16(13) GU16(14) DN16(8) DN16(12) DN16(13) DN16(14)
#endif
// y [tb][N][16] = sum_k w_k jy[t * TOPK + k] + w_TOPK shared. Blocks (N / 64, token blocks) of 64, transposed in LDS
KERNEL __launch_bounds__(64) moe_sum16(const float* __restrict__ jy, const float* __restrict__ sh, const float* __restrict__ ws,
                                       float* __restrict__ y, int T) {
    const int l = threadIdx.x, r = blockIdx.x * 64 + l, tb = blockIdx.y;
    __shared__ float m[64][16];
#pragma unroll 1
    for (int i = 0; i < 16; ++i) {
        const int t = tb * 16 + i;
        float s = 0.f;
        if (t < T) {
            cfloat* w = K(ws) + (size_t) t * PICKS;
#pragma unroll
            for (int k = 0; k < TOPK; ++k) s += w[k] * jy[((size_t) t * TOPK + k) * N + r];
        }
        m[l][i] = s;
    }
    __syncthreads();
    const int t = tb * 16 + (l & 15), r0 = blockIdx.x * 64 + (l >> 4);
    const float w = t < T ? ws[(size_t) t * PICKS + TOPK] : 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const size_t at = ((size_t) tb * N + r0 + k * 4) * 16 + (l & 15);
        y[at] = m[k * 4 + (l >> 4)][l & 15] + w * sh[at];
    }
}
