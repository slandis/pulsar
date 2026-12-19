// Shared helpers for the gfx900 (wave64) kernels.
//
// Activation layout: tokens are grouped in blocks of TB (1 while decoding, 16 while reading a prompt). A matrix of T
// tokens by C values is stored [T/TB][C][TB], so the TB values a column contributes are adjacent and one scalar load
// (s_load_dword x16) brings them in. See `ix`.
//
// Weight layout: rows are grouped in 64s ("row groups"); lane l of a wave owns row l of the group. Every 32-bit word
// is stored 64 times in a row, one per lane, so each vector load is 256 contiguous bytes and a matrix-vector product
// needs no cross-lane reduction. src/pack.rs writes it; `super256` below reads it.
#pragma once
#include <hip/hip_runtime.h>

typedef unsigned int u32;
typedef unsigned short u16;
// constant address space: uniform loads through it become scalar (SMEM) loads
typedef const __attribute__((address_space(4))) float cfloat;
typedef const __attribute__((address_space(4))) int cint;

#define KERNEL extern "C" __global__ void
#define INL __device__ __forceinline__

// The sizes of the model; build.rs compiles the kernels once for each. src/model.rs has the same numbers (`Geo`).
#ifdef FLASH   // Qwen3.8-Flash-Next
constexpr int N = 2560, LR = 320, EXPERTS = 512, TOPK = 10, FF = 640, NQ = 24, VH = 48;
#else          // Qwen4-35B-A3B
constexpr int N = 2048, LR = 256, EXPERTS = 256, TOPK = 8, FF = 512, NQ = 16, VH = 32;
#endif
constexpr int HC = 4, D = N * HC;
constexpr int DROWS = 320;                          // rows of hc_*_down, with the 4 of hc_*_inject where they fit
constexpr int RROWS = (EXPERTS + 64) / 64 * 64;     // rows of the router and the shared expert's gate
constexpr int PICKS = TOPK + 1;                     // a token's experts with the shared one
constexpr float EPS = 1e-6f;

enum { F32 = 0, Q5_0 = 6, Q5_1 = 7, Q8 = 8, Q4K = 12, Q5K = 13, Q6K = 14, IQ3XXS = 18, IQ4NL = 20, IQ2S = 22, IQ4XS = 23, BF16 = 30, Q2_0 = 42 };

INL int lane() { return threadIdx.x & 63; }
INL int wave() { return __builtin_amdgcn_readfirstlane((int) (threadIdx.x >> 6)); }
INL cfloat* K(const float* p) { return (cfloat*) p; }
INL cint* K(const int* p) { return (cint*) p; }

// index of token t, column c in a [T/TB][C][TB] activation
template <int TB> INL size_t ix(int t, int c, int C) { return ((size_t) (t / TB) * C + c) * TB + t % TB; }

INL float half_lo(u32 u) { return (float) __builtin_bit_cast(_Float16, (u16) u); }
INL float silu(float v) { return v / (1.f + __expf(-v)); }
INL float sigm(float v) { return 1.f / (1.f + __expf(-v)); }
INL float rsq(float v) { return __builtin_amdgcn_rsqf(v); }   // v_rsq_f32: 1 ulp
INL float f2h2f(float v) { return (float) (_Float16) v; }

template <int CTRL> INL float mdpp(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), CTRL, 0xf, 0xf, true));
}
INL float rl(float v, int l) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), l)); }
INL int rl(int v, int l) { return __builtin_amdgcn_readlane(v, l); }
// sum / max over the 64 lanes of a wave (every lane must be active); the result is uniform
INL float wsum(float v) {
    v += mdpp<0xB1>(v);
    v += mdpp<0x4E>(v);
    v += mdpp<0x141>(v);
    v += mdpp<0x140>(v);
    return (rl(v, 0) + rl(v, 16)) + (rl(v, 32) + rl(v, 48));
}
INL float wmax(float v) {
    v = fmaxf(v, mdpp<0xB1>(v));
    v = fmaxf(v, mdpp<0x4E>(v));
    v = fmaxf(v, mdpp<0x141>(v));
    v = fmaxf(v, mdpp<0x140>(v));
    return fmaxf(fmaxf(rl(v, 0), rl(v, 16)), fmaxf(rl(v, 32), rl(v, 48)));
}

// ---------------------------------------------------------------- weights
// words (per lane) of 256 columns
template <int TY> INL constexpr int sw() {
    return TY == Q8 ? 68 : TY == Q4K || TY == IQ4XS ? 37 : TY == Q5K ? 45 : TY == Q6K ? 53 : TY == BF16 ? 128 : TY == Q5_0 ? 44 : TY == Q5_1 ? 48
         : TY == IQ4NL ? 36 : TY == Q2_0 ? 20 : TY == IQ3XXS ? 25 : TY == IQ2S ? 21 : 256;
}
// whether every 64 columns stand alone, a quarter of sw each; else 256 share a first word
template <int TY> INL constexpr bool cells() {
    return TY == F32 || TY == BF16 || TY == Q8 || TY == Q5_0 || TY == Q5_1 || TY == IQ4NL || TY == Q2_0;
}
// IQ3XXS and IQ2S store 4 and 8 magnitudes at a time as a place in a table, which a block keeps in LDS: see TABLE
template <int TY> INL constexpr int table_words() { return TY == IQ3XXS ? 256 : TY == IQ2S ? 512 : 1; }
#include "grids.h"
// In a block's kernel, before its first unpack256: `TABLE(TY, tab)`. All its threads, at least 256, must come by
#define TABLE(TY, tab)                                                                                                 \
    __shared__ u32 tab[table_words<TY>()];                                                                             \
    if constexpr (table_words<TY>() > 1) {                                                                             \
        for (int i_ = threadIdx.x; i_ < table_words<TY>(); i_ += blockDim.x) tab[i_] = TY == IQ3XXS ? GRID3[i_] : GRID2[i_]; \
        __syncthreads();                                                                                               \
    }
// Loads n words of this lane, all of them issued before the first is waited for. Left alone the compiler sinks each load
// to its use, and a wave then waits on memory once a word; the empty asm that takes all of them keeps them together.
template <int n> struct Words {
    u32 w[n];
    INL Words(const u32* p) {
#pragma unroll
        for (int i = 0; i < n; ++i) w[i] = p[i * 64];
        if constexpr (n == 5) asm volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]), "+v"(w[4]));
        else if constexpr (n == 6) asm volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]), "+v"(w[4]), "+v"(w[5]));
        else if constexpr (n == 9) asm volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]), "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]), "+v"(w[8]));
        else if constexpr (n == 11) asm volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]), "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]), "+v"(w[8]), "+v"(w[9]), "+v"(w[10]));
        else if constexpr (n == 12) asm volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]), "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]), "+v"(w[8]), "+v"(w[9]), "+v"(w[10]), "+v"(w[11]));
        else if constexpr (n == 13) asm volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]), "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]), "+v"(w[8]), "+v"(w[9]), "+v"(w[10]), "+v"(w[11]), "+v"(w[12]));
        else if constexpr (n == 16) asm volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]), "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]), "+v"(w[8]), "+v"(w[9]), "+v"(w[10]), "+v"(w[11]), "+v"(w[12]), "+v"(w[13]), "+v"(w[14]), "+v"(w[15]));
        else if constexpr (n == 17) asm volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]), "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]), "+v"(w[8]), "+v"(w[9]), "+v"(w[10]), "+v"(w[11]), "+v"(w[12]), "+v"(w[13]), "+v"(w[14]), "+v"(w[15]), "+v"(w[16]));
        else static_assert(n < 0);
    }
    INL u32 operator[](int i) const { return w[i]; }
};
INL float ub(u32 u, int b) { return (float) ((u >> (8 * b)) & 0xffu); }

// calls f(column, weight) for the 256 columns of this lane's row; p: this lane's first word
// A weight as byte * s + m: a float, or rounded to a half by the same instruction
struct Scaled {
    float b, s, m;
    INL operator float() const { return fmaf(b, s, m); }
    INL operator _Float16() const {
        int o;
        asm("v_mad_mixlo_f16 %0, %1, %2, %3" : "=v"(o) : "v"(b), "v"(s), "v"(m));
        return __builtin_bit_cast(_Float16, (u16) o);
    }
};
template <class F> INL void quad(u32 u, float s, float m, int c, F&& f) {
#pragma unroll
    for (int b = 0; b < 4; ++b) f(c + b, Scaled{ub(u, b), s, m});
}
// the byte of each of 4 numbers below 16 in IQ4's list of values, 128 added
INL u32 iq4(u32 u) {
    const u32 k = u & 0x07070707u, hi = (u >> 3) & 0x01010101u, m = (hi << 8) - hi;
    const u32 a = __builtin_amdgcn_perm(0x766A5D4Fu, 0x3F2D1801u, k), b = __builtin_amdgcn_perm(0xF1D9C5B5u, 0xA6998D81u, k);
    return (a & ~m) | (b & m);
}
// 4 magnitudes with the signs in the low 4 bits of `neg` (1: negative), 128 added
INL u32 with_signs(u32 g, u32 neg) {
    const u32 one = ((neg & 15u) * 0x00204081u) & 0x01010101u, m = (one << 8) - one;
    return ((g ^ m) + one) ^ 0x80808080u;
}
// CELLS: how many times 64 columns; other than 4 only for the types with `cells`.
// rot: which 64 columns to begin with. Only Q8 uses it: its groups would all start on the same few memory channels, and
// waves that run in step would queue there
// tab: see TABLE
template <int TY, int CELLS = 4, class F> INL void unpack256(const u32* p, F&& f, int rot = 0, const u32* tab = nullptr) {
    constexpr u32 M4 = 0x0F0F0F0Fu;
    if constexpr (TY == F32) {
#pragma unroll 1
        for (int cell = 0; cell < CELLS; ++cell)
#pragma unroll
            for (int c = 0; c < 64; c += 16) {
                const Words<16> q(p + (cell * 64 + c) * 64);
#pragma unroll
                for (int k = 0; k < 16; ++k) f(cell * 64 + c + k, __builtin_bit_cast(float, q[k]));
            }
    } else if constexpr (TY == BF16) {
#pragma unroll 1
        for (int cell = 0; cell < CELLS; ++cell)
#pragma unroll
            for (int c = 0; c < 32; c += 16) {
                const Words<16> q(p + (cell * 32 + c) * 64);
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    f(cell * 64 + 2 * (c + k), __builtin_bit_cast(float, q[k] << 16));
                    f(cell * 64 + 2 * (c + k) + 1, __builtin_bit_cast(float, q[k] & 0xffff0000u));
                }
            }
    } else if constexpr (TY == Q8) {
#pragma unroll 1
        for (int i = 0; i < CELLS; ++i) {
            const int cell = CELLS == 4 ? (i + rot) & 3 : i;
            const Words<17> q(p + cell * 17 * 64);
            const u32 sc = q[16];
            const float s0 = half_lo(sc), s1 = half_lo(sc >> 16);
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float s = k < 8 ? s0 : s1;
                quad(q[k], s, -128.f * s, cell * 64 + 4 * k, f);
            }
        }
    } else if constexpr (TY == Q5_0 || TY == Q5_1 || TY == IQ4NL || TY == Q2_0) {
        constexpr int CW = sw<TY>() / 4;
#pragma unroll 1
        for (int cell = 0; cell < CELLS; ++cell) {
            const Words<CW> q(p + cell * CW * 64);
            if constexpr (TY == Q2_0) {
                const float s = half_lo(q[4]);
#pragma unroll
                for (int k = 0; k < 16; ++k) quad((q[k >> 2] >> (2 * (k & 3))) & 0x03030303u, s, -s, cell * 64 + 4 * k, f);
            } else {
#pragma unroll
                for (int g = 0; g < 2; ++g) {   // runs of 32 columns
                    const float s = half_lo(q[8] >> (16 * g));
                    const float m = TY == Q5_0 ? -16.f * s : TY == IQ4NL ? -128.f * s : half_lo(q[CW - 1] >> (16 * g));
                    const u32 h = TY == IQ4NL ? 0u : q[CW == 9 ? 0 : 9 + g];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const u32 u = q[4 * g + k];
                        u32 lo = u & M4, hi = (u >> 4) & M4;
                        if constexpr (TY == IQ4NL) lo = iq4(lo), hi = iq4(hi);
                        else {
                            lo |= ((h >> (2 * k)) & 0x01010101u) << 4;
                            hi |= ((h >> (2 * k + 1)) & 0x01010101u) << 4;
                        }
                        const int c = cell * 64 + 32 * g + 8 * k;
                        quad(lo, s, m, c, f);
                        quad(hi, s, m, c + 4, f);
                    }
                }
            }
        }
    } else if constexpr (TY == IQ4XS) {
        static_assert(CELLS == 4);
        const float d = half_lo(p[0]);
#pragma unroll 1
        for (int cell = 0; cell < 4; ++cell) {
            const Words<9> q(p + (1 + cell * 9) * 64);
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const float s = (ub(q[8], g) - 32.f) * d, m = -128.f * s;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const u32 u = q[4 * g + k];
                    const int c = cell * 64 + 32 * g + 8 * k;
                    quad(iq4(u & M4), s, m, c, f);
                    quad(iq4((u >> 4) & M4), s, m, c + 4, f);
                }
            }
        }
    } else if constexpr (TY == IQ3XXS) {
        static_assert(CELLS == 4);
        const float d = half_lo(p[0]) * 0.5f;
#pragma unroll 1
        for (int cell = 0; cell < 4; ++cell) {
            const Words<6> q(p + (1 + cell * 6) * 64);   // 2 x [8 places], 2 x [32 signs]; the scales share the last word
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                // of 8 signs the last makes their number even, so 28 bits and a 4-bit scale fill a word
                const u32 w = q[4 + g];
                const float s = (0.5f + (float) (w >> 28)) * d, m = -128.f * s;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const u32 n7 = (w >> (7 * k)) & 127u, at = q[2 * g + (k >> 1)] >> (16 * (k & 1));
                    const u32 n8 = n7 | (u32) (__builtin_popcount(n7) & 1) << 7;
                    const int c = cell * 64 + 32 * g + 8 * k;
                    quad(with_signs(tab[at & 255u], n8), s, m, c, f);
                    quad(with_signs(tab[(at >> 8) & 255u], n8 >> 4), s, m, c + 4, f);
                }
            }
        }
    } else if constexpr (TY == IQ2S) {
        static_assert(CELLS == 4);
        const float d = half_lo(p[0]) * 0.25f;
#pragma unroll 1
        for (int cell = 0; cell < 4; ++cell) {
            const Words<5> q(p + (1 + cell * 5) * 64);   // [8 places' low bytes] [64 signs] [8 places' high 2 bits, 4 scales]
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float s = (0.5f + (float) ((q[4] >> (16 + 4 * (k >> 1))) & 15u)) * d, m = -128.f * s;
                const u32 at = ((q[k >> 2] >> (8 * (k & 3))) & 255u) | ((q[4] >> (2 * k)) & 3u) << 8;
                const u32 lv = tab[at >> 1] >> (16 * (at & 1)), neg = q[2 + (k >> 2)] >> (8 * (k & 3));
                // 2 bits a value: 0, 1, 2 stand for 8, 25, 43
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    u32 x = (lv >> (8 * e)) & 255u;
                    x = (x | x << 12) & 0x000F000Fu, x = (x | x << 6) & 0x03030303u;
                    quad(with_signs(0x08080808u + (x << 4) + x + ((x >> 1) & 0x01010101u), neg >> (4 * e)), s, m, cell * 64 + 8 * k + 4 * e, f);
                }
            }
        }
    } else {
        static_assert(CELLS == 4);
        constexpr int CW = TY == Q4K ? 9 : TY == Q5K ? 11 : 13;
        const u32 hdr = p[0];
        const float d = half_lo(hdr), dm = half_lo(hdr >> 16);
#pragma unroll 1
        for (int cell = 0; cell < 4; ++cell) {
            const Words<CW> q(p + (1 + cell * CW) * 64);
            const u32 sc = q[CW - 1];
            if constexpr (TY == Q6K) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {   // runs of 16 columns: their own signed 8-bit scale
                    const float s = (float) ((int) (sc << (24 - 8 * r)) >> 24) * d, m = -32.f * s;
                    const u32 h = q[8 + r];
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const u32 u = q[2 * r + k];
                        const int c = cell * 64 + 16 * r + 8 * k;
                        quad((u & M4) | (((h >> (4 * k)) & 0x03030303u) << 4), s, m, c, f);
                        quad(((u >> 4) & M4) | (((h >> (4 * k + 2)) & 0x03030303u) << 4), s, m, c + 4, f);
                    }
                }
            } else {
#pragma unroll
                for (int g = 0; g < 2; ++g) {   // groups of 32 columns: a 6-bit scale and a 6-bit minimum
                    const float s = ub(sc, 2 * g) * d, m = -(ub(sc, 2 * g + 1) * dm);
                    const u32 h = TY == Q5K ? q[8 + g] : 0u;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const u32 u = q[4 * g + k];
                        u32 lo = u & M4, hi = (u >> 4) & M4;
                        if constexpr (TY == Q5K) {
                            lo |= ((h >> (2 * k)) & 0x01010101u) << 4;
                            hi |= ((h >> (2 * k + 1)) & 0x01010101u) << 4;
                        }
                        const int c = cell * 64 + 32 * g + 8 * k;
                        quad(lo, s, m, c, f);
                        quad(hi, s, m, c + 4, f);
                    }
                }
            }
        }
    }
}
typedef float f32x16 __attribute__((ext_vector_type(16)));
typedef const __attribute__((address_space(4))) f32x16 __attribute__((aligned(4))) cf32x16;
// a[k] += W[row of this lane][256 columns] . x[k], each x[k] a plain row
template <int TY, int K, int CELLS = 4> INL void rows256(float (&a)[K], const u32* p, cfloat* const (&x)[K], int c0, const u32* tab = nullptr) {
    constexpr int L = K == 1 ? 2 : 1;   // 16 values of every row at a time, 32 when there is just one
    f32x16 v[K * L];
    unpack256<TY, CELLS>(p, [&](int c, float w) __attribute__((always_inline)) {
        const int k = c & (16 * L - 1);
        if (k == 0) {
#pragma unroll
            for (int i = 0; i < K * L; ++i) v[i] = ((cf32x16*) (x[i / L] + c0 + c))[i % L];
            if constexpr (K <= 2) asm volatile("" : "+s"(v[0]), "+s"(v[1]));
            else if constexpr (K == 3) asm volatile("" : "+s"(v[0]), "+s"(v[1]), "+s"(v[2]));
            else asm volatile("" : "+s"(v[0]), "+s"(v[1]), "+s"(v[2]), "+s"(v[3]));
        }
#pragma unroll
        for (int i = 0; i < K; ++i) a[i] = fmaf(w, v[i * L + (k >> 4)][k & 15], a[i]);
    }, 0, tab);
}
// a[t] += W[row of this lane][256 columns] . x[t]; x: the first column's TB values. The columns come in ascending order
// within each 64; their values are fetched 16 * B at a time, B scalar loads issued together and waited for once. They take
// 16 * B scalar registers: kernels with many arguments use B = 2.
template <int TY, int TB, int B = 4, int CELLS = 4> INL void super256(float (&a)[TB], const u32* p, cfloat* x, int rot = 0, const u32* tab = nullptr) {
    static_assert(B == 2 || B == 4);
    f32x16 v[B];
    unpack256<TY, CELLS>(p, [&](int c, float w) __attribute__((always_inline)) {
        const int k = c & (16 * B / TB - 1);
        if (k == 0) {
            cf32x16* q = (cf32x16*) (x + c * TB);
#pragma unroll
            for (int i = 0; i < B; ++i) v[i] = q[i];
            if constexpr (B == 4) asm volatile("" : "+s"(v[0]), "+s"(v[1]), "+s"(v[2]), "+s"(v[3]));
            else asm volatile("" : "+s"(v[0]), "+s"(v[1]));
        }
#pragma unroll
        for (int t = 0; t < TB; ++t) a[t] = fmaf(w, v[(k * TB + t) >> 4][(k * TB + t) & 15], a[t]);
    }, TB == 1 ? rot : 0, tab);
}
