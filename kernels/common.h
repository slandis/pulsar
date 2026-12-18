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

constexpr int N = 2048, HC = 4, D = N * HC, LR = 256;
constexpr int DROWS = 320;   // rows of hc_*_down_inject (256 + 4), padded to whole row groups
constexpr float EPS = 1e-6f;

enum { F32 = 0, Q8 = 8, Q4K = 12, Q5K = 13, Q6K = 14, BF16 = 30 };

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
    return TY == Q8 ? 68 : TY == Q4K ? 37 : TY == Q5K ? 45 : TY == Q6K ? 53 : TY == BF16 ? 128 : 256;
}
// Loads n words of this lane, all of them issued before the first is waited for. Left alone the compiler sinks each load
// to its use, and a wave then waits on memory once a word; the empty asm that takes all of them keeps them together.
template <int n> struct Words {
    u32 w[n];
    INL Words(const u32* p) {
        static_assert(n == 9 || n == 11 || n == 13 || n == 16 || n == 17);
#pragma unroll
        for (int i = 0; i < n; ++i) w[i] = p[i * 64];
        if constexpr (n == 9) asm volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]), "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]), "+v"(w[8]));
        else if constexpr (n == 11) asm volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]), "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]), "+v"(w[8]), "+v"(w[9]), "+v"(w[10]));
        else if constexpr (n == 13) asm volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]), "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]), "+v"(w[8]), "+v"(w[9]), "+v"(w[10]), "+v"(w[11]), "+v"(w[12]));
        else if constexpr (n == 16) asm volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]), "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]), "+v"(w[8]), "+v"(w[9]), "+v"(w[10]), "+v"(w[11]), "+v"(w[12]), "+v"(w[13]), "+v"(w[14]), "+v"(w[15]));
        else if constexpr (n == 17) asm volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]), "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]), "+v"(w[8]), "+v"(w[9]), "+v"(w[10]), "+v"(w[11]), "+v"(w[12]), "+v"(w[13]), "+v"(w[14]), "+v"(w[15]), "+v"(w[16]));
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
// CELLS: how many times 64 columns; fewer than 4 only for the types whose every 64 columns stand alone (not Q4K to Q6K).
// rot: which 64 columns to begin with. Only Q8 uses it: its groups would all start on the same few memory channels, and
// waves that run in step would queue there
template <int TY, int CELLS = 4, class F> INL void unpack256(const u32* p, F&& f, int rot = 0) {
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
template <int TY, int K> INL void rows256(float (&a)[K], const u32* p, cfloat* const (&x)[K], int c0) {
    constexpr int L = K == 1 ? 2 : 1;   // 16 values of every row at a time, 32 when there is just one
    f32x16 v[K * L];
    unpack256<TY>(p, [&](int c, float w) __attribute__((always_inline)) {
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
    });
}
// a[t] += W[row of this lane][256 columns] . x[t]; x: the first column's TB values. The columns come in ascending order
// within each 64; their values are fetched 16 * B at a time, B scalar loads issued together and waited for once. They take
// 16 * B scalar registers: kernels with many arguments use B = 2.
template <int TY, int TB, int B = 4, int CELLS = 4> INL void super256(float (&a)[TB], const u32* p, cfloat* x, int rot = 0) {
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
    }, TB == 1 ? rot : 0);
}
