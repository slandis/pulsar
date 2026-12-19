// The DFlash 2 drafter: a block of 8 rows (the next token, then 7 masks) through 5 layers gives 7 drafts at once. Math:
// llama.cpp's dflash graphs as restated in mi-scream's engine-q35/d2_ref.py. Included by engine.hip; layouts: common.h.
// The block is one token block of 8, so its activations are [C][8].
#pragma once

// query heads, key heads, values a head, the MLP; whether a row sees the block's later rows; the rotary base
#ifdef FLASH
constexpr int DQ = 32, DKV = 8, DH = 128, DFF = 7680;
constexpr bool DALL = true;
constexpr float DROPE = 1e4f;
#else
constexpr int DQ = 16, DKV = 2, DH = 128, DFF = 6144;
constexpr bool DALL = false;
constexpr float DROPE = 1e7f;
#endif
constexpr int DG = DQ / DKV, DROW = 2 * DKV * DH;          // query heads of a key head, rows of k | v
constexpr int RING = 8192, DWIN = 2048;                    // positions the K/V rings hold, and that a row attends to

// x [token blocks][n * N][TB]: the n taps of a card side by side. Puts in the k-th. Blocks (N / 64, token blocks) of 64
KERNEL __launch_bounds__(64) df_tap(const float* __restrict__ mixed, float* __restrict__ x, int TB, int n, int k) {
    const float* p = mixed + (size_t) blockIdx.y * N * TB + blockIdx.x * 64 * TB + threadIdx.x;
    float* o = x + ((size_t) blockIdx.y * n + k) * N * TB + blockIdx.x * 64 * TB + threadIdx.x;
    for (int i = 0; i < TB; ++i) o[i * 64] = p[i * 64];
}
// the same with the mean of the residual's streams, res [tb][D][TB]
KERNEL __launch_bounds__(64) df_tap_mean(const float* __restrict__ res, float* __restrict__ x, int TB, int n, int k) {
    const float* p = res + (size_t) blockIdx.y * D * TB + blockIdx.x * 64 * TB + threadIdx.x;
    float* o = x + ((size_t) blockIdx.y * n + k) * N * TB + blockIdx.x * 64 * TB + threadIdx.x;
    for (int i = 0; i < TB; ++i) {
        float s = p[i * 64];
#pragma unroll
        for (int h = 1; h < HC; ++h) s += p[(size_t) h * N * TB + i * 64];
        o[i * 64] = s * (1.f / HC);
    }
}
// a += b, n values. Blocks (n / 1024) of 256
KERNEL __launch_bounds__(256) df_add(float* __restrict__ a, const float* __restrict__ b) {
    const int i = blockIdx.x * 1024 + threadIdx.x;
#pragma unroll
    for (int k = 0; k < 4; ++k) a[i + k * 256] += b[i + k * 256];
}
// y = x / rms(x) * w, a token's N values together, 256 a wave. Blocks (token blocks) of N / 4
template <int TB> INL void df_rms_body(const float* x, const float* w, float* y) {
    const int wv = wave(), l = lane(), t = l % TB, c0 = wv * 256 + l / TB;
    const size_t at = ((size_t) blockIdx.x * N + c0) * TB + t;
    __shared__ float part[N / 256][64];
    float v[4 * TB], sq = 0.f;
#pragma unroll
    for (int k = 0; k < 4 * TB; ++k) v[k] = x[at + k * 64];
#pragma unroll
    for (int k = 0; k < 4 * TB; ++k) sq += v[k] * v[k];
    part[wv][l] = sq;
    __syncthreads();
    float s = 0.f;
    if (wv == 0 && l < TB)
        for (int k = l; k < N / 4; k += TB) s += part[k >> 6][k & 63];
    __syncthreads();
    if (wv == 0 && l < TB) part[0][l] = s;
    __syncthreads();
    const float r = rsq(part[0][t] * (1.f / N) + EPS);
#pragma unroll
    for (int k = 0; k < 4 * TB; ++k) y[at + k * 64] = v[k] * r * w[c0 + k * (64 / TB)];
}
#define F(TB) KERNEL __launch_bounds__(N / 4) df_rms_##TB(const float* x, const float* w, float* y) { df_rms_body<TB>(x, w, y); }
TBS(F)
#undef F

// the block's input: the next token's embedding, then the mask's. Blocks (N / 32) of 64
KERNEL __launch_bounds__(64) df_in(const float* emb, const float* mask, float* x) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = (blockIdx.x + N / 32 * k) * 64 + threadIdx.x;
        x[i] = i & 7 ? mask[i >> 3] : emb[i >> 3];
    }
}
// out[t] = add[t] + w0 y[t] + w1 y[t - 1]; the weights of 16 neighbouring channels share a part that comes from the row
// (dyn: [2 sides][2 taps][N / 16][8]), base: [2 sides][2 taps][N]. side 0: before the sublayer, 1: after it. add may be null
// and may be out. Blocks (N / 32) of 64
KERNEL __launch_bounds__(64) df_conv(const float* y, const float* dyn, const float* base, int side, const float* add, float* out) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = (blockIdx.x + N / 32 * k) * 64 + threadIdx.x, c = i >> 3, t = i & 7;
        const float v = y[i], before = mdpp<0x111>(v);   // the lane before holds the token before
        const float* d = dyn + (side * (N / 8) + (c >> 4)) * 8 + t;
        const float w0 = d[0] + base[side * 2 * N + c], w1 = d[N / 16 * 8] + base[(side * 2 + 1) * N + c];
        const float o = w0 * v + (t ? w1 * before : 0.f);
        out[i] = add ? add[i] + o : o;
    }
}
// value i (< 128) of a normed head at `pos`, pairs i, i + 64
template <class G> INL float df_roped(int i, int pos, G&& get) {
    const int p = i & 63;
    float sn, cs;
    sincosf((float) pos * powf(DROPE, -(float) p / 64.f), &sn, &cs);
    const float a = get(p), b = get(p + 64);
    return i < 64 ? a * cs - b * sn : a * sn + b * cs;
}
// Q [t][DQ][128] = the normed, roped query heads of y [DQ * 128 + DROW][8]. Blocks (DQ, 8) of 64, 2 values a lane
KERNEL __launch_bounds__(64) df_q(const float* y, const float* qn, float* Q, int pos0) {
    const int h = blockIdx.x, t = blockIdx.y, l = threadIdx.x;
    auto at = [&](int i) { return y[(h * DH + i) * 8 + t]; };
    const float a = at(2 * l), b = at(2 * l + 1), r = rsq(wsum(a * a + b * b) * (1.f / DH) + EPS);
#pragma unroll
    for (int k = 0; k < 2; ++k)
        Q[(t * DQ + h) * DH + 2 * l + k] = df_roped(2 * l + k, pos0 + t, [&](int e) { return at(e) * r * qn[e]; });
}
// Keys (normed, roped) and values of T tokens into the rings [layer][RING][DKV][128]. y: [tb][C][TB], a layer's DROW rows (k DKV x
// 128, v DKV x 128) from row0 on, the layers one after another; kn [layer][128]. Blocks (2 * DKV * layers, T) of 64
template <int TB> INL void df_kv_body(const float* y, int C, int row0, const float* kn, _Float16* K, _Float16* V, int pos0) {
    const int lay = blockIdx.x / (2 * DKV), h = blockIdx.x % (2 * DKV), t = blockIdx.y, pos = pos0 + t, l = threadIdx.x;
    auto at = [&](int i) { return y[ix<TB>(t, row0 + lay * DROW + h * DH + i, C)]; };
    const size_t o = (((size_t) lay * RING + (pos & (RING - 1))) * DKV + h % DKV) * DH + 2 * l;
    const float a = at(2 * l), b = at(2 * l + 1);
    if (h >= DKV) {
        V[o] = (_Float16) a, V[o + 1] = (_Float16) b;
        return;
    }
    const float r = rsq(wsum(a * a + b * b) * (1.f / DH) + EPS);
#pragma unroll
    for (int k = 0; k < 2; ++k)
        K[o + k] = (_Float16) df_roped(2 * l + k, pos, [&](int e) { return at(e) * r * kn[lay * DH + e]; });
}
#define F(TB)                                                                                                          \
    KERNEL __launch_bounds__(64) df_kv_##TB(const float* y, int C, int row0, const float* kn, _Float16* K, _Float16* V, \
                                            int pos0) {                                                                \
        df_kv_body<TB>(y, C, row0, kn, K, V, pos0);                                                                    \
    }
TBS(F)
#undef F

// As `attn`, for a row of the block: the window's positions from `lo` on, then the block's rows up to itself, or all of
// them (DALL), which are in the rings at P and after. K, V: one layer's. Blocks (DKV * parts, 8) of 64
KERNEL __launch_bounds__(64) df_attn(const float* Q, const _Float16* Kc, const _Float16* Vc, int P, int lo, int parts, float* A, float* ML) {
    const int kv = blockIdx.x / parts, pt = blockIdx.x % parts, t = blockIdx.y, l = threadIdx.x;
    const int first = max(P - (DWIN - 1) + t, lo), n = P + (DALL ? 8 : t + 1) - first;
    cfloat* q = K(Q) + ((size_t) t * DQ + kv * DG) * DH;
    float m[DG], ls[DG], acc[DG][2];
#pragma unroll
    for (int h = 0; h < DG; ++h) m[h] = -INFINITY, ls[h] = acc[h][0] = acc[h][1] = 0.f;
#pragma unroll 1
    for (int a0 = pt * 64; a0 < n; a0 += parts * 64) {
        const bool ok = a0 + l < n;
        const int p = (first + (ok ? a0 + l : n - 1)) & (RING - 1);
        const _Float16* kr = Kc + ((size_t) p * DKV + kv) * DH;
        float s[DG] = {};
#pragma unroll 4
        for (int c = 0; c < DH; c += 8) {
            const uint4 u = *(const uint4*) (kr + c);
            const u32 uu[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float kx = half_lo(uu[e >> 1] >> (16 * (e & 1)));
#pragma unroll
                for (int h = 0; h < DG; ++h) s[h] = fmaf(q[h * DH + c + e], kx, s[h]);
            }
        }
#pragma unroll
        for (int h = 0; h < DG; ++h) {
            s[h] = ok ? s[h] * 0.08838834764831845f : -INFINITY;
            const float mn = fmaxf(m[h], wmax(s[h])), f = __expf(m[h] - mn);
            m[h] = mn;
            s[h] = ok ? __expf(s[h] - mn) : 0.f;
            ls[h] = ls[h] * f + wsum(s[h]);
            acc[h][0] *= f, acc[h][1] *= f;
        }
#pragma unroll 8
        for (int j = 0; j < 64; ++j) {
            const u32 u = *(const u32*) (Vc + ((size_t) rl(p, j) * DKV + kv) * DH + 2 * l);
            const float v0 = half_lo(u), v1 = half_lo(u >> 16);
#pragma unroll
            for (int h = 0; h < DG; ++h) {
                const float al = rl(s[h], j);
                acc[h][0] = fmaf(al, v0, acc[h][0]), acc[h][1] = fmaf(al, v1, acc[h][1]);
            }
        }
    }
    const size_t o = ((size_t) t * DKV + kv) * parts + pt;
#pragma unroll
    for (int h = 0; h < DG; ++h) {
        float* ap = A + (o * DG + h) * DH + 2 * l;
        ap[0] = acc[h][0], ap[1] = acc[h][1];
        if (l == 0) ML[(o * DG + h) * 2] = m[h], ML[(o * DG + h) * 2 + 1] = ls[h];
    }
}
// the parts together: out [DQ * 128][8]. Blocks (DQ, 8) of 64
KERNEL __launch_bounds__(64) df_fin(const float* A, const float* ML, float* out, int parts) {
    const int h = blockIdx.x, t = blockIdx.y, l = threadIdx.x;
    const size_t o = ((size_t) t * DKV + h / DG) * parts;
    cfloat* ml = K(ML);
    float M = -INFINITY, tot = 0.f, v[2] = {};
    for (int p = 0; p < parts; ++p) M = fmaxf(M, ml[((o + p) * DG + h % DG) * 2]);
    for (int p = 0; p < parts; ++p) {
        const size_t e = (o + p) * DG + h % DG;
        const float f = __expf(ml[e * 2] - M);
        tot += ml[e * 2 + 1] * f;
        v[0] += A[e * DH + 2 * l] * f, v[1] += A[e * DH + 2 * l + 1] * f;
    }
    out[(h * DH + 2 * l) * 8 + t] = v[0] / tot, out[(h * DH + 2 * l + 1) * 8 + t] = v[1] / tot;
}
// h = silu(gate) * up; gu: [2 * DFF][8]. Blocks (DFF / 32) of 64
KERNEL __launch_bounds__(64) df_swiglu(const float* __restrict__ gu, float* __restrict__ h) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = (blockIdx.x + DFF / 32 * k) * 64 + threadIdx.x;
        h[i] = silu(gu[i]) * gu[DFF * 8 + i];
    }
}
// The 16 largest of every token's n values, n <= blocks * 384. v: [n][8]; id: the values' numbers [n][8], or null: the rows'.
// Each block leaves its own 16 in ov, oi [blocks * 16][8], the largest first. Blocks (blocks) of 64: 8 lanes a token
KERNEL __launch_bounds__(64) df_top(const float* v, const int* id, int n, float* ov, int* oi) {
    constexpr int M = 48;
    const int l = threadIdx.x, t = l >> 3, r = l & 7, b = blockIdx.x, B = gridDim.x;
    float x[M];
#pragma unroll
    for (int k = 0; k < M; ++k) {
        const int row = (b + B * k) * 8 + r;
        x[k] = row < n ? v[row * 8 + t] : -INFINITY;
    }
#pragma unroll 1
    for (int o = 0; o < 16; ++o) {
        float m = x[0];
        int at = 0;
#pragma unroll
        for (int k = 1; k < M; ++k) at = x[k] > m ? k : at, m = fmaxf(m, x[k]);
        float g = fmaxf(m, mdpp<0xB1>(m));
        g = fmaxf(g, mdpp<0x4E>(g));
        g = fmaxf(g, mdpp<0x141>(g));
        const u32 same = (u32) (__ballot(m == g) >> (l & ~7)) & 0xffu;
        if (r == __ffs(same) - 1) {
            const int row = (b + B * at) * 8 + r, to = (b * 16 + o) * 8 + t;
            ov[to] = m;
            oi[to] = m == -INFINITY ? -1 : id ? id[row * 8 + t] : row;
#pragma unroll
            for (int k = 0; k < M; ++k) x[k] = k == at ? -INFINITY : x[k];
        }
    }
}
