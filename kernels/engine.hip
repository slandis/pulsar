// The forward pass of qwen4exp (Qwen4-35B-A3B) for one sequence, one card's layers. Math: llama.cpp's qwen4exp graph as
// restated by mi-scream's q4e_kern.cuh; kernels written for gfx900. Layouts: common.h.
#include "common.h"

// ================================================================ matrix products
// Y[seg][row] = W[row][cols of seg] . X[cols of seg]. Block: (row group * segs + seg, token block); S waves share the
// columns and meet in LDS. Y: [token block][segs][rows][TB]. C < 4: a wave takes just C times 64 columns. The time of a
// small product is that of one wave, so with several tokens more and shorter waves are faster
template <int TY, int TB, int S, int C = 4>
INL void mm_body(const u32* W, const float* X, float* Y, int cols, int segs, int rgs) {
    const int rg = blockIdx.x / segs, seg = blockIdx.x % segs, tb = blockIdx.y, w = wave(), l = lane();
    const int cells = cols / 64, per = C < 4 ? 1 : cells / 4 / S, mine = C < 4 ? C : per * 4;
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
MMS(0) MMS(8) MMS(12) MMS(13) MMS(14) MMS(30)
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
#define TBS(X) X(1) X(4) X(8) X(16)
#define F(TB) KERNEL to_tb_##TB(const float* in, float* out, int C, int T) { to_tb_body<TB>(in, out, C, T); }
TBS(F)
#undef F

// ================================================================ hyper-connections
// Finishes one sublayer and prepares the next one's mixer, in one launch:
//   mode 0: res[s] = y for every stream (y: the embedding)      mode 1: res[s] += y * inj[s]      mode 2: res as it is
// then xr = res * norm (not yet divided by the stream's rms) and ssq = the streams' sums of squares, in two parts each.
// Blocks (8, token blocks) of 256: 1024 channels a block. The lanes of a wave cover 64 / TB channels by TB tokens, so
// that every load and store is 256 contiguous bytes (one token a lane would touch 64 cache lines an instruction).
template <int TB>
INL void hc_combine_body(float* __restrict__ res, const float* __restrict__ y, const float* inj, const float* __restrict__ norm,
                         float* __restrict__ xr, float* ssq, int mode) {
    const int b = blockIdx.x, tb = blockIdx.y, s = b >> 1, w = wave(), l = lane(), t = l % TB, cl = l / TB;
    __shared__ float part[4][64];
    float sq = 0.f;
    const float ij = mode == 1 ? inj[((size_t) tb * HC + s) * TB + t] : 0.f;
    // the loads of 4 steps are issued together (see Words)
    const int c0 = b * 1024 + w * 256 + cl;
    const size_t at = ((size_t) tb * D + c0) * TB + t, yat = ((size_t) tb * N + (c0 & (N - 1))) * TB + t;
#pragma unroll 1
    for (int k = 0; k < 4 * TB; k += 4) {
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
            for (int e = 0; e < 4; ++e) v += part[e][k * TB + threadIdx.x];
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
// With TB 4 and 8 the mix is also left as rows [t][2048], for the experts. inj = 2 sigmoid(mean_s P_s[256 + i] / rms_s).
// Blocks (32, token blocks) of 256 H: wave s takes stream s, 64 values of i; with H = 2 wave 4 + s takes the second half of
// up's columns.
template <int TY, int TB> INL constexpr int hc_halves() { return TY == Q8 && (TB == 4 || TB == 8) ? 2 : 1; }
template <int TY, int TB>
INL void hc_up_body(const u32* W, const float* P, const float* xr, const float* ssq, float* mixed, float* inj,
                     float* rows) {
    constexpr int H = hc_halves<TY, TB>();
    const int g = blockIdx.x, tb = blockIdx.y, w = wave() & 3, half = wave() >> 2, l = lane();
    __shared__ float lo[LR][TB];
    __shared__ float part[4][64][TB];
    cfloat* sq = K(ssq) + (size_t) tb * 8 * TB;
    const float* p = P + (size_t) tb * HC * DROWS * TB;
    float rs[HC][TB], mine[TB];   // mine: this wave's stream (rs[w] would put the array in memory)
#pragma unroll
    for (int t = 0; t < TB; ++t) mine[t] = rsq((sq[2 * w * TB + t] + sq[(2 * w + 1) * TB + t]) * (1.f / N) + EPS);
#pragma unroll
    for (int s = 0; s < HC; ++s)
#pragma unroll
        for (int t = 0; t < TB; ++t) rs[s][t] = rsq((sq[2 * s * TB + t] + sq[(2 * s + 1) * TB + t]) * (1.f / N) + EPS);
    if (threadIdx.x < LR)
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            float v = 0.f;
#pragma unroll
            for (int s = 0; s < HC; ++s) v += p[(s * DROWS + threadIdx.x) * TB + t] * rs[s][t];
            lo[threadIdx.x][t] = silu(v * (1.f / HC));
        }
    if (g == 0 && threadIdx.x < HC) {
        float* o = inj + ((size_t) tb * HC + threadIdx.x) * TB;
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            float v = 0.f;
#pragma unroll
            for (int s = 0; s < HC; ++s) v += p[(s * DROWS + LR + threadIdx.x) * TB + t] * rs[s][t];
            o[t] = 2.f * sigm(v * (1.f / HC));
        }
    }
    __syncthreads();
    float a[TB] = {};
    const u32* wp = W + ((size_t) w * 32 + g) * sw<TY>() * 64 + l;
    // the LDS address is the same for all lanes; super256 wants a constant-space pointer, so the columns are unpacked here
    const int c0 = half * 128;
    unpack256<TY, 4 / H>(wp + half * (sw<TY>() / 2) * 64, [&](int c, float v) {
#pragma unroll
        for (int t = 0; t < TB; ++t) a[t] = fmaf(v, lo[c0 + c][t], a[t]);
    }, TB == 1 ? g : 0);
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
    KERNEL __launch_bounds__((256 * hc_halves<TY, TB>())) hc_up_##TY##_##TB(const u32* W, const float* P, const float* xr, const float* ssq,   \
                                                    float* mixed, float* inj, float* rows) {                           \
        hc_up_body<TY, TB>(W, P, xr, ssq, mixed, inj, rows);                                                            \
    }
#define F(TB) F2(8, TB) F2(13, TB)
TBS(F)
#undef F

// ================================================================ gated DeltaNet
constexpr int QKVZ = 12288, QKVZBA = 12352, HS = 128;
// Causal conv of kernel 4 over the q | k | v channels, silu, and for q and k the L2 norm of each head.
// y: [tb][QKVZBA][TB]; st0: past inputs [8192][STW], oldest first; the 3 before this call are entries off .. off + 2.
// st1: the last 3 inputs after it, or with spec (some of these tokens may be taken back) the 3 before it and all of its
// own, so that after keeping n tokens off = n. out: [t][GC]: 64 heads x 128, then the beta and alpha rows as they are.
// Blocks (65, token blocks) of 128.
constexpr int STW = 11, GC = 8192 + 64;
template <int TB>
INL void gdn_conv_body(const float* y, const float* cw, const float* st0, float* st1, float* out, int T, int off, int spec) {
    const int h = blockIdx.x, tb = blockIdx.y, c = h * HS + threadIdx.x, w = wave();
    if (h == 64) {
        if (threadIdx.x < 64)
#pragma unroll
            for (int i = 0; i < TB; ++i)
                if (tb * TB + i < T) out[(size_t) (tb * TB + i) * GC + 8192 + threadIdx.x] = y[((size_t) tb * QKVZBA + QKVZ + threadIdx.x) * TB + i];
        return;
    }
    __shared__ float part[2][TB];
    float x[TB + 3];   // x[i + 3]: token tb * TB + i
#pragma unroll
    for (int i = 0; i < TB + 3; ++i) {
        const int t = tb * TB + i - 3;
        x[i] = t < 0 ? st0[STW * c + off + t + 3] : t < T ? y[ix<TB>(t, c, QKVZBA)] : 0.f;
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
            if (t < T) st1[STW * c + i] = t < 0 ? st0[STW * c + off + t + 3] : y[ix<TB>(t, c, QKVZBA)];
        }
    }
}
#define F(TB)                                                                                                          \
    KERNEL gdn_conv_##TB(const float* y, const float* cw, const float* st0, float* st1, float* out, int T, int off,    \
                            int spec) {                                                                                \
        gdn_conv_body<TB>(y, cw, st0, st1, out, T, off, spec);                                                                 \
    }
TBS(F)
#undef F

// The recurrence: one block of 128 a value head, thread j owns S[.][j] in registers over the whole chunk.
// S *= g; d = (v - S^T k) beta; S += k d^T; o = S^T q / sqrt(128); then rms norm, weight, sigmoid(z).
// S: [32][128 i][128 j]. out: the input of ssm_out, [tb][4096][TB].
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
        r.k[0] = qp[2048], r.k[1] = qp[2048 + 64], r.v = c[4096 + h * HS + j], r.beta = c[8192 + h], r.g = c[8192 + 32 + h];
        if (own) r.q[0] = qp[0], r.q[1] = qp[64], r.z = y[ix<TB>(t, 8192 + h * HS + j, QKVZBA)];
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
        out[ix<TB>(t, h * HS + j, 4096)] = sq * q * wj * sigm(r.z);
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
TBS(F)
#undef F

// ================================================================ attention
constexpr int QKV = 9216, HD = 256, NQ = 16, NKV = 2, QSA_TOP = 512, QSA_DENSE = 4 * QSA_TOP + 3;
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
// q heads normed and roped into Q [t][16][256]; k normed, roped and v as they are into the cache (f16, [pos][2][256]).
// y: [tb][QKV][TB], rows 16 x [q 256 | gate 256], k 2 x 256, v 2 x 256. Blocks (20, T) of 64, 4 values a lane.
template <int TB>
INL void attn_prep_body(const float* y, const float* qn, const float* kn, float* Q, _Float16* Kc, _Float16* Vc, int pos0) {
    const int h = blockIdx.x, t = blockIdx.y, pos = pos0 + t;
    const int row = h < 16 ? h * 512 : 8192 + (h - 16) * HD;
    if (h >= 18) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = threadIdx.x * 4 + k;
            Vc[((size_t) pos * NKV + h - 18) * HD + i] = (_Float16) y[ix<TB>(t, row + i, QKV)];
        }
        return;
    }
    const float* nw = h < 16 ? qn : kn;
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
        if (h < 16) Q[((size_t) t * NQ + h) * HD + i] = v;
        else Kc[((size_t) pos * NKV + h - 16) * HD + i] = (_Float16) v;
    }
}
#define F(TB)                                                                                                          \
    KERNEL attn_prep_##TB(const float* y, const float* qn, const float* kn, float* Q, _Float16* Kc, _Float16* Vc,      \
                          int pos0) {                                                                                  \
        attn_prep_body<TB>(y, qn, kn, Q, Kc, Vc, pos0);                                                                \
    }
TBS(F)
#undef F

// Softmax attention of the 8 query heads of one K/V head. Blocks (2 * parts, T) of one wave; a block takes every
// parts-th run of 64 positions and leaves its maximum, sum and weighted values (attn_fin merges them).
// K phase: a lane a position. V phase: a lane 4 dims, the weights read across lanes.
// sel: [t][512] block numbers (4 positions each) for tokens whose context is past QSA_DENSE, else every position.
KERNEL __launch_bounds__(64) attn(const float* Q, const _Float16* Kc, const _Float16* Vc, const int* sel, int pos0, int parts,
                                  float* A, float* ML) {
    const int kv = blockIdx.x / parts, pt = blockIdx.x % parts, t = blockIdx.y, l = threadIdx.x;
    const int ctx = pos0 + t + 1;
    const bool sparse = ctx / 4 > QSA_TOP;
    const int ntail = ctx & 3, n = sparse ? 4 * QSA_TOP + ntail : ctx;
    const int* sl = sel + (size_t) t * QSA_TOP;
    cfloat* q = K(Q) + ((size_t) t * NQ + kv * 8) * HD;
    float m[8], ls[8], acc[8][4];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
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
        float s[8] = {};
#pragma unroll 4
        for (int c = 0; c < HD; c += 8) {
            const uint4 u = *(const uint4*) (kr + c);
            const u32 uu[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float kx = half_lo(uu[e >> 1] >> (16 * (e & 1)));
#pragma unroll
                for (int h = 0; h < 8; ++h) s[h] = fmaf(q[h * HD + c + e], kx, s[h]);
            }
        }
#pragma unroll
        for (int h = 0; h < 8; ++h) {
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
            for (int h = 0; h < 8; ++h) {
                const float al = rl(s[h], j);
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[h][k] = fmaf(al, v[k], acc[h][k]);
            }
        }
    }
    const size_t o = ((size_t) t * NKV + kv) * parts + pt;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        float* ap = A + (o * 8 + h) * HD + 4 * l;
#pragma unroll
        for (int k = 0; k < 4; ++k) ap[k] = acc[h][k];
        if (l == 0) ML[(o * 8 + h) * 2] = m[h], ML[(o * 8 + h) * 2 + 1] = ls[h];
    }
}
// merges attn's parts, applies the head's gate: the input of attn_output, [tb][4096][TB]. Blocks (16, T) of 64
template <int TB> INL void attn_fin_body(const float* A, const float* ML, const float* y, float* out, int parts) {
    const int h = blockIdx.x, t = blockIdx.y, l = threadIdx.x;
    const size_t o = ((size_t) t * NKV + (h >> 3)) * parts;
    cfloat* ml = K(ML);
    float M = -INFINITY;
    for (int p = 0; p < parts; ++p) M = fmaxf(M, ml[((o + p) * 8 + (h & 7)) * 2]);
    float tot = 0.f, v[4] = {};
    for (int p = 0; p < parts; ++p) {
        const size_t e = (o + p) * 8 + (h & 7);
        const float f = __expf(ml[e * 2] - M);
        tot += ml[e * 2 + 1] * f;
        const float* ap = A + e * HD + 4 * l;
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] += ap[k] * f;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = 4 * l + k;
        out[ix<TB>(t, h * HD + i, 4096)] = v[k] / tot * sigm(y[ix<TB>(t, h * 512 + HD + i, QKV)]);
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
// top 8 of the 256 router logits (the lower expert on a tie), weights = their softmax. y: [tb][parts][DROWS][TB], to be summed; w[t][8] is
// the shared expert's sigmoid gate. Blocks (T) of 64, 4 experts a lane
template <int TB> INL void route_body(const float* y, int* sel, float* ws, int parts) {
    const int t = blockIdx.x, l = threadIdx.x;
    auto logit = [&](int c) __attribute__((always_inline)) {
        const float* q = y + ix<TB>(t, c, parts * DROWS);
        return parts == 1 ? q[0] : (q[0] + q[DROWS * TB]) + (q[2 * DROWS * TB] + q[3 * DROWS * TB]);   // 1 or 4
    };
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = logit(4 * l + k);
    float p[8], tot = 0.f;
#pragma unroll 1
    for (int r = 0; r < 8; ++r) {
        const float lm = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])), m = wmax(lm);
        const int at = __ffsll(__ballot(lm == m)) - 1;
        const int k = v[0] == lm ? 0 : v[1] == lm ? 1 : v[2] == lm ? 2 : 3;
        const int kk = rl(k, at);
        if (l == at) {
            sel[(size_t) t * 8 + r] = 4 * at + kk;
            v[kk] = -INFINITY;
        }
        p[r] = m;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) tot += __expf(p[r] - p[0]);
    if (l == 0) {
#pragma unroll
        for (int r = 0; r < 8; ++r) ws[(size_t) t * 9 + r] = __expf(p[r] - p[0]) / tot;
        ws[(size_t) t * 9 + 8] = sigm(logit(256));
    }
}
#define F(TB) KERNEL route_##TB(const float* y, int* sel, float* ws, int parts) { route_body<TB>(y, sel, ws, parts); }
TBS(F)
#undef F

// does nothing: what a launch costs
KERNEL nothing() {}

constexpr int FF = 512, FRG = FF / 64;
// One token: h[e] = silu(gate_e . x) * (up_e . x), e < 8 routed, e = 8 the shared expert. x: [2048]. Blocks (9 * 8) of
// 512; waves 0..3 the gate's quarters of the columns, 4..7 the up's
template <int TY, int TS>
INL void moe_gu_body(const u32* G, const u32* U, const u32* sG, const u32* sU, const int* sel, const float* x, float* h) {
    const int e = blockIdx.x / FRG, rg = blockIdx.x % FRG, w = wave(), l = lane(), cs = (w & 3) * 2;
    __shared__ float part[8][64];
    cfloat* xs = K(x) + cs * 256;
    float a[1] = {};
    if (e < 8) {
        const u32* p = (w < 4 ? G : U) + (((size_t) K(sel)[e] * FRG + rg) * 8 + cs) * sw<TY>() * 64 + l;
        super256<TY, 1, 2>(a, p, xs);
        super256<TY, 1, 2>(a, p + sw<TY>() * 64, xs + 256);
    } else {
        const u32* p = (w < 4 ? sG : sU) + ((size_t) rg * 8 + cs) * sw<TS>() * 64 + l;
        super256<TS, 1, 2>(a, p, xs);
        super256<TS, 1, 2>(a, p + sw<TS>() * 64, xs + 256);
    }
    part[w][l] = a[0];
    __syncthreads();
    if (w == 0) {
        auto sum = [&](int k) { return (part[k][l] + part[k + 1][l]) + (part[k + 2][l] + part[k + 3][l]); };
        h[(size_t) e * FF + rg * 64 + l] = silu(sum(0)) * sum(4);
    }
}
// y = sum_e ws[e] down_e . h[e]. Blocks (32) of 576: a wave an expert
template <int TY, int TS>
INL void moe_down_body(const u32* Dn, const u32* sD, const int* sel, const float* ws, const float* h, float* y) {
    const int rg = blockIdx.x, w = wave(), l = lane();
    __shared__ float part[9][64];
    cfloat* xs = K(h) + (size_t) w * FF;
    float a[1] = {};
    if (w < 8) {
        const u32* p = Dn + (((size_t) K(sel)[w] * 32 + rg) * 2) * sw<TY>() * 64 + l;
        super256<TY, 1, 2>(a, p, xs);
        super256<TY, 1, 2>(a, p + sw<TY>() * 64, xs + 256);
    } else {
        const u32* p = sD + ((size_t) rg * 2) * sw<TS>() * 64 + l;
        super256<TS, 1, 2>(a, p, xs);
        super256<TS, 1, 2>(a, p + sw<TS>() * 64, xs + 256);
    }
    part[w][l] = a[0] * K(ws)[w];
    __syncthreads();
    if (w == 0) {
        float s = part[0][l];
#pragma unroll
        for (int k = 1; k < 9; ++k) s += part[k][l];
        y[rg * 64 + l] = s;
    }
}
// A window's T <= 8 tokens often want the same experts (35 different ones among the 64 picks of 8 tokens), so there a
// weight is read once for up to 4 tokens. Job i < 8 T belongs to pick i (token * 8 + rank) and does the picks of the same
// expert from i on; it is empty when an earlier job has pick i. Jobs 8 T + j: the shared expert for tokens 4 j to 4 j + 3.
// Picks below 0 are skipped (share.h). at: rows of h, token * 9 + rank (rank 8: the shared expert). Returns how many.
INL int moe_job(const int* sel, int i, int T, int (&at)[4]) {
    if (i >= 8 * T) {
        const int t = (i - 8 * T) * 4, n = min(4, T - t);
#pragma unroll
        for (int k = 0; k < 4; ++k) at[k] = (t + k) * 9 + 8;
        return n;
    }
    const int l = lane(), mine = K(sel)[i];
    if (mine < 0) return 0;   // another card's
    unsigned long long m = __ballot(l < 8 * T && sel[l < 8 * T ? l : 0] == mine);
    if (__popcll(m & ((1ull << i) - 1)) & 3) return 0;
    m &= ~0ull << i;
    int n = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        at[k] = 0;
        if (m) {
            const int j = __ffsll(m) - 1;
            at[k] = (j >> 3) * 9 + (j & 7);
            m &= m - 1, ++n;
        }
    }
    return n;
}
// out[k] = P times 256 columns of this lane's row, from column c0, times row at[k] (stride C) of x
template <int TY, int P, int K> INL void moe_rows_n(const u32* p, const float* x, const int (&row)[4], int C, int c0, float (&out)[4]) {
    cfloat* xs[K];
#pragma unroll
    for (int k = 0; k < K; ++k) xs[k] = ::K(x) + (size_t) (u32) __builtin_amdgcn_readfirstlane(row[k]) * C;   // the same in all lanes
    float a[K] = {};
#pragma unroll 1
    for (int i = 0; i < P; ++i) rows256<TY, K>(a, p + i * sw<TY>() * 64, xs, c0 + i * 256);
#pragma unroll
    for (int k = 0; k < K; ++k) out[k] = a[k];
}
template <int TY, int P> INL void moe_rows(int n, const u32* p, const float* x, const int (&row)[4], int C, int c0, float (&out)[4]) {
    if (n == 1) moe_rows_n<TY, P, 1>(p, x, row, C, c0, out);
    else if (n == 2) moe_rows_n<TY, P, 2>(p, x, row, C, c0, out);
    else if (n == 3) moe_rows_n<TY, P, 3>(p, x, row, C, c0, out);
    else moe_rows_n<TY, P, 4>(p, x, row, C, c0, out);
}
// blocks (jobs * 8) of 512: waves as in moe_gu_body
template <int TY, int TS>
INL void moe_guw_body(const u32* G, const u32* U, const u32* sG, const u32* sU, const int* sel, const float* rows, float* h, int T) {
    const int i = blockIdx.x / FRG, rg = blockIdx.x % FRG, w = wave(), l = lane(), cs = (w & 3) * 2;
    __shared__ float part[8][64][4];
    int at[4], tok[4];
    const int n = moe_job(sel, i, T, at);
    if (!n) return;
#pragma unroll
    for (int k = 0; k < 4; ++k) tok[k] = at[k] / 9;
    float a[4] = {};
    if (i < 8 * T) moe_rows<TY, 2>(n, (w < 4 ? G : U) + (((size_t) K(sel)[i] * FRG + rg) * 8 + cs) * sw<TY>() * 64 + l, rows, tok, N, cs * 256, a);
    else moe_rows<TS, 2>(n, (w < 4 ? sG : sU) + ((size_t) rg * 8 + cs) * sw<TS>() * 64 + l, rows, tok, N, cs * 256, a);
    for (int k = 0; k < n; ++k) part[w][l][k] = a[k];
    __syncthreads();
    if (w == 0)
        for (int k = 0; k < n; ++k) {
            auto sum = [&](int s) { return (part[s][l][k] + part[s + 1][l][k]) + (part[s + 2][l][k] + part[s + 3][l][k]); };
            h[(size_t) at[k] * FF + rg * 64 + l] = silu(sum(0)) * sum(4);
        }
}
// jy[token * 9 + rank][2048] = down_e . h of the same row. Blocks (32, jobs) of 128: a
// wave takes half of the columns
template <int TY, int TS>
INL void moe_downw_body(const u32* Dn, const u32* sD, const int* sel, const float* h, float* jy, int T) {
    const int rg = blockIdx.x, i = blockIdx.y, w = wave(), l = lane();
    __shared__ float part[64][4];
    int at[4];
    const int n = moe_job(sel, i, T, at);
    if (!n) return;
    float a[4] = {};
    if (i < 8 * T) moe_rows<TY, 1>(n, Dn + (((size_t) K(sel)[i] * 32 + rg) * 2 + w) * sw<TY>() * 64 + l, h, at, FF, w * 256, a);
    else moe_rows<TS, 1>(n, sD + ((size_t) rg * 2 + w) * sw<TS>() * 64 + l, h, at, FF, w * 256, a);
    if (w == 1) for (int k = 0; k < n; ++k) part[l][k] = a[k];
    __syncthreads();
    if (w == 0) for (int k = 0; k < n; ++k) jy[(size_t) at[k] * N + rg * 64 + l] = a[k] + part[l][k];
}
// y[c][t] = sum_e ws[t][e] jy[t][e][c]. Blocks (32, T) of 64
KERNEL __launch_bounds__(64) moe_sumw(const float* __restrict__ jy, const float* ws, float* __restrict__ y, int TB) {
    const int c = blockIdx.x * 64 + threadIdx.x, t = blockIdx.y;
    float v[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) v[k] = jy[(size_t) (t * 9 + k) * N + c];
    float s = v[0] * K(ws)[t * 9];
#pragma unroll
    for (int k = 1; k < 9; ++k) s += v[k] * K(ws)[t * 9 + k];
    y[c * TB + t] = s;
}
#define MOEW(TY, TS)                                                                                                   \
    KERNEL __launch_bounds__(512) moe_guw_##TY##_##TS(const u32* G, const u32* U, const u32* sG, const u32* sU,        \
                                                      const int* sel, const float* rows, float* h, int T) {            \
        moe_guw_body<TY, TS>(G, U, sG, sU, sel, rows, h, T);                                                           \
    }                                                                                                                  \
    KERNEL __launch_bounds__(128) moe_downw_##TY##_##TS(const u32* Dn, const u32* sD, const int* sel, const float* h,   \
                                                       float* jy, int T) {                                             \
        moe_downw_body<TY, TS>(Dn, sD, sel, h, jy, T);                                                                 \
    }
#define MOE1(TY, TS)                                                                                                   \
    KERNEL __launch_bounds__(512) moe_gu1_##TY##_##TS(const u32* G, const u32* U, const u32* sG, const u32* sU,        \
                                                      const int* sel, const float* x, float* h) {                      \
        moe_gu_body<TY, TS>(G, U, sG, sU, sel, x, h);                                                                  \
    }                                                                                                                  \
    KERNEL __launch_bounds__(576) moe_down1_##TY##_##TS(const u32* Dn, const u32* sD, const int* sel, const float* ws, \
                                                        const float* h, float* y) {                                    \
        moe_down_body<TY, TS>(Dn, sD, sel, ws, h, y);                                                                  \
    }
#define MOEFS(TY, TS) MOE1(TY, TS) MOEW(TY, TS)
MOEFS(8, 8) MOEFS(12, 8) MOEFS(13, 8) MOEFS(14, 8) MOEFS(13, 13)

// ---------------------------------------------------------------- many tokens
// Sorts the chunk's T * 8 (token, expert) pairs into jobs of up to 16 pairs of one expert.
// jobs[0]: how many; jexp [job]: expert; jpair [job][16]: token * 8 + rank, or -1. One block of 256
KERNEL moe_jobs(const int* sel, int T, int* njobs, int* jexp, int* jpair) {
    __shared__ int cnt[256], base[256];
    const int i = threadIdx.x;
    cnt[i] = 0;
    __syncthreads();
    for (int p = i; p < T * 8; p += 256) atomicAdd(&cnt[sel[p]], 1);
    __syncthreads();
    if (i == 0) {
        int b = 0;
        for (int e = 0; e < 256; ++e) base[e] = b, b += (cnt[e] + 15) >> 4;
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
    for (int p = i; p < T * 8; p += 256) {
        const int e = sel[p], k = atomicAdd(&cnt[e], 1);
        jpair[(base[e] + (k >> 4)) * 16 + (k & 15)] = p;
    }
}
// [tb][C][16] -> [t][C]. Blocks (C / 64, token blocks) of 64, transposed in LDS so that memory sees whole lines
KERNEL __launch_bounds__(64) to_rows16(const float* __restrict__ x, float* __restrict__ o, int C) {
    const int c0 = blockIdx.x * 64, tb = blockIdx.y, l = threadIdx.x;
    __shared__ float m[16][64];
#pragma unroll
    for (int k = 0; k < 16; ++k) m[l & 15][k * 4 + (l >> 4)] = x[((size_t) tb * C + c0 + k * 4) * 16 + l];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 16; ++k) o[(size_t) (tb * 16 + k) * C + c0 + l] = m[k][l];
}
// the jobs' inputs [job][2048][16] from the rows [t][2048]. Blocks (32, jobs) of 64
KERNEL __launch_bounds__(64) moe_gather(const float* __restrict__ x, const int* njobs, const int* jpair, float* __restrict__ jx) {
    const int j = blockIdx.y, c0 = blockIdx.x * 64, l = threadIdx.x;
    if (j >= K(njobs)[0]) return;
    __shared__ float m[64][16];
    cint* pr = K(jpair) + j * 16;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        const int p = pr[s];
        m[l][s] = p < 0 ? 0.f : x[(size_t) (p >> 3) * N + c0 + l];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 16; ++k) jx[((size_t) j * N + c0 + k * 4) * 16 + l] = m[k * 4 + (l >> 4)][l & 15];
}
// jh [job][512][16] = silu(gate . x) * (up . x). Blocks (8, jobs) of 256: waves 0 and 1 the gate's halves of the
// columns, 2 and 3 the up's
template <int TY> INL void moe_gu16_body(const u32* G, const u32* U, const int* njobs, const int* jexp, const float* jx, float* jh) {
    const int j = blockIdx.y, rg = blockIdx.x, l = lane(), w = wave(), c0 = (w & 1) * 4;
    if (j >= K(njobs)[0]) return;
    __shared__ float part[4][64][16];
    const u32* p = (w < 2 ? G : U) + (((size_t) K(jexp)[j] * FRG + rg) * 8 + c0) * sw<TY>() * 64 + l;
    cfloat* x = K(jx) + ((size_t) j * N + c0 * 256) * 16;
    float a[16] = {};
#pragma unroll 1
    for (int i = 0; i < 4; ++i) super256<TY, 16>(a, p + i * sw<TY>() * 64, x + i * 256 * 16);
#pragma unroll
    for (int s = 0; s < 16; ++s) part[w][l][s] = a[s];
    __syncthreads();
    if (w == 0) {
#pragma unroll
        for (int s = 0; s < 16; ++s)
            jh[(((size_t) j * FF) + rg * 64 + l) * 16 + s] = silu(part[0][l][s] + part[1][l][s]) * (part[2][l][s] + part[3][l][s]);
    }
}
// jy [pair][2048] = down . h. Blocks (32, jobs) of 64
template <int TY> INL void moe_down16_body(const u32* Dn, const int* njobs, const int* jexp, const int* jpair, const float* jh, float* jy) {
    const int j = blockIdx.y, rg = blockIdx.x, l = threadIdx.x;
    if (j >= K(njobs)[0]) return;
    const size_t o = ((size_t) K(jexp)[j] * 32 + rg) * 2 * sw<TY>() * 64 + l;
    cfloat* x = K(jh) + (size_t) j * FF * 16;
    float a[16] = {};
    super256<TY, 16>(a, Dn + o, x);
    super256<TY, 16>(a, Dn + o + sw<TY>() * 64, x + 256 * 16);
    cint* pr = K(jpair) + j * 16;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        const int p = pr[s];
        if (p >= 0) jy[(size_t) p * N + rg * 64 + l] = a[s];
    }
}
#define MOE16(TY)                                                                                                      \
    KERNEL __launch_bounds__(256) moe_gu16_##TY(const u32* G, const u32* U, const int* njobs, const int* jexp, const float* jx, float* jh) {  \
        moe_gu16_body<TY>(G, U, njobs, jexp, jx, jh);                                                                  \
    }                                                                                                                  \
    KERNEL moe_down16_##TY(const u32* Dn, const int* njobs, const int* jexp, const int* jpair, const float* jh,        \
                           float* jy) {                                                                                \
        moe_down16_body<TY>(Dn, njobs, jexp, jpair, jh, jy);                                                           \
    }
MOE16(8) MOE16(12) MOE16(13) MOE16(14)
// the shared expert's h from its stacked gate | up product [tb][1024][16]. Blocks (8, token blocks) of 64
KERNEL swiglu16(const float* gu, float* h) {
    const int r = blockIdx.x * 64 + threadIdx.x, tb = blockIdx.y;
#pragma unroll
    for (int s = 0; s < 16; ++s)
        h[((size_t) tb * FF + r) * 16 + s] = silu(gu[((size_t) tb * 2 * FF + r) * 16 + s]) * gu[((size_t) tb * 2 * FF + FF + r) * 16 + s];
}
// y [tb][2048][16] = sum_k w_k jy[t * 8 + k] + w_8 shared. Blocks (32, token blocks) of 64
KERNEL moe_sum16(const float* jy, const float* sh, const float* ws, float* y, int T) {
    const int r = blockIdx.x * 64 + threadIdx.x, tb = blockIdx.y;
#pragma unroll 1
    for (int i = 0; i < 16; ++i) {
        const int t = tb * 16 + i;
        float s = 0.f;
        if (t < T) {
            cfloat* w = K(ws) + (size_t) t * 9;
#pragma unroll
            for (int k = 0; k < 8; ++k) s += w[k] * jy[((size_t) t * 8 + k) * N + r];
            s += w[8] * sh[((size_t) tb * N + r) * 16 + i];
        }
        y[((size_t) tb * N + r) * 16 + i] = s;
    }
}

// ================================================================ the engram (PLE) layer
// y: [tb][10240][TB]: the key's 4 x 2048 rows, then the value's 2048. For stream c: score = key_c . query_c / sqrt(N)
// (key and the residual rms-normed), gated = value * sigmoid(sign(score) sqrt|score|), gn = the conv's normed input.
// Blocks (4, T) of 64, 32 values a lane; gated, gn: [t][D]
template <int TB>
INL void ple_gate_body(const float* y, const float* res, const float* nk, const float* nq, const float* nc, float* gated, float* gn) {
    const int c = blockIdx.x, t = blockIdx.y, l = threadIdx.x;
    float sk = 0.f, sq = 0.f, kq = 0.f, sv = 0.f;
#pragma unroll 4
    for (int i = c * N + l; i < (c + 1) * N; i += 64) {
        const float k = y[ix<TB>(t, i, 10240)], r = res[ix<TB>(t, i, D)], v = y[ix<TB>(t, D + (i & (N - 1)), 10240)];
        sk += k * k, sq += r * r, kq += (k * nk[i]) * (r * nq[i]), sv += v * v;
    }
    sk = wsum(sk), sq = wsum(sq), kq = wsum(kq), sv = wsum(sv);
    const float s = kq * rsq(sk * (1.f / N) + EPS) * rsq(sq * (1.f / N) + EPS) * rsq((float) N);
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float g = sigm(s > 0.f ? mag : s < 0.f ? -mag : 0.f);
    const float r = rsq(sv * g * g * (1.f / N) + EPS);
#pragma unroll 4
    for (int i = c * N + l; i < (c + 1) * N; i += 64) {
        const float v = y[ix<TB>(t, D + (i & (N - 1)), 10240)] * g;
        gated[(size_t) t * D + i] = v;
        gn[(size_t) t * D + i] = v * r * nc[i];
    }
}
// res += gated + silu(conv(gn)): depthwise, kernel 4, dilation 3. h0 / h1: the 9 inputs before / after this chunk,
// newest first, [9 + 7][D]; the first skip of h0 were taken back. Blocks (128, T) of 64; the first row's blocks also leave h1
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
#include "share.h"
