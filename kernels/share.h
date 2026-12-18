// A window's experts on all cards at once. The layer's own card has all of its experts, card k of P also those numbered
// k, k + P, ... of the other cards' layers. The layer's card posts the tokens in host memory and raises a flag; the others
// wait for it in a kernel (HIP's events take three times as long), run their experts and post a sum a token back.
// Included by engine.hip.
#pragma once

#define SEEN_BY_ALL __atomic_thread_fence(__ATOMIC_SEQ_CST)
// a box: the picks [T][8], their weights [T][9], then rows [T][N]
constexpr int BOX_WS = 64, BOX_ROWS = 1024;   // in words

// Until `flag` is `seq`. Gives up after some 20 s, or at once when another wait has: the host looks at `bad`.
INL void wait_for(const volatile int* flag, int seq, volatile int* bad) {
    if (*flag == seq || *bad) return;
    for (int i = 0; i < 1 << 24; ++i)
        if (*flag == seq) return;
    *bad = 1;
}
// Every token has a block and a flag of its own, so that their reads and writes overlap. Blocks (T) of 256
// Posts a token, then strikes the other cards' picks from this card's list
KERNEL __launch_bounds__(256) share_post(const float* __restrict__ rows, int* __restrict__ sel, const float* __restrict__ ws,
                                         int P, int k, int* __restrict__ box, volatile int* flags, int seq) {
    const int i = threadIdx.x, t = blockIdx.x;
    if (i < 8) {
        const int e = sel[t * 8 + i];
        box[t * 8 + i] = e;
        if (e % P != k) sel[t * 8 + i] = -1;
    }
    if (i < 9) ((float*) box)[BOX_WS + t * 9 + i] = ws[t * 9 + i];
    const float4* x = (const float4*) rows + t * (N / 4) + i;
    float4* o = (float4*) (box + BOX_ROWS) + t * (N / 4) + i;
    const float4 a = x[0], b = x[256];
    o[0] = a, o[256] = b;
    SEEN_BY_ALL;
    __syncthreads();
    if (i == 0) {
        flags[t] = seq;
        SEEN_BY_ALL;
    }
}
// Waits for a token and takes it; of the picks only this card's, by their place among its experts
KERNEL __launch_bounds__(256) share_take(const int* __restrict__ box, const volatile int* flags, int seq, volatile int* bad, int P, int k,
                                         int* __restrict__ sel, float* __restrict__ ws, float* __restrict__ rows) {
    const int i = threadIdx.x, t = blockIdx.x;
    if (i == 0) wait_for(flags + t, seq, bad);
    __syncthreads();
    SEEN_BY_ALL;
    const float4* x = (const float4*) (box + BOX_ROWS) + t * (N / 4) + i;
    float4* o = (float4*) rows + t * (N / 4) + i;
    const float4 a = x[0], b = x[256];
    o[0] = a, o[256] = b;
    if (i < 9) ws[t * 9 + i] = ((const float*) box)[BOX_WS + t * 9 + i];
    if (i < 8) {
        const int e = box[t * 8 + i];
        sel[t * 8 + i] = e % P == k ? e / P : -1;
    }
}
// a token's sum over the experts this card ran, 4 channels from 4 q on; n: 8, or 9 with the shared expert
INL float4 share_sum(const float* jy, const int* sel, const float* ws, int t, int q, int n) {
    float4 v[9], s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int r = 0; r < 9; ++r) v[r] = ((const float4*) (jy + (size_t) (t * 9 + r) * N))[q];
#pragma unroll
    for (int r = 0; r < 9; ++r)
        if (r == 8 ? n == 9 : K(sel)[t * 8 + r] >= 0) {
            const float w = K(ws)[t * 9 + r];
            s.x += v[r].x * w, s.y += v[r].y * w, s.z += v[r].z * w, s.w += v[r].w * w;
        }
    return s;
}
// Blocks (T) of 512
KERNEL __launch_bounds__(512) share_answer(const float* __restrict__ jy, const int* sel, const float* ws, float* __restrict__ box,
                                           volatile int* flags, int seq) {
    const int q = threadIdx.x, t = blockIdx.x;
    ((float4*) (box + BOX_ROWS))[t * (N / 4) + q] = share_sum(jy, sel, ws, t, q, 8);
    SEEN_BY_ALL;
    __syncthreads();
    if (q == 0) {
        flags[t] = seq;
        SEEN_BY_ALL;
    }
}
// y [N][TB] = this card's sum and the others'. Card c's answer is c + 1 boxes on from `boxes`, its flags likewise. Blocks (T) of 512
KERNEL __launch_bounds__(512) share_all(const float* __restrict__ jy, const int* sel, const float* ws, int TB, int P, int k,
                                        const float* __restrict__ boxes, int box_words, const volatile int* flags, int flag_words, int seq,
                                        volatile int* bad, float* __restrict__ y) {
    const int q = threadIdx.x, t = blockIdx.x;
    float4 s = share_sum(jy, sel, ws, t, q, 9);
#pragma unroll 1
    for (int c = 0; c < P; ++c) {
        if (c == k) continue;
        if (q == 0) wait_for(flags + (c + 1) * flag_words + t, seq, bad);
        __syncthreads();
        SEEN_BY_ALL;
        const float4 v = ((const float4*) (boxes + (size_t) (c + 1) * box_words + BOX_ROWS))[t * (N / 4) + q];
        s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
    }
    y[(q * 4) * TB + t] = s.x, y[(q * 4 + 1) * TB + t] = s.y, y[(q * 4 + 2) * TB + t] = s.z, y[(q * 4 + 3) * TB + t] = s.w;
}
