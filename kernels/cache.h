// Experts that live in system RAM and take turns in a layer's slots on the card. Everything here runs on the card, so a pass can
// be handed out whole: the router's picks decide what is copied, and the copies are done by a kernel that reads system RAM.
// Most picks are of experts that have a slot. Their work is done while the others are copied, in up to three rounds: round 0
// copies into slots this pass does not use, round 1 into those whose work is done by then, and round 2, which hardly ever has
// anything to do, into any.
// A layer's books, st: how many experts FETCH has to copy in each round, MISSES so far; then by expert its slot or -1, whether it
// waits for the next round, and its SCORE, how often it was picked, counting half after 128 tokens; by slot its expert or -1 and
// whether round 0 filled it; and the copies to do by round (slot | expert << 16).
#pragma once
enum { FETCH = 0, MISSES = 3, HEAD = 4, ROUNDS = 3 };

// place [ROUNDS + 1][picks]: the slot of every pick, or -1: first of those that had one, then of those copied in each round.
// Without `split` the first has those of round 0 as well. Slots for a third of all
// experts are enough: all are taken, so a pass lacks at most the EXPERTS - slots others, and the rounds have 2 * slots places: what
// round 0 does not use round 1 does, and round 2 may use all. One block of EXPERTS
KERNEL __launch_bounds__(EXPERTS) cache_plan(const int* sel, int* place, int* st, int slots, int picks, int round, int split) {
    static_assert(EXPERTS == 512);
    constexpr int W = EXPERTS / 64;
    const int i = threadIdx.x, w = wave(), l = lane();
    int *slot_of = st + HEAD, *waits = slot_of + EXPERTS, *who = waits + 2 * EXPERTS, *filled = who + EXPERTS, *todo = filled + (1 + round) * EXPERTS;
    float* score = (float*) (waits + EXPERTS);
    __shared__ int want[EXPERTS], used[EXPERTS], victim[EXPERTS], cnt[W];
    __shared__ float sc[EXPERTS];
    // how many lanes of the block before this one, and how many in all, have `on`
    auto rank = [&](bool on, int& all) __attribute__((always_inline)) {
        const unsigned long long b = __ballot(on);
        __syncthreads();
        if (l == 0) cnt[w] = __popcll(b);
        __syncthreads();
        int r = __mbcnt_hi((u32) (b >> 32), __mbcnt_lo((u32) b, 0));
        all = 0;
#pragma unroll
        for (int k = 0; k < W; ++k) r += k < w ? cnt[k] : 0, all += cnt[k];
        return r;
    };
    want[i] = round ? waits[i] : 0, used[i] = round == 1 ? filled[i] : 0;
    __syncthreads();
    if (!round)
        for (int p = i; p < picks; p += EXPERTS) atomicAdd(&want[sel[p]], 1);
    __syncthreads();
    const bool mine = want[i];
    sc[i] = round ? score[i] : score[i] * exp2f(picks / TOPK * (-1.f / 128.f)) + want[i];
    if (!round) score[i] = sc[i];
    int s = slot_of[i];
    const bool miss = mine && s < 0;
    if (mine && !miss) used[s] = 1;
    __syncthreads();
    const bool free = i < slots && !used[i];
    int misses, frees;
    const int r = rank(miss, misses);
    rank(free, frees);
    const int n = min(misses, frees);
    bool taken = false;
    if (n) {
        // the n free slots whose experts have the lowest scores: all below `lo`, and the first of those at `lo`. Floats from 0
        // up are in the order of their bits
        const int at = free && who[i] >= 0 ? __float_as_int(sc[who[i]]) : 0;
        int lo = 0, hi = 0x7f800000;   // count(at < lo) <= n
        while (lo < hi) {
            const int mid = lo + (hi - lo + 1) / 2;
            int c;
            rank(free && at < mid, c);
            if (c <= n) lo = mid;
            else hi = mid - 1;
        }
        int before, same;
        const int a = rank(free && at < lo, before), b = rank(free && at == lo, same);
        if (free && at < lo) victim[a] = i, taken = true;
        else if (free && at == lo && before + b < n) victim[before + b] = i, taken = true;
        __syncthreads();
        if (miss && r < n) {
            s = victim[r];
            if (who[s] >= 0) slot_of[who[s]] = -1;
            who[s] = i, slot_of[i] = s, todo[r] = s | i << 16;
        }
    }
    if (!round) filled[i] = taken;
    waits[i] = miss && r >= n;
    __syncthreads();
    want[i] = mine && !miss ? s : -1, used[i] = miss && r < n ? s : -1;   // from here on: its slot, had or given now
    __syncthreads();
    for (int p = i; p < picks; p += EXPERTS) {
        const int e = sel[p], had = want[e], got = used[e];
        if (!round) place[p] = split ? had : max(had, got);
        if (split) place[(round + 1) * picks + p] = got;
    }
    if (i == 0) st[FETCH + round] = n, st[MISSES] += n;
}

// The copies `cache_plan` asked for. An expert in system RAM: gw words of the gate, gw of the up, dw of the down; on the card the
// three are apart. Blocks (any number) of 256, which share the work
KERNEL __launch_bounds__(256) cache_fetch(const int* st, const u32* ram, u32* G, u32* U, u32* Dn, int gw, int dw, int round) {
    const int n = st[FETCH + round], words = 2 * gw + dw, l = threadIdx.x;
    const int* todo = st + HEAD + (5 + round) * EXPERTS;
    const int per = (words + 1023) / 1024;   // pieces of an expert
#pragma unroll 1
    for (int k = blockIdx.x; k < n * per; k += gridDim.x) {
        const int job = todo[k / per], slot = job & 0xffff, e = job >> 16, q = (k % per) * 1024 + l * 4;
        if (q >= words) continue;
        const uint4 v = *(const uint4*) (ram + (size_t) e * words + q);
        u32* o = q < gw ? G + (size_t) slot * gw + q : q < 2 * gw ? U + (size_t) slot * gw + q - gw : Dn + (size_t) slot * dw + q - 2 * gw;
        *(uint4*) o = v;
    }
}
