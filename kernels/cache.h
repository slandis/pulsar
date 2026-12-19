// Experts that live in system RAM and take turns in a layer's slots on the card. Everything here runs on the card, so a pass can
// be handed out whole: the router's picks decide what is copied, and the copies are done by a kernel that reads system RAM.
// A layer's books, st: CLOCK, how many experts FETCH has to copy, MISSES so far, then by expert its slot or -1 and whether it
// waits for the next round, and by slot its expert or -1, when it was last picked, and the copies to do (slot | expert << 16).
#pragma once
enum { CLOCK = 0, FETCH = 1, MISSES = 2, HEAD = 4 };

// place: the slot of every pick, -1 for picks of experts that find no slot now. Those get theirs in the next round, when this
// round's experts have done their work: with slots for half of all experts two rounds are enough. One block of EXPERTS
KERNEL __launch_bounds__(EXPERTS) cache_plan(const int* sel, int* place, int* st, int slots, int picks, int round) {
    static_assert(EXPERTS == 512);
    constexpr int W = EXPERTS / 64;
    const int i = threadIdx.x, w = wave(), l = lane();
    int *slot_of = st + HEAD, *waits = slot_of + EXPERTS, *who = waits + EXPERTS, *last = who + EXPERTS, *todo = last + EXPERTS;
    __shared__ int want[EXPERTS], used[EXPERTS], victim[EXPERTS], cnt[W];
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
    want[i] = round ? waits[i] : 0, used[i] = 0;
    const int now = st[CLOCK] + 1;
    __syncthreads();
    if (!round)
        for (int p = i; p < picks; p += EXPERTS) want[sel[p]] = 1;
    __syncthreads();
    const bool mine = want[i];
    int s = slot_of[i];
    if (mine && s >= 0) used[s] = 1, last[s] = now;
    __syncthreads();
    const bool miss = mine && s < 0, free = i < slots && !used[i];
    int misses, frees;
    const int r = rank(miss, misses);
    rank(free, frees);
    const int n = min(misses, frees);
    if (n) {
        // the n free slots picked longest ago: all last picked before `lo`, and the first of those picked at `lo`
        const int at = last[i];
        int lo = 0, hi = now;   // count(at < lo) <= n
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            int c;
            rank(free && at < mid, c);
            if (c <= n) lo = mid;
            else hi = mid - 1;
        }
        int before, same;
        const int a = rank(free && at < lo, before), b = rank(free && at == lo, same);
        if (free && at < lo) victim[a] = i;
        else if (free && at == lo && before + b < n) victim[before + b] = i;
        __syncthreads();
        if (miss && r < n) {
            s = victim[r];
            if (who[s] >= 0) slot_of[who[s]] = -1;
            who[s] = i, slot_of[i] = s, last[s] = now, todo[r] = s | i << 16;
        }
    }
    waits[i] = miss && r >= n;
    __syncthreads();
    want[i] = mine ? s : -1;   // from here on: its slot
    __syncthreads();
    for (int p = i; p < picks; p += EXPERTS) place[p] = want[sel[p]];
    if (i == 0) st[CLOCK] = now, st[FETCH] = n, st[MISSES] += n;
}

// The copies `cache_plan` asked for. An expert in system RAM: gw words of the gate, gw of the up, dw of the down; on the card the
// three are apart. Blocks (any number) of 256, which share the work
KERNEL __launch_bounds__(256) cache_fetch(const int* st, const u32* ram, u32* G, u32* U, u32* Dn, int gw, int dw) {
    const int n = st[FETCH], words = 2 * gw + dw, l = threadIdx.x;
    const int* todo = st + HEAD + 4 * EXPERTS;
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
