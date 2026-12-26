// Stage 0 of a layer split (HANDOFF.md, "Ideas from ruby-gfx900"): what it costs four cards to gather a vector inside
// kernels, and the least a kernel costs.
//
// - gather: every card writes its share of a vector into each other card's memory (or into pinned host memory), raises a
//   flag there, and waits for the others' flags; again and again, inside one kernel, or as one kernel a round (as a pass
//   made of separate kernels would do it). Shares are double-buffered by the round's parity: a card can only be two rounds
//   ahead of another once that one has read the older shares.
// - launches: kernels back to back on one card, empty ones and ones about the size of a layer's small steps.
// Every wait has a deadline, so a flag that never arrives ends the test with an error instead of hanging a card.
//
// Build and run (nothing else on the cards):
//   /opt/rocm/bin/hipcc -O2 --offload-arch=gfx900 handoff/tools/gather.hip -o /tmp/gather && /tmp/gather
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); exit(1); } } while (0)

constexpr int MAXC = 4;                 // cards
constexpr int MAXB = 64 << 10;          // most bytes of one card's share
constexpr int THREADS = 256;
constexpr unsigned long long LIMIT = 25ull * 1000 * 1000 * 2;   // wall_clock64 at 25 MHz on gfx900: 2 s

struct Where {
    char* recv[MAXC];   // card d's buffer for the shares, [2 parities][MAXC senders][MAXB]
    int* flag[MAXC];    // card d's flags, [MAXC senders] (one int a sender, 64 bytes apart)
};

// `rounds` gathers from `seq0 + 1` on. Card `me` of `nc`; `bytes` its share. err counts deadlines missed and wrong data.
__global__ void __launch_bounds__(THREADS) gather(Where w, int me, int nc, int bytes, int seq0, int rounds, int* err, unsigned long long* ticks) {
    const unsigned long long t0 = wall_clock64();
    const int n4 = bytes / 16;
    for (int seq = seq0 + 1; seq <= seq0 + rounds; ++seq) {
        const size_t slot = (size_t) (seq & 1) * MAXC * MAXB + (size_t) me * MAXB;
        for (int d = 0; d < nc; ++d) {
            if (d == me) continue;
            int4* dst = (int4*) (w.recv[d] + slot);
            for (int i = threadIdx.x; i < n4; i += THREADS) dst[i] = make_int4(seq, me, i, 0);
        }
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int d = 0; d < nc; ++d)
                if (d != me) __hip_atomic_store(w.flag[d] + me * 16, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            const unsigned long long w0 = wall_clock64();
            for (int s = 0; s < nc; ++s) {
                if (s == me) continue;
                while (__hip_atomic_load(w.flag[me] + s * 16, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
                    if (wall_clock64() - w0 > LIMIT) { atomicAdd(err, 1); *ticks = 0; return; }
                }
            }
        }
        __syncthreads();
        // read what came, as the next step would; check a word of each share
        int bad = 0;
        for (int s = 0; s < nc; ++s) {
            if (s == me) continue;
            const int4* src = (const int4*) (w.recv[me] + (size_t) (seq & 1) * MAXC * MAXB + (size_t) s * MAXB);
            for (int i = threadIdx.x; i < n4; i += THREADS) {
                const int4 v = src[i];   // the buffers are uncached: this reads what the other card wrote
                bad += v.x != seq || v.y != s || v.z != i;
            }
        }
        if (bad) atomicAdd(err, 1);
    }
    if (threadIdx.x == 0) *ticks = wall_clock64() - t0;
}

__global__ void nothing() {}
// about a small step of a layer: 64 blocks that read and write 128 KB in all
__global__ void small(const float4* x, float4* y) {
    const int i = blockIdx.x * 128 + (threadIdx.x & 127);
    y[i] = x[i];
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main() {
    int nc = 0;
    CK(hipGetDeviceCount(&nc));
    if (nc > MAXC) nc = MAXC;
    printf("%d cards\n", nc);
    for (int a = 0; a < nc; ++a) {
        CK(hipSetDevice(a));
        for (int b = 0; b < nc; ++b) if (a != b) {
            int c = 0; CK(hipDeviceCanAccessPeer(&c, a, b));
            if (!c) { printf("card %d cannot reach card %d\n", a, b); return 1; }
            hipError_t e = hipDeviceEnablePeerAccess(b, 0);
            if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) CK(e);
        }
    }
    const size_t RB = (size_t) 2 * MAXC * MAXB, FB = MAXC * 64;
    Where card{}, host{};
    std::vector<int*> err(nc);
    std::vector<unsigned long long*> ticks(nc);
    std::vector<double> khz(nc);
    for (int d = 0; d < nc; ++d) {
        CK(hipSetDevice(d));
        CK(hipExtMallocWithFlags((void**) &card.recv[d], RB, hipDeviceMallocUncached));
        CK(hipExtMallocWithFlags((void**) &card.flag[d], FB, hipDeviceMallocUncached));
        CK(hipHostMalloc((void**) &host.recv[d], RB, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
        CK(hipHostMalloc((void**) &host.flag[d], FB, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
        CK(hipMalloc(&err[d], 4));
        CK(hipMalloc(&ticks[d], 8));
        int k = 0; CK(hipDeviceGetAttribute(&k, hipDeviceAttributeWallClockRate, d));
        khz[d] = k;
    }
    // runs `rounds` gathers on cards 0..n-1: in one kernel, or one kernel a round. Microseconds a round, or -1 on an error.
    int seq = 0;
    auto run = [&](Where& w, int n, int bytes, int rounds, bool fused) -> double {
        for (int d = 0; d < n; ++d) {
            CK(hipSetDevice(d));
            CK(hipMemset(err[d], 0, 4));
            CK(hipDeviceSynchronize());
        }
        const int s0 = seq;
        seq += rounds;
        std::vector<std::thread> th;
        double t = now();
        for (int d = 0; d < n; ++d)
            th.emplace_back([&, d] {
                CK(hipSetDevice(d));
                if (fused) gather<<<1, THREADS>>>(w, d, n, bytes, s0, rounds, err[d], ticks[d]);
                else for (int r = 0; r < rounds; ++r) gather<<<1, THREADS>>>(w, d, n, bytes, s0 + r, 1, err[d], ticks[d]);
                CK(hipDeviceSynchronize());
            });
        for (auto& x : th) x.join();
        t = now() - t;
        int bad = 0;
        for (int d = 0; d < n; ++d) { int e = 0; CK(hipMemcpy(&e, err[d], 4, hipMemcpyDeviceToHost)); bad += e; }
        if (bad) return -1;
        if (!fused) return t / rounds * 1e6;
        unsigned long long tk = 0;
        CK(hipMemcpy(&tk, ticks[0], 8, hipMemcpyDeviceToHost));
        return tk / (khz[0] / 1000.0) / rounds;
    };

    printf("\ngather, microseconds a round (each card's share of the vector in bytes; 2 and 4 cards)\n");
    printf("%8s %10s %10s %10s %10s %14s %14s\n", "share", "peer 2", "peer 4", "host 2", "host 4", "peer 4, kernels", "host 4, kernels");
    for (int bytes : {16, 512, 2048, 8192, 32768}) {
        const double p2 = run(card, 2, bytes, 5000, true), p4 = run(card, nc, bytes, 5000, true);
        const double h2 = run(host, 2, bytes, 5000, true), h4 = run(host, nc, bytes, 5000, true);
        const double pk = run(card, nc, bytes, 2000, false), hk = run(host, nc, bytes, 2000, false);
        printf("%8d %10.2f %10.2f %10.2f %10.2f %14.2f %14.2f\n", bytes, p2, p4, h2, h4, pk, hk);
    }

    printf("\nkernels back to back on card 0, microseconds each\n");
    CK(hipSetDevice(0));
    float4 *x, *y;
    CK(hipMalloc(&x, 64 * 128 * 16)); CK(hipMalloc(&y, 64 * 128 * 16));
    for (int pass = 0; pass < 2; ++pass) {
        const int K = 5000;
        nothing<<<1, 64>>>(); CK(hipDeviceSynchronize());
        double t = now();
        for (int k = 0; k < K; ++k) nothing<<<1, 64>>>();
        CK(hipDeviceSynchronize());
        const double e = (now() - t) / K * 1e6;
        t = now();
        for (int k = 0; k < K; ++k) small<<<64, 256>>>(x, y);
        CK(hipDeviceSynchronize());
        const double s = (now() - t) / K * 1e6;
        if (pass) printf("  empty, 1 block: %.2f\n  64 blocks, 128 KB in and out: %.2f\n", e, s);
    }
    return 0;
}
