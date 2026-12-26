// Card-to-card test for the WX 9100s: peer access, copy bandwidth, a kernel storing into another card's memory, and
// the round trip of a flag between two spinning kernels, through the other card's memory or through pinned host memory.
// Every wait has a deadline, so a flag that never arrives ends the test with an error instead of hanging a card.
// Build and run (nothing else on the cards): /opt/rocm/bin/hipcc -O2 --offload-arch=gfx900 handoff/tools/p2p.hip -o /tmp/p2p && /tmp/p2p
// Results of 2026-12-25 on the four WX 9100s: HANDOFF.md, "Ideas from ruby-gfx900".
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); exit(1); } } while (0)

constexpr unsigned long long LIMIT = 25ull * 1000 * 1000 * 2;   // wall_clock64 runs at 25 MHz on gfx900: 2 s

// side 0 starts: it posts seq to `out`, then waits for `in` to reach seq; side 1 waits, then posts.
__global__ void pingpong(volatile int* in, int* out, int n, int side, int* err, unsigned long long* ticks) {
    if (threadIdx.x != 0) return;
    const unsigned long long t0 = wall_clock64();
    for (int seq = 1; seq <= n; ++seq) {
        if (side == 0) __hip_atomic_store(out, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const unsigned long long w0 = wall_clock64();
        while (__hip_atomic_load((int*) in, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            if (wall_clock64() - w0 > LIMIT) { atomicAdd(err, 1); *ticks = 0; return; }
        }
        if (side == 1) __hip_atomic_store(out, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    *ticks = wall_clock64() - t0;
}

__global__ void store(int4* dst, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = make_int4((int) i, 1, 2, 3);
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main() {
    int n = 0;
    CK(hipGetDeviceCount(&n));
    printf("%d cards\n", n);
    for (int i = 0; i < n; ++i) {
        char bus[32]; CK(hipDeviceGetPCIBusId(bus, sizeof bus, i));
        printf("  %d = %s\n", i, bus);
    }
    printf("peer access (row can reach column):\n");
    for (int a = 0; a < n; ++a) {
        printf("  %d:", a);
        for (int b = 0; b < n; ++b) { int c = 0; if (a != b) CK(hipDeviceCanAccessPeer(&c, a, b)); printf(" %s", a == b ? "-" : c ? "Y" : "n"); }
        printf("\n");
    }
    for (int a = 0; a < n; ++a) {
        CK(hipSetDevice(a));
        for (int b = 0; b < n; ++b) if (a != b) { int c = 0; CK(hipDeviceCanAccessPeer(&c, a, b)); if (c) { hipError_t e = hipDeviceEnablePeerAccess(b, 0); if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) CK(e); } }
    }

    const size_t BYTES = 256ull << 20;
    std::vector<void*> big(n);
    std::vector<int*> flag(n), err(n);
    std::vector<unsigned long long*> ticks(n);
    for (int i = 0; i < n; ++i) {
        CK(hipSetDevice(i));
        CK(hipMalloc(&big[i], BYTES));
        CK(hipExtMallocWithFlags((void**) &flag[i], 4096, hipDeviceMallocUncached));
        CK(hipMemset(flag[i], 0, 4096));
        CK(hipMalloc(&err[i], 4)); CK(hipMemset(err[i], 0, 4));
        CK(hipMalloc(&ticks[i], 8));
        CK(hipDeviceSynchronize());
    }
    int* host = nullptr;   // one pair of host flags per ordered pair
    CK(hipHostMalloc((void**) &host, 4096 * 2, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));

    printf("\n%-6s %12s %16s %20s %20s\n", "pair", "copy GB/s", "kernel store GB/s", "round trip, peer us", "round trip, host us");
    const int ROUNDS = 20000;
    for (int a = 0; a < n; ++a) for (int b = 0; b < n; ++b) {
        if (a == b) continue;
        int c = 0; CK(hipDeviceCanAccessPeer(&c, a, b));
        // copy a -> b
        CK(hipSetDevice(a));
        CK(hipMemcpyPeer(big[b], b, big[a], a, BYTES)); CK(hipDeviceSynchronize());
        double t = now();
        for (int k = 0; k < 4; ++k) CK(hipMemcpyPeer(big[b], b, big[a], a, BYTES));
        CK(hipDeviceSynchronize());
        const double copy = 4.0 * BYTES / (now() - t) / 1e9;
        double st = 0;
        if (c) {   // a kernel on a storing into b
            store<<<256, 256>>>((int4*) big[b], BYTES / 16); CK(hipDeviceSynchronize());
            t = now();
            for (int k = 0; k < 4; ++k) store<<<256, 256>>>((int4*) big[b], BYTES / 16);
            CK(hipDeviceSynchronize());
            st = 4.0 * BYTES / (now() - t) / 1e9;
        }
        double rt[2] = {0, 0};
        for (int via = 0; via < 2; ++via) {
            if (via == 0 && !c) continue;
            if (a > b) { rt[via] = -1; continue; }   // symmetric: measured once a pair
            int *in_a, *out_a, *in_b, *out_b;
            if (via == 0) { in_a = flag[a]; out_a = flag[b]; in_b = flag[b]; out_b = flag[a]; }   // each spins on its own memory
            else { in_a = host; out_a = host + 1024; in_b = host + 1024; out_b = host; }
            CK(hipSetDevice(a)); CK(hipMemset(flag[a], 0, 4096)); CK(hipDeviceSynchronize());
            CK(hipSetDevice(b)); CK(hipMemset(flag[b], 0, 4096)); CK(hipDeviceSynchronize());
            host[0] = 0; host[1024] = 0;
            CK(hipSetDevice(b)); pingpong<<<1, 64>>>(in_b, out_b, ROUNDS, 1, err[b], ticks[b]);
            CK(hipSetDevice(a)); pingpong<<<1, 64>>>(in_a, out_a, ROUNDS, 0, err[a], ticks[a]);
            CK(hipSetDevice(a)); CK(hipDeviceSynchronize());
            CK(hipSetDevice(b)); CK(hipDeviceSynchronize());
            int e0 = 0, e1 = 0; unsigned long long tk = 0;
            CK(hipMemcpy(&e0, err[a], 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(&e1, err[b], 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(&tk, ticks[a], 8, hipMemcpyDeviceToHost));
            int khz = 0; CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, a));
            rt[via] = (e0 || e1) ? -2 : tk / (khz / 1000.0) / ROUNDS;   // us
        }
        char p[16]; snprintf(p, sizeof p, "%d->%d", a, b);
        auto f = [](double v, char* s) { if (v == -1) snprintf(s, 24, "(above)"); else if (v == -2) snprintf(s, 24, "TIMED OUT"); else if (v == 0) snprintf(s, 24, "-"); else snprintf(s, 24, "%.2f", v); };
        char s0[24], s1[24]; f(rt[0], s0); f(rt[1], s1);
        printf("%-6s %12.2f %16.2f %20s %20s\n", p, copy, st, s0, s1);
    }
    return 0;
}
