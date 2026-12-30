// The CPU backend's thread pool on macOS (cudacpu_rt.cpp is Windows', with the same three functions).
//
// A storm's step is several hundred launches of 20-500 microseconds, so what a launch costs besides its work counts:
//   - a worker that has just finished looks for the next launch for SPIN_NS before it goes to sleep;
//   - only as many sleepers are woken as there are chunks for them;
//   - the caller waits for the workers that took part, not for one that has yet to wake up.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

typedef void (*cc_task_fn)(void*, long long, long long, int);

namespace {
constexpr long long SPIN_NS = 5000;

std::mutex g_launch;                 // one launch at a time
std::mutex g_mu;                     // all below that is not atomic
std::condition_variable g_wake, g_done;
int g_nworkers = 0;                  // detached: they live until the process ends
int g_sleeping = 0, g_active = 0;
bool g_open = false;                 // there is a launch a worker may still join
cc_task_fn g_fn = nullptr;
void* g_ctx = nullptr;
long long g_n = 0, g_grain = 1;
std::atomic<long long> g_next{0};
std::atomic<unsigned long long> g_generation{0};
std::atomic<int> g_running{0};       // g_active, for the caller to watch without the lock

long long now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void relax() {
#if defined(__aarch64__)
    __asm__ volatile("isb");         // (about 10 ns; "yield" does nothing on Apple silicon)
#else
    std::this_thread::yield();
#endif
}

void run_chunks(cc_task_fn fn, void* ctx, long long n, long long grain, int worker) {
    for (;;) {
        const long long b = g_next.fetch_add(grain, std::memory_order_relaxed);
        if (b >= n) return;
        fn(ctx, b, b + grain < n ? b + grain : n, worker);
    }
}

void worker_main(int id) {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);       // (else macOS may keep the pool on slow cores)
#endif
    unsigned long long seen = 0;
    for (;;) {
        const long long until = now_ns() + SPIN_NS;
        while (g_generation.load(std::memory_order_acquire) == seen && now_ns() < until)
            for (int k = 0; k < 8; ++k) relax();
        cc_task_fn fn;
        void* ctx;
        long long n, grain;
        {
            std::unique_lock<std::mutex> lk(g_mu);
            if (g_generation.load() == seen) {
                ++g_sleeping;
                g_wake.wait(lk, [&] { return g_generation.load() != seen; });
                --g_sleeping;
            }
            seen = g_generation.load();
            if (!g_open || g_next.load() >= g_n) continue;
            ++g_active;
            g_running.store(g_active);
            fn = g_fn; ctx = g_ctx; n = g_n; grain = g_grain;
        }
        run_chunks(fn, ctx, n, grain, id);
        std::lock_guard<std::mutex> lk(g_mu);
        g_running.store(--g_active);
        if (!g_active) g_done.notify_one();
    }
}
}  // namespace

extern "C" __declspec(dllexport) int cc_rt_init(int nthreads) {
    std::lock_guard<std::mutex> lk(g_launch);
    if (g_nworkers) return g_nworkers + 1;
    if (nthreads < 1) nthreads = 1;
    for (int i = 1; i < nthreads; ++i) std::thread(worker_main, i).detach();
    g_nworkers = nthreads - 1;
    return nthreads;
}

extern "C" __declspec(dllexport) int cc_rt_threads() { return g_nworkers + 1; }

extern "C" __declspec(dllexport) void cc_rt_parallel(long long n, cc_task_fn fn, void* ctx, long long grain) {
    if (n <= 0) return;
    if (grain < 1) grain = 1;
    std::lock_guard<std::mutex> launch(g_launch);
    if (!g_nworkers || n <= grain) {
        fn(ctx, 0, n, 0);
        return;
    }
    int wake;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_fn = fn; g_ctx = ctx; g_n = n; g_grain = grain;
        g_next.store(0);
        g_open = true;
        const long long helpers = (n - 1) / grain, looking = g_nworkers - g_sleeping;
        wake = (int)(helpers > looking ? (helpers - looking < g_sleeping ? helpers - looking : g_sleeping) : 0);
        g_generation.fetch_add(1, std::memory_order_release);
    }
    for (int i = 0; i < wake; ++i) g_wake.notify_one();
    run_chunks(fn, ctx, n, grain, 0);
    const long long until = now_ns() + SPIN_NS;
    while (g_running.load(std::memory_order_acquire) && now_ns() < until) relax();
    std::unique_lock<std::mutex> lk(g_mu);
    g_open = false;
    g_done.wait(lk, [] { return g_active == 0; });
}
