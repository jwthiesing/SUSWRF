// The Metal runtime: a pool of shared buffers, launches collected into command buffers, and what the CPU may touch when.
//
// Every launch belongs to a batch (a command buffer), numbered from 1.  A block of the pool remembers the last batch that
// used it and the last one that may have written it.  The CPU may read a block once the batch that wrote it is complete and
// write it once every batch that used it is.  "Guard" also takes the CPU's access rights to a block's pages away while the GPU
// has it: a touch nobody announced faults, the handler waits for the GPU, and the touch then sees the right bytes.
#import <Metal/Metal.h>
#include <sys/mman.h>
#include <signal.h>
#include <unistd.h>
#include <dlfcn.h>
#include <atomic>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <vector>
typedef unsigned long long u64;
static const size_t PAGE = 16384, SLAB = 64u << 20, OWN = 8u << 20;
struct Slab { char* base; size_t size, top; u64 gpu, seen; id<MTLBuffer> buf; int live; };
struct Block { char* region; size_t cls; char* p; size_t size; Slab* slab; u64 used, wrote; int prot; bool live; };
static std::recursive_mutex mx;
#define LOCK std::lock_guard<std::recursive_mutex> lock_(mx)
static id<MTLDevice> dev; static id<MTLCommandQueue> queue;
static id<MTLCommandBuffer> cb; static id<MTLComputeCommandEncoder> enc;
static std::deque<std::pair<u64, id<MTLCommandBuffer>>> flying;      // committed, oldest first
static u64 open_seq = 1; static std::atomic<u64> done_seq{0};
static int nopen = 0, max_open = 64; static double work_open = 0, max_work = 64e6;   // launches and threads in the open batch
static int guard = 0, wait_each = 0; static std::string err, gpu_error;
static std::map<char*, Slab*> slabs;                                 // by base
static std::map<char*, Block*> blocks;                               // by region, live and waiting ones
static std::map<size_t, std::vector<Block*>> idle;                   // by class
static std::vector<Block*> waiting, fenced;                          // freed but in use by the GPU; protected
static size_t used_bytes, idle_bytes, place_n; static double gpu_time; static u64 st[8];     // launches, commits, waits, faults, slabs made
enum { S_LAUNCH, S_COMMIT, S_WAIT, S_FAULT, S_SLAB };
static struct sigaction old_segv, old_bus;

static size_t cls_of(size_t n) {
    if (n <= 128) return 128;
    if (n < PAGE) { size_t c = 128; while (c < n) c *= 2; return c; }
    size_t step = PAGE; while (step * 16 < n) step *= 2;             // eighths: at most 1/8 wasted
    return (n + step - 1) / step * step;
}
static Block* find(const void* a) {                                  // the block an address is in
    auto i = blocks.upper_bound((char*)a); if (i == blocks.begin()) return nullptr; Block* b = (--i)->second;
    return (char*)a < b->region + b->cls ? b : nullptr; }
static void protect(Block* b, int prot) {
    char* lo = (char*)((size_t)b->region & ~(PAGE - 1)); char* hi = (char*)(((size_t)b->region + b->cls + PAGE - 1) & ~(PAGE - 1)); mprotect(lo, hi - lo, prot); }
static size_t waiting_bytes, max_waiting = 256u << 20;                // freed memory the GPU still has: over this, wait for it
static thread_local int gpu_first;                                   // the next allocation's first writer is the GPU: it may have a block the GPU still uses
static void settle() {                                               // what completed batches leave free
    u64 d = done_seq.load();
    if (!fenced.empty()) {
        std::vector<Block*> keep, open;
        for (Block* b : fenced) (b->used <= d ? open : keep).push_back(b);
        for (Block* b : open) { b->prot = 0; protect(b, PROT_READ | PROT_WRITE); }
        fenced.swap(keep);
        for (Block* b : fenced) if (b->prot == 2 && b->wrote <= d) { b->prot = 1; protect(b, PROT_READ); }          // (written; still read by a later launch)
        if (!open.empty()) for (Block* b : fenced) protect(b, b->prot == 2 ? PROT_NONE : PROT_READ);   // (small blocks share pages)
    }
    if (!waiting.empty()) {
        std::vector<Block*> keep;
        for (Block* b : waiting) if (b->used <= d && !b->prot) { idle[b->cls].push_back(b); idle_bytes += b->cls; waiting_bytes -= b->cls; } else keep.push_back(b);
        waiting.swap(keep);
    }
}
static void commit() {
    if (!cb) return;
    @autoreleasepool { [enc endEncoding]; [cb commit]; flying.push_back({open_seq, cb}); enc = nil; cb = nil; }
    open_seq++; nopen = 0; work_open = 0; st[S_COMMIT]++;
}
static void reap(bool wait, u64 upto) {                              // batches up to `upto`, waiting for them or not
    while (!flying.empty() && flying.front().first <= upto) {
        id<MTLCommandBuffer> c = flying.front().second;
        if (wait) [c waitUntilCompleted]; else if (c.status != MTLCommandBufferStatusCompleted && c.status != MTLCommandBufferStatusError) break;
        if (c.error && gpu_error.empty()) gpu_error = c.error.localizedDescription.UTF8String;
        gpu_time += c.GPUEndTime - c.GPUStartTime;
        done_seq = flying.front().first; flying.pop_front();
    }
}
static void wait_for(u64 seq) {
    if (seq <= done_seq.load()) return;
    if (seq >= open_seq) commit();
    st[S_WAIT]++; reap(true, seq); settle(); }
static int (*told)(void*);                                            // guard 2: called by Python right after the touch (Py_AddPendingCall is safe here)
static void tell() { static auto add = (int (*)(int (*)(void*), void*))dlsym(RTLD_DEFAULT, "Py_AddPendingCall"); if (add && told) add(told, nullptr); }
static void on_fault(int sig, siginfo_t* si, void* uc) {
    { LOCK; char* a = (char*)si->si_addr; auto i = slabs.upper_bound(a);
      if (i != slabs.begin() && guard) { Slab* s = (--i)->second; if (a < s->base + s->size) { st[S_FAULT]++; if (guard == 2) tell(); wait_for(open_seq); wait_for(open_seq - 1); settle(); return; } } }
    struct sigaction* o = sig == SIGBUS ? &old_bus : &old_segv;      // not ours: as if we were not here
    if (o->sa_flags & SA_SIGINFO && o->sa_sigaction) o->sa_sigaction(sig, si, uc);
    else if (o->sa_handler != SIG_DFL && o->sa_handler != SIG_IGN) o->sa_handler(sig);
    else signal(sig, SIG_DFL);                                       // the access repeats and ends the process
}
static Slab* new_slab(size_t n) { @autoreleasepool {
    char* p = (char*)mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0); if (p == MAP_FAILED) return nullptr;
    id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:p length:n options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked deallocator:nil];
    if (!b) { munmap(p, n); return nullptr; }
    Slab* s = new Slab{p, n, 0, b.gpuAddress, 0, b, 0}; slabs[p] = s; st[S_SLAB]++; return s; } }
static size_t trim_locked() {                                        // give back slabs nothing lives in
    size_t freed = 0; std::vector<Slab*> gone; for (auto& s : slabs) if (!s.second->live && s.second->seen <= done_seq.load()) gone.push_back(s.second);
    for (Slab* s : gone) {
        bool busy = false; for (Block* b : waiting) busy |= b->slab == s;
        if (busy) continue;
        for (auto& k : idle) { auto& v = k.second; for (size_t i = 0; i < v.size();) if (v[i]->slab == s) { idle_bytes -= v[i]->cls; blocks.erase(v[i]->region); delete v[i]; v[i] = v.back(); v.pop_back(); } else i++; }
        slabs.erase(s->base); s->buf = nil; munmap(s->base, s->size); freed += s->size; delete s; }
    return freed;
}
extern "C" {
const char* mr_error() { LOCK; return err.c_str(); }
int mr_gpu_error(char* out, int n) { LOCK; if (gpu_error.empty()) return 0; strlcpy(out, gpu_error.c_str(), n); gpu_error.clear(); return 1; }
int mr_init() { LOCK; @autoreleasepool { if (dev) return 0; dev = MTLCreateSystemDefaultDevice(); if (!dev) { err = "no Metal device"; return 1; }
    if (![dev supportsFamily:MTLGPUFamilyMetal3]) { err = "this GPU has no Metal 3"; dev = nil; return 1; } queue = [dev newCommandQueue]; return 0; } }
void mr_device(char* name, int n, u64* mem) { strlcpy(name, dev.name.UTF8String, n); *mem = dev.recommendedMaxWorkingSetSize; }
void mr_limits(int launches, double threads) { LOCK; max_open = launches; max_work = threads; }
void mr_wait_each(int on) { wait_each = on; }
void mr_guard(int on) { LOCK; wait_for(open_seq); wait_for(open_seq - 1);
    if (on && !guard) { struct sigaction a = {}; a.sa_sigaction = on_fault; a.sa_flags = SA_SIGINFO; sigaction(SIGSEGV, &a, &old_segv); sigaction(SIGBUS, &a, &old_bus); }
    if (!on && guard) { sigaction(SIGSEGV, &old_segv, nullptr); sigaction(SIGBUS, &old_bus, nullptr); }
    guard = on; }
// ---- memory
void* mr_alloc(size_t n) { LOCK;
    size_t big = n >= (1u << 18) ? 16384 : 0, c = cls_of(guard && n + big < PAGE ? PAGE : n + big); reap(false, ~0ull); settle();     // (guard: no two arrays on one page)
    if (waiting_bytes > max_waiting && idle[c].empty() && !gpu_first) wait_for(open_seq > 1 && !cb ? open_seq - 1 : open_seq);
    if (gpu_first) for (size_t i = waiting.size(); i-- > 0;) if (waiting[i]->cls == c) {      // launches run in order, so its last use comes first; its marks stay
        Block* b = waiting[i]; waiting.erase(waiting.begin() + i); waiting_bytes -= c; b->size = n; b->live = true; b->slab->live++; used_bytes += c; return b->p; }
    auto& v = idle[c]; Block* b;
    if (!v.empty()) { b = v.back(); v.pop_back(); idle_bytes -= c; }
    else {
        Slab* s = nullptr;
        if (c < OWN) { size_t al = c < PAGE ? c : PAGE; for (auto i = slabs.rbegin(); i != slabs.rend(); ++i) { Slab* t = i->second; size_t at = (t->top + al - 1) & ~(al - 1); if (at + c <= t->size && t->size == SLAB) { s = t; s->top = at; break; } } }
        if (!s) s = new_slab(c < OWN ? SLAB : c);
        if (!s) { trim_locked(); s = new_slab(c < OWN ? SLAB : c); }
        if (!s) { err = "out of memory"; return nullptr; }
        b = new Block{s->base + s->top, c, nullptr, 0, s, 0, 0, 0, false}; s->top += c; blocks[b->region] = b;
    }
    // large arrays start on different cache lines, as arhtmodelviewer/cpu/arrays.placed has them
    b->p = b->region + (big ? place_n++ * 2176 % 16384 : 0); b->size = n; b->live = true; b->used = b->wrote = 0; b->slab->live++; used_bytes += c;
    return b->p; }
void mr_gpu_first(int on) { gpu_first = on; }
void mr_free(void* p) { if (!p) return; LOCK; Block* b = find(p); if (!b || !b->live) return;
    b->live = false; b->slab->live--; used_bytes -= b->cls;
    if (b->used > done_seq.load() || b->prot) { waiting.push_back(b); waiting_bytes += b->cls; } else { idle[b->cls].push_back(b); idle_bytes += b->cls; } }
static void* h_malloc(void*, size_t n) { return mr_alloc(n); }
static void* h_calloc(void*, size_t n, size_t k) { void* p = mr_alloc(n * k); if (p) memset(p, 0, n * k); return p; }
static void h_free(void*, void* p, size_t) { mr_free(p); }
static void* h_realloc(void*, void* p, size_t n) { if (!p) return mr_alloc(n); size_t old; { LOCK; Block* b = find(p); if (!b) return nullptr; old = b->size; wait_for(b->used); }
    void* q = mr_alloc(n); if (q) { memcpy(q, p, old < n ? old : n); mr_free(p); } return q; }
// NumPy's allocator interface (NEP 49)
struct Handler { char name[127]; unsigned char version; struct { void* ctx; void* (*m)(void*, size_t); void* (*c)(void*, size_t, size_t); void* (*r)(void*, void*, size_t); void (*f)(void*, void*, size_t); } a; };
static Handler handler = {"metalrt", 1, {nullptr, h_malloc, h_calloc, h_realloc, h_free}};
void* mr_handler() { return &handler; }
size_t mr_trim() { LOCK; reap(false, ~0ull); settle(); return trim_locked(); }
void mr_stats(u64* out) { LOCK; reap(false, ~0ull); settle(); size_t w = 0; for (Block* b : waiting) w += b->cls; for (int i = 0; i < 5; i++) out[i] = st[i]; out[5] = used_bytes; out[6] = idle_bytes; out[7] = w; out[8] = (u64)(gpu_time * 1e6); }
// ---- syncs.  1: it had to wait
// 1: the caller has to look for an error (it waited, or a batch that nobody waited for has failed)
int mr_host(const void* p, int write) { LOCK; if (!gpu_error.empty()) { wait_for(cb ? open_seq : open_seq - 1); return 1; } if (guard) { reap(false, ~0ull); settle(); } Block* b = find(p); if (!b) return 0; u64 s = write ? b->used : b->wrote; if (s <= done_seq.load() && !b->prot) return 0; 
    if (s <= done_seq.load()) { settle(); return 0; } wait_for(s); return 1; }
// whether the CPU would have to wait to read (write) here
int mr_busy(const void* p, int write) { LOCK; Block* b = find(p); if (!b) return 0; u64 s = write ? b->used : b->wrote; if (s <= done_seq.load()) return 0; reap(false, ~0ull); return s > done_seq.load(); }
void mr_on_touch(int (*f)(void*)) { told = f; }
void mr_flush() { LOCK; commit(); }
void mr_sync() { LOCK; wait_for(cb ? open_seq : open_seq - 1); }
int mr_pending() { LOCK; return cb || !flying.empty(); }
int mr_owns(const void* p) { LOCK; Block* b = find(p); return b && b->live; }
// the rest of the block after p (0: not in the pool)
size_t mr_extent(const void* p) { LOCK; Block* b = find(p); return b && b->live && (char*)p >= b->p && (char*)p < b->p + b->size ? b->p + b->size - (char*)p : 0; }
// ---- kernels
void* mr_compile(const char* src, const char* fn, int fast, unsigned* maxthreads, unsigned* width, unsigned* tgmem) { @autoreleasepool {
    MTLCompileOptions* o = [MTLCompileOptions new]; NSError* e = nil; if (@available(macOS 26.0, *)) o.languageVersion = MTLLanguageVersion4_0; else o.languageVersion = MTLLanguageVersion3_2;
    o.mathMode = fast == 2 ? MTLMathModeFast : fast == 1 ? MTLMathModeRelaxed : MTLMathModeSafe;
    o.mathFloatingPointFunctions = fast ? MTLMathFloatingPointFunctionsFast : MTLMathFloatingPointFunctionsPrecise;
    id<MTLLibrary> l = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:o error:&e];
    if (!l) { LOCK; err = e.localizedDescription.UTF8String; return nullptr; }
    id<MTLFunction> f = [l newFunctionWithName:[NSString stringWithUTF8String:fn]]; if (!f) { LOCK; err = "no function"; return nullptr; }
    e = nil; id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
    if (!p) { LOCK; err = std::string("pipeline: ") + e.localizedDescription.UTF8String; return nullptr; }
    *maxthreads = (unsigned)p.maxTotalThreadsPerThreadgroup; *width = (unsigned)p.threadExecutionWidth; *tgmem = (unsigned)p.staticThreadgroupMemoryLength;
    return (void*)CFBridgingRetain(p); } }
struct Ref { unsigned off; unsigned write; };                        // an address inside `args`: where, and whether the kernel may write there
// Puts CPU addresses in args[refs] into the GPU's form, marks their blocks and encodes the launch.  0, or 1 + the index of a
// ref that is not in the pool (nothing was launched or changed), or -1 with mr_error().
// `keep`: refs from this one on are blocks used without an address in args (off is ignored; keepp holds them)
int mr_launch(void* pso, void* args, size_t nargs, const Ref* refs, int nref, void* const* keepp, const unsigned* keepw, int nkeep, const unsigned* threads, const unsigned* tg, size_t shmem) {
    LOCK; @autoreleasepool {
    Block* bs[1024]; if (nref + nkeep > 1024) { err = "too many addresses"; return -1; }
    for (int i = 0; i < nref + nkeep; i++) {
        void* p; if (i < nref) memcpy(&p, (char*)args + refs[i].off, 8); else p = keepp[i - nref];
        bs[i] = p ? find(p) : nullptr; if (p && (!bs[i] || !bs[i]->live)) return i + 1; }
    if (!cb) { reap(false, ~0ull); cb = [queue commandBuffer]; enc = [cb computeCommandEncoder]; if (!enc) { err = "no encoder"; cb = nil; return -1; } }
    for (int i = 0; i < nref + nkeep; i++) { Block* b = bs[i]; if (!b) continue;
        if (b->slab->seen != open_seq) { b->slab->seen = open_seq; [enc useResource:b->slab->buf usage:MTLResourceUsageRead | MTLResourceUsageWrite]; }
        bool w = i < nref ? refs[i].write : keepw[i - nref]; b->used = open_seq; if (w) b->wrote = open_seq;
        if (guard) { int want = w || b->prot == 2 ? 2 : 1; if (want != b->prot) { if (!b->prot) fenced.push_back(b); b->prot = want; protect(b, want == 2 ? PROT_NONE : PROT_READ); } }
        if (i < nref) { u64 p; memcpy(&p, (char*)args + refs[i].off, 8); p = p - (u64)b->slab->base + b->slab->gpu; memcpy((char*)args + refs[i].off, &p, 8); } }
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso];
    if (nargs <= 4096) [enc setBytes:args length:nargs atIndex:0];
    else { id<MTLBuffer> a = [dev newBufferWithBytes:args length:nargs options:MTLResourceStorageModeShared]; [enc setBuffer:a offset:0 atIndex:0]; }   // (the command buffer keeps it)
    if (shmem) [enc setThreadgroupMemoryLength:(shmem + 15) & ~(size_t)15 atIndex:0];
    [enc dispatchThreads:MTLSizeMake(threads[0], threads[1], threads[2]) threadsPerThreadgroup:MTLSizeMake(tg[0], tg[1], tg[2])];
    st[S_LAUNCH]++; nopen++; work_open += (double)threads[0] * threads[1] * threads[2];
    if (nopen >= max_open || work_open >= max_work) commit();
    if (wait_each) wait_for(open_seq - 1);
    return 0; } }
// the GPU's address of a CPU address (0: not in the pool), for tables of addresses
u64 mr_gpu(const void* p) { LOCK; Block* b = find(p); return b && b->live ? (u64)p - (u64)b->slab->base + b->slab->gpu : 0; }
}
