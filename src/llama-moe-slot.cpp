#include "llama-moe-slot.h"

#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-experts.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>


#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#include <fcntl.h>
#include <io.h>
// readv_span() only reads from the first iovec on Windows; define the type so the
// shared code compiles without <sys/uio.h>
struct iovec {
    void * iov_base;
    size_t iov_len;
};
#else
#include <fcntl.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace {

// Parallel pread threads per layer wave.
//
// This path is bandwidth-bound (decode time tracks the total bytes read, not the critical-path
// bytes), so storage concurrency decides whether raising this helps at all. It is a tunable
// rather than a constant so it can be swept without a rebuild: set LLAMA_MOE_IO_THREADS.
//
// Device sweep on iPhone 18 Pro Max (cold reads with F_NOCACHE, random 1008 KiB blocks,
// 1 GiB per group): 1 thread 2.84, 2 -> 3.12, 4 -> 4.29, 8 -> 4.99 GB/s. 8 is the measured
// peak on that device. Other platforms may have a different optimum; the default is kept
// configurable for that reason.
constexpr int kLesIoThreadsDefault = 8;

int les_io_threads() {
    static const int n = []() {
        const char * s = std::getenv("LLAMA_MOE_IO_THREADS");
        const int v = s ? std::atoi(s) : 0;
        return (v > 0 && v <= 64) ? v : kLesIoThreadsDefault;
    }();
    return n;
}

// default on; only an explicit "0" turns the switch off
bool moe_env_on(const char * name, bool default_on) {
    const char * s = std::getenv(name);
    if (!s || !*s) {
        return default_on;
    }
    return s[0] != '0';
}

// Concurrency of the prefill cross-layer speculative prefetch: at most 2 by default, and
// never more than the regular read IO thread count. Only limits this speculative path.
int moe_prefill_prefetch_concurrency() {
    const int io = les_io_threads();
    const char * s = std::getenv("LLAMA_MOE_PREFETCH_CONCURRENCY");
    if (!s || !*s) {
        return std::min(2, io);
    }
    const int v = std::atoi(s);
    if (v <= 0) {
        return std::min(2, io);
    }
    return std::max(1, std::min(v, io));
}

// slot_to_expert sentinel: free slot, may be allocated
constexpr int32_t kSlotFree = -1;
// slot claimed by an asynchronous prefetch (reserved for block 5; main allocation/eviction
// skips it so a worker's in-flight write is never overwritten)
constexpr int32_t kSlotPending = -2;

// One I/O wave per layer. A layer's unique expert set never exceeds n_slots; when the bank is
// larger than 256 the wave loop splits the read into chunks with one join per boundary.
constexpr int kLesIoChunk = 256;

// Persistent I/O thread pool.
//
// Previously every layer created and joined its own threads: 40 layers meant 160 thread
// lifecycles while each read only takes a few tens of ms, so the creation cost landed on the
// critical path. This pool distributes work from an atomic cursor and counts completions.
// Correctness relies on three things:
//   1. submit is serialized by submit_mtx, only one run() is in flight at a time
//   2. the generation counter is bumped on every run and is the workers' wake signal
//   3. the caller waits for cur_left to reach zero before returning, so cur_* is stable
class LesIoPool {
public:
    static LesIoPool & get() {
        static LesIoPool pool;
        return pool;
    }

    // Second, independent pool for the lookahead prefetch worker. It must not share the main
    // pool: the main thread holds a layer mutex while it installs pending experts through
    // get(), and a lookahead helper blocking on that same layer mutex would deadlock it.
    static LesIoPool & get_lookahead() {
        static LesIoPool pool;
        return pool;
    }

    template <typename Fn>
    void run(int n, int n_th, Fn && fn) {
        if (n <= 0) {
            return;
        }
        n_th = std::max(1, std::min(n_th, n));
        if (n_th == 1) {
            for (int i = 0; i < n; ++i) {
                fn(i);
            }
            return;
        }

        std::lock_guard<std::mutex> submit(submit_mtx);

        ensure_workers(n_th - 1);

        const int helpers = std::min(n_th - 1, (int) workers.size());
        using FnT = std::remove_reference_t<Fn>;
        cur_ctx    = (const void *) &fn;
        cur_invoke = &invoke_impl<FnT>;
        cur_n      = n;
        cur_next.store(0, std::memory_order_relaxed);
        cur_left.store(helpers, std::memory_order_relaxed);

        {
            std::lock_guard<std::mutex> lk(go_mtx);
            ++generation;
            cur_active = helpers;
        }
        go_cv.notify_all();

        work();

        while (cur_left.load(std::memory_order_acquire) > 0) {
            std::this_thread::yield();
        }
        cur_ctx    = nullptr;
        cur_invoke = nullptr;
    }

    ~LesIoPool() {
        {
            std::lock_guard<std::mutex> lk(go_mtx);
            stop = true;
            ++generation;
        }
        go_cv.notify_all();
        for (auto & t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

private:
    LesIoPool() = default;
    LesIoPool(const LesIoPool &) = delete;
    LesIoPool & operator=(const LesIoPool &) = delete;

    template <typename Fn>
    static void invoke_impl(const void * ctx, int i) {
        (*static_cast<const std::remove_reference_t<Fn> *>(ctx))(i);
    }

    void ensure_workers(int want) {
        while ((int) workers.size() < want) {
            const int id = (int) workers.size();
            workers.emplace_back([this, id] { worker_loop(id); });
        }
    }

    void work() {
        if (cur_invoke == nullptr) {
            return;
        }
        for (;;) {
            const int i = cur_next.fetch_add(1, std::memory_order_relaxed);
            if (i >= cur_n) {
                return;
            }
            cur_invoke(cur_ctx, i);
        }
    }

    void worker_loop(int id) {
        uint64_t seen = 0;
        for (;;) {
            int active = 0;
            {
                std::unique_lock<std::mutex> lk(go_mtx);
                go_cv.wait(lk, [&] { return stop || generation != seen; });
                if (stop) {
                    return;
                }
                seen   = generation;
                active = cur_active;
            }
            if (id >= active) {
                continue;
            }
            work();
            cur_left.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    std::mutex              submit_mtx;
    std::mutex              go_mtx;
    std::condition_variable go_cv;
    uint64_t                generation = 0;
    bool                    stop       = false;
    int                     cur_active = 0;

    const void * cur_ctx    = nullptr;
    void (*cur_invoke)(const void *, int) = nullptr;
    int              cur_n  = 0;
    std::atomic<int> cur_next{0};
    std::atomic<int> cur_left{0};

    std::vector<std::thread> workers;
};

int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

void moe_log(const char * fmt, ...) {
    char buf[768];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    // print to stderr as well: frontend log callbacks may drop plain LLAMA_LOG_INFO lines
    fprintf(stderr, "[les] %s\n", buf);
    fflush(stderr);
    LLAMA_LOG_INFO("[les] %s\n", buf);
}

// Cross-layer lookahead prefetch (decode only, window mode).
//
// The model graph computes the next MoE layer's top-K expert ids from the current hidden
// state (the next layer's router applied to this layer's normed hidden state) and attaches
// them to this layer's slot-mapping CPU op. After this layer has delivered its own experts
// to the GPU, the worker can continue filling the next layer's decode window.
//
// The worker claims a slot in the target layer's window under that layer's mutex
// (kSlotPending), reads outside the lock, and publishes under the lock. It never waits for
// the main thread to finish a layer. The main path can wait briefly for pending reads.
struct lookahead_expert_prefetch {
    static constexpr int32_t kMaxDepth = 16;

    // returns true when the expert was read and published into the target layer's window
    // (layer, expert, keep: the full prediction set of the target layer, protected from eviction)
    using read_expert_fn = std::function<bool(int, int, const std::vector<int32_t> &)>;

    bool enabled = false;
    int32_t depth = 0;   // predicted ids carried by the graph / reserved slots K
    int32_t read_n = 0;  // how many of the predicted ids to actually read (0 = predict only)
    int32_t n_expert = 0;
    int32_t last_moe_layer = -1;
    // window mode: the worker writes into the target layer's own decode window (the only
    // mode in this build; the shared bank has no separate decode tensors)
    bool window_mode = true;

    read_expert_fn read_fn;

    std::thread th;
    std::mutex mtx;
    std::condition_variable cv_go;
    std::condition_variable cv_done;
    bool quit = false;
    bool job_pending = false;
    bool job_running = false;
    int32_t job_layer = -1;
    int32_t job_n = 0;
    int32_t job_expert[kMaxDepth] = {};
    // the full prediction set of the target layer (including already resident experts); the
    // prefetch worker protects these from eviction when it claims a slot in the window
    std::vector<int32_t> job_keep;
    // one queued job while the worker is busy (first come, first served: a newer prediction
    // for a later layer is dropped while an earlier one is waiting)
    bool queued = false;
    int32_t q_layer = -1;
    int32_t q_n = 0;
    int32_t q_expert[kMaxDepth] = {};
    std::vector<int32_t> q_keep;
    int32_t arm_layer = -1;
    int32_t arm_n = 0;
    const bool adaptive = moe_env_on("LLAMA_MOE_ADAPT_READ", false);
    uint64_t trimmed_busy = 0;
    uint64_t trimmed_idle = 0;

    std::atomic<uint64_t> n_armed{0};
    std::atomic<uint64_t> n_arm_queued{0};     // accepted into the queue behind the running job
    std::atomic<uint64_t> n_arm_skipped{0};    // queue full -> dropped
    std::atomic<uint64_t> n_pred_read{0};      // experts read by the worker
    std::atomic<uint64_t> n_pred_published{0}; // prefetched experts published into a window
    std::atomic<uint64_t> n_pred_cached{0};    // predictions skipped (already in the window)
    std::atomic<uint64_t> n_predict_only{0};   // arm calls with read_n == 0
    std::atomic<uint64_t> n_evict_saved{0};    // main-path evictions that avoided a keep[] expert
    std::atomic<uint64_t> n_evict_forced{0};   // main-path evictions forced to drop a keep[] expert
    std::atomic<uint64_t> n_pred_stale{0};     // prefetch items skipped: target layer already runs
    std::atomic<uint64_t> n_pf_used{0};        // main-path hits on slots that a prefetch published
    std::atomic<uint64_t> n_miss_pred{0};      // main-path reads of experts the prediction covered
    std::atomic<uint64_t> n_miss_unpred{0};    // main-path reads of experts the prediction missed
    std::atomic<uint64_t> n_wait_hit{0};       // main path waited for an in-flight prefetch and got it
    std::atomic<uint64_t> n_wait_timeout{0};   // main path waited for an in-flight prefetch, timed out

    void init(int32_t experts, int32_t last_moe, int32_t want_depth, read_expert_fn fn) {
        n_expert = experts;
        last_moe_layer = last_moe;
        read_fn = std::move(fn);
        depth = std::max(0, std::min(want_depth, kMaxDepth));
        if (depth <= 0) {
            enabled = false;
            moe_log("lookahead-prefetch: off (depth=0)");
            return;
        }
        const char * rs = std::getenv("LLAMA_MOE_PREFETCH_READ");
        read_n = rs ? std::atoi(rs) : depth;
        if (read_n < 0 || read_n > depth) {
            read_n = depth;
        }
        enabled = true;
        th = std::thread([this]() { worker(); });
        moe_log("lookahead-prefetch: on depth=%d read=%d window=on", (int) depth, (int) read_n);
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            quit = true;
        }
        cv_go.notify_all();
        if (th.joinable()) {
            th.join();
        }
        enabled = false;
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mtx);
        arm_layer = -1;
        arm_n = 0;
    }

    void report() const {
        if (adaptive) {
            moe_log("decode-adapt: busy=%llu idle=%llu",
                    (unsigned long long) trimmed_busy, (unsigned long long) trimmed_idle);
        }
        const uint64_t n_ev_saved  = n_evict_saved.load(std::memory_order_relaxed);
        const uint64_t n_ev_forced = n_evict_forced.load(std::memory_order_relaxed);
        const uint64_t n_pred_only = n_predict_only.load(std::memory_order_relaxed);
        if (n_armed.load(std::memory_order_relaxed) == 0 && n_pred_only == 0 &&
            n_ev_saved == 0 && n_ev_forced == 0) {
            return;
        }
        moe_log("lookahead-prefetch: armed=%llu skipped=%llu read=%llu published=%llu cached=%llu predict_only=%llu evict_saved=%llu evict_forced=%llu queued=%llu stale=%llu pf_used=%llu miss_pred=%llu miss_unpred=%llu wait_hit=%llu wait_to=%llu",
                (unsigned long long) n_armed.load(std::memory_order_relaxed),
                (unsigned long long) n_arm_skipped.load(std::memory_order_relaxed),
                (unsigned long long) n_pred_read.load(std::memory_order_relaxed),
                (unsigned long long) n_pred_published.load(std::memory_order_relaxed),
                (unsigned long long) n_pred_cached.load(std::memory_order_relaxed),
                (unsigned long long) n_predict_only.load(std::memory_order_relaxed),
                (unsigned long long) n_evict_saved.load(std::memory_order_relaxed),
                (unsigned long long) n_evict_forced.load(std::memory_order_relaxed),
                (unsigned long long) n_arm_queued.load(std::memory_order_relaxed),
                (unsigned long long) n_pred_stale.load(std::memory_order_relaxed),
                (unsigned long long) n_pf_used.load(std::memory_order_relaxed),
                (unsigned long long) n_miss_pred.load(std::memory_order_relaxed),
                (unsigned long long) n_miss_unpred.load(std::memory_order_relaxed),
                (unsigned long long) n_wait_hit.load(std::memory_order_relaxed),
                (unsigned long long) n_wait_timeout.load(std::memory_order_relaxed));
    }

    void arm(int32_t layer_next, const std::vector<int32_t> & candidates,
             const std::vector<int32_t> & keep, const float * scores) {
        if (!enabled || layer_next < 0 || layer_next > last_moe_layer || candidates.empty()) {
            return;
        }
        if (read_n <= 0) {
            n_predict_only.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        // build the deduplicated candidate list outside the lock
        int32_t list[kMaxDepth];
        int32_t n = 0;
        {
            std::vector<uint8_t> seen((size_t) n_expert, 0);
            for (int32_t e : candidates) {
                if (n >= read_n) {
                    break;
                }
                if (e < 0 || e >= n_expert || seen[(size_t) e]) {
                    continue;
                }
                seen[(size_t) e] = 1;
                list[n++] = e;
            }
        }
        if (n <= 0) {
            return;
        }
        std::lock_guard<std::mutex> lk(mtx);
        if (adaptive && n > 2 && !queued) {
            // Preserve the first two candidates. Be more selective if this job must wait.
            const bool busy = job_pending || job_running;
            const float threshold = busy ? 0.05f : -0.10f;
            int32_t take = 2;
            for (int32_t i = 2; i < n; ++i) {
                if (scores[i] >= threshold) {
                    list[take++] = list[i];
                }
            }
            (busy ? trimmed_busy : trimmed_idle) += n - take;
            n = take;
        }
        if (job_pending || job_running) {
            if (!queued) {
                // keep one queued job so a busy worker does not drop this prediction
                q_layer = layer_next;
                q_n = n;
                for (int k = 0; k < kMaxDepth; ++k) {
                    q_expert[k] = k < n ? list[k] : -1;
                }
                q_keep = keep;
                queued = true;
                n_arm_queued.fetch_add(1, std::memory_order_relaxed);
            } else {
                n_arm_skipped.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
        job_layer = layer_next;
        job_n = n;
        for (int k = 0; k < kMaxDepth; ++k) {
            job_expert[k] = k < n ? list[k] : -1;
        }
        job_keep = keep;
        job_pending = true;
        n_armed.fetch_add(1, std::memory_order_relaxed);
        cv_go.notify_one();
    }

    void worker() {
        for (;;) {
            int32_t layer = -1;
            int32_t n = 0;
            int32_t ex[kMaxDepth];
            std::vector<int32_t> keep;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_go.wait(lk, [this]() { return quit || job_pending || queued; });
                if (quit) {
                    return;
                }
                if (!job_pending && queued) {
                    job_layer = q_layer;
                    job_n = q_n;
                    memcpy(job_expert, q_expert, sizeof(job_expert));
                    job_keep = std::move(q_keep);
                    q_keep.clear();
                    queued = false;
                    job_pending = true;
                }
                job_pending = false;
                job_running = true;
                layer = job_layer;
                n = job_n;
                memcpy(ex, job_expert, sizeof(ex));
                keep = job_keep;
            }
            const int n_th = std::max(1, std::min(les_io_threads(), n));
            auto read_at = [&](int k) {
                if (k < 0 || k >= n || ex[k] < 0) {
                    return;
                }
                try {
                    if (read_fn(layer, ex[k], keep)) {
                        n_pred_read.fetch_add(1, std::memory_order_relaxed);
                        n_pred_published.fetch_add(1, std::memory_order_relaxed);
                    }
                } catch (...) {
                    // install_prefetch_into_window already released its claimed slot;
                    // drop this expert and keep prefetching the rest of the batch
                    ex[k] = -1;
                }
            };
            // The lookahead worker has its own persistent pool (get_lookahead): it must not
            // run inside the main pool, whose tasks can block on a layer mutex that the main
            // thread holds while it waits for the pool.
            LesIoPool::get_lookahead().run(n, n_th, [&](int k) { read_at(k); });
            {
                std::lock_guard<std::mutex> lk(mtx);
                arm_layer = layer;
                arm_n = n;
                job_running = false;
            }
            cv_done.notify_all();
        }
    }
};

} // namespace

class llama_moe_slot_runtime::impl {
public:
    struct binding {
        ggml_tensor * tensor = nullptr;
        const llama_moe_experts_entry * entry = nullptr;
    };

    struct map_userdata {
        llama_moe_slot_runtime * runtime = nullptr;
        int layer = -1;
    };

    struct pending_install {
        int32_t expert = -1;
        int32_t slot = -1;
        // >= 0: reuse this expert's decode window slot by memcpy instead of reading the file
        int32_t window_slot = -1;
    };

    struct install_timing {
        int n = 0;
        int n_win = 0;      // experts copied from the decode window instead of read
        int n_th = 0;
        int64_t wall_ns = 0;
        int64_t pread_sum_ns = 0;
        int64_t pread_max_ns = 0;
        int64_t wincopy_sum_ns = 0;
        size_t wincopy_bytes = 0;
        size_t bytes = 0;
    };

    struct ubatch_acc {
        int n_tokens = 0;
        int n_layers = 0;
        int unique_sum = 0;
        int miss_sum = 0;
        int win_sum = 0;
        int n_th = 0;
        int64_t wall_ns = 0;
        int64_t pread_sum_ns = 0;
        size_t bytes = 0;
    };

    struct io_stats {
        std::atomic<uint64_t> n_miss{0};
        std::atomic<uint64_t> n_bytes{0};
        std::atomic<int64_t>  pread_ns{0};
    };

    // The layer mutex protects the timestamps and counters. Print only after the worker stops.
    struct decode_profile {
        struct stamp {
            int target_step = 0;
            int64_t ready_ns = 0;
        };
        std::vector<stamp> slots;
        int steps = 0;
        int misses = 0;
        int one = 0;
        int deferred = 0;
        int waits = 0;
        int published = 0;
        int immediate = 0;
        int later = 0;
        int64_t elapsed_ns = 0;
        int64_t install_ns = 0;
        int64_t single_ns = 0;
        int64_t wait_ns = 0;
        int64_t ready_ns = 0;
        int64_t later_ns = 0;

        void consume(int32_t slot) {
            const auto & s = slots[(size_t) slot];
            if (s.target_step == steps) {
                ++immediate;
                ready_ns += now_ns() - s.ready_ns;
            } else {
                ++later;
                later_ns += now_ns() - s.ready_ns;
            }
        }

        void report(size_t layer) const {
            moe_log("decode-profile: layer=%zu steps=%d misses=%d one=%d deferred=%d waits=%d published=%d immediate=%d later=%d "
                    "elapsed_ns=%lld install_ns=%lld single_ns=%lld wait_ns=%lld ready_ns=%lld later_ns=%lld",
                    layer, steps, misses, one, deferred, waits, published, immediate, later,
                    (long long) elapsed_ns, (long long) install_ns, (long long) single_ns,
                    (long long) wait_ns, (long long) ready_ns, (long long) later_ns);
        }
    };

    const bool profile_decode = moe_env_on("LLAMA_MOE_PROFILE_DECODE", false);
    const bool split_single = moe_env_on("LLAMA_MOE_SPLIT_SINGLE", false);
    uint64_t split_reads = 0;

    struct layer_state {
        decode_profile profile;
        std::vector<int32_t> candidates;
        float scores[lookahead_expert_prefetch::kMaxDepth] = {};
        bool enabled = false;
        bool pack_ok = false;
        int32_t window_start = 0; // start slot of this layer's decode window (always 0: each layer has its own `.dec` view)
        int32_t window_width = 0; // total width in slots = c_layer + prefetch staging K
        size_t pack_base = 0;
        size_t pack_bytes = 0;
        size_t pack_stride = 0;
        std::string pack_path;
        std::vector<binding> bindings;
        // bindings sorted by file offset (the order the families are packed in)
        std::vector<size_t> pack_order;
        // decode-phase bindings (the `.dec` views sized c_layer + K)
        bool dec_pack_ok = false;
        size_t dec_pack_base = 0;
        size_t dec_pack_stride = 0;
        size_t dec_pack_bytes = 0;
        std::string dec_pack_path;
        std::vector<binding> dec_bindings;
        std::vector<size_t> dec_pack_order;
        std::vector<int32_t> slot_to_expert;
        std::vector<int32_t> expert_to_slot;
        // slot of an expert whose lookahead prefetch read is in flight (kSlotPending), -1
        // otherwise; lets the main path wait for the read instead of reading it again
        std::vector<int32_t> expert_pending_slot;
        std::condition_variable pend_cv;
        std::vector<uint64_t> slot_age;
        // 1 = this window slot holds a prefill writeback (kept across the prefill->decode switch)
        std::vector<uint8_t> promoted;
        // 1 = this window slot was filled by the lookahead prefetch worker (diagnostic)
        std::vector<uint8_t> prefetched;
        // prefill bindings and decode window bindings pack the families in the same order,
        // so a slot can be memcpy'd family-by-family between the two views
        bool same_window_pack = false;
        // ranked experts of the last prefill layer for this layer (tie-break / fallback for
        // the cross-layer prefill prefetch), and the row count that produced them
        std::vector<int32_t> ranked_experts;
        int32_t previous_prefill_rows = 0;
        uint64_t age = 0;
        std::mutex mutex;
    };

    const llama_model & model;
    const int32_t n_expert;
    const int32_t n_slots;
    std::vector<layer_state> layers;
    std::vector<map_userdata> userdata;

    bool shared_bank = false;
    int n_enabled = 0;
    int n_pack_ok = 0;
    int first_moe_layer = -1;
    int last_moe_layer = -1;

    // total I/O accounting (main path), see readv_span
    std::atomic<uint64_t> io_bytes_all{0};
    std::atomic<uint64_t> io_calls_all{0};
    std::atomic<int64_t>  process_ns{0};
    std::atomic<int64_t>  readids_ns{0};
    std::atomic<int64_t>  install_ns{0};
    std::atomic<int64_t>  writeids_ns{0};
    io_stats stats;

    // page cache policy: last requested F_NOCACHE state (see nocache_mode)
    std::atomic<bool> want_nocache{false};

    // per-layer decode window (0 = disabled: shared bank with clear-per-layer)
    int32_t decode_window = 0;
    // largest ubatch width served by the window (used by both window_mode and moe_decode_phase)
    int32_t window_max_rows = 1;
    // prefetch staging slots per layer (K); every `.dec` tensor is c_layer + K slots wide
    int32_t prefetch_slots = 0;
    // unified LRU: prefetch and the main path share the whole window (c + K); `=0`
    // (LLAMA_MOE_PREFETCH_UNIFIED=0) partitions it instead: the main path uses [0, c) and
    // prefetch uses the tail K slots (A/B switch only)
    bool prefetch_unified = true;
    // per model-layer window width c_layer + K
    std::vector<int32_t> layer_width;

    // prefill bank layout: pf_k = n_slots / n_expert (shared whole bank when pf_k < 2)
    int32_t pf_k = 1;
    // prefill cross-layer prefetch (block 12): requires the shared prefill bank and a decode
    // window (pf_k >= 2 is the per-layer sub-segment layout, which is not supported here)
    bool prefill_pf = false;
    std::atomic<bool> stop_prefill{false};
    std::future<void> prefill_reads;
    std::vector<pending_install> prefill_batch;
    int32_t prefill_target = -1;

    // prefill-resident writeback (block 13): experts per layer copied into the decode window
    int32_t promote_budget = 0;
    bool promote_src_any = false;
    std::atomic<uint64_t> promote_moved{0};
    std::atomic<uint64_t> promote_bytes{0};
    std::atomic<uint64_t> wincopy_ns{0};
    std::atomic<uint64_t> wincopy_bytes{0};
    uint64_t pf_unique = 0;
    uint64_t pf_disk = 0;
    uint64_t pf_win = 0;
    bool was_window = false;

    // Layer zero has no incoming lookahead. During decode it can use the idle
    // prefill bank, indexed by expert id. Its ordinary window remains separate.
    std::vector<uint8_t> bank_resident;
    uint64_t bank_hits = 0;
    uint64_t bank_loads = 0;

    // next-layer lookahead prediction / prefetch (decode only)
    lookahead_expert_prefetch lookahead;
    ggml_tensor * lookahead_pending = nullptr;
    // layer the main path is currently processing (lets the prefetch worker skip stale
    // targets whose layer already ran)
    std::atomic<int32_t> active_layer{-1};
    // reusable per-call scratch (process() runs on one thread at a time) to avoid per-layer
    // heap allocations on the decode hot path
    std::vector<int32_t> scratch_experts;
    std::vector<int32_t> scratch_slots;
    std::vector<int32_t> scratch_request_index;
    std::vector<int32_t> scratch_pred;
    std::vector<size_t> scratch_deferred;
    std::vector<uint8_t> scratch_keep;
    std::vector<pending_install> scratch_pending;
    // per-layer predicted expert ids (handed over by the previous layer's CPU op); used by
    // the eviction protection of the target layer
    std::vector<std::vector<int32_t>> predicted;
    std::mutex pred_mtx;

    uint64_t n_prefill_ubatch = 0;
    uint64_t n_decode_step = 0;
    ubatch_acc cur;

    struct moe_file {
#ifdef _WIN32
        // both handles are opened with FILE_FLAG_OVERLAPPED: positional reads do not share a
        // file pointer, so the reader pool threads need no lock around a seek+read pair.
        // buffered: page cache (used for decode when the phase policy allows it)
        HANDLE buffered = INVALID_HANDLE_VALUE;
        // direct: FILE_FLAG_NO_BUFFERING overlap (used for prefill streaming to keep the page
        // cache clean); offset, size and buffer must be aligned to direct_align
        HANDLE direct = INVALID_HANDLE_VALUE;
        size_t direct_align = 0;
#else
        int handle = -1;
#endif
    };
    std::unordered_map<std::string, moe_file> fds;
    std::mutex fd_mutex;

    explicit impl(const llama_model & model) :
        model(model),
        n_expert((int32_t) model.hparams.n_expert),
        n_slots(model.moe_slot_bank_size()),
        layers(model.layers.size()),
        userdata(model.layers.size()),
        predicted(model.layers.size()) {
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto & state = layers[il];
            const auto & layer = model.layers[il];

            bind(state, n_slots, layer.ffn_gate_up_exps);
            bind(state, n_slots, layer.ffn_gate_exps);
            bind(state, n_slots, layer.ffn_up_exps);
            bind(state, n_slots, layer.ffn_down_exps);

            if (state.bindings.empty()) {
                continue;
            }
            if (!layer.ffn_down_exps ||
                (!layer.ffn_gate_up_exps && (!layer.ffn_gate_exps || !layer.ffn_up_exps))) {
                throw std::runtime_error(format("incomplete MoE slot bindings for layer %zu", il));
            }

            state.enabled = true;
            finalize_pack(state);
            state.slot_to_expert.assign((size_t) std::max(n_slots, 1), kSlotFree);
            state.expert_to_slot.assign((size_t) n_expert, kSlotFree);
            state.expert_pending_slot.assign((size_t) n_expert, -1);
            state.slot_age.assign((size_t) std::max(n_slots, 1), 0);
            state.promoted.assign((size_t) std::max(n_slots, 1), 0);
            state.prefetched.assign((size_t) std::max(n_slots, 1), 0);
            userdata[il] = { nullptr, (int) il };
            n_enabled++;
            if (first_moe_layer < 0) {
                first_moe_layer = (int) il;
            }
            last_moe_layer = (int) il;
            if (state.pack_ok) {
                n_pack_ok++;
            }
            for (const auto & b : state.bindings) {
                if (b.tensor && b.tensor->view_src) {
                    shared_bank = true;
                    break;
                }
            }
        }
        if (n_enabled == 0) {
            throw std::runtime_error("MoE slot runtime: model has no routed expert layers");
        }
        if (!shared_bank) {
            throw std::runtime_error("MoE slot runtime: routed expert tensors are not shared views");
        }
        if (n_pack_ok != n_enabled) {
            throw std::runtime_error(
                "MoE experts layer is not packed; preadv loading requires gate/up/down contiguous per expert");
        }
        // Experts loading preadv's the packed expert span straight into its slot, which requires
        // CPU-addressable slot tensors. Do not guess and do not fall back to an upload path:
        // private Metal buffers (non-unified memory) expose data as a virtual address that is
        // not writable from the CPU.
        for (const auto & layer : layers) {
            for (const auto & b : layer.bindings) {
                if (!b.tensor->buffer || !ggml_backend_buffer_is_host_addressable(b.tensor->buffer)) {
                    throw std::runtime_error(format(
                        "MoE slot tensor '%s' is not CPU-addressable; preadv loading requires host-visible slots",
                        ggml_get_name(b.tensor)));
                }
            }
        }

        size_t stride0 = 0;
        for (const auto & layer : layers) {
            if (layer.enabled && layer.pack_bytes > 0) {
                stride0 = layer.pack_bytes;
                break;
            }
        }
        moe_log("init pack=%s pack_layers=%d/%d bank=%d shared=%s experts=%d io_threads=%d stride0=%zu preadv=on",
                n_pack_ok == n_enabled && n_enabled > 0 ? "on" : "off",
                n_pack_ok, n_enabled, (int) n_slots, shared_bank ? "on" : "off",
                (int) n_expert, les_io_threads(), stride0);
#ifdef F_NOCACHE
        moe_log("experts page cache policy: %s",
                nocache_mode() < 0 ? "auto (prefill bypass, decode page cache)" :
                (nocache_mode() == 0 ? "page cache" : "bypass (F_NOCACHE=1)"));
#else
#ifdef _WIN32
        moe_log("experts page cache policy: %s (overlapped reads)",
                win_direct_env() < 0 ? "auto (prefill direct I/O, decode page cache)" :
                (win_direct_env() != 0 ? "bypass (direct I/O, FILE_FLAG_NO_BUFFERING)" : "page cache (buffered)"));
#else
        moe_log("experts page cache policy: page cache (F_NOCACHE is not available on this platform)");
#endif
#endif
        resolve_decode_window();
        if (profile_decode) {
            for (auto & st : layers) {
                st.profile.slots.resize(st.slot_to_expert.size());
            }
        }

        // Lookahead prefetch writes into each target layer's decode window, so it requires
        // the per-layer window. The depth is the same K the model sized every `.dec` tensor
        // with; with the window off there is nowhere to stage a prefetch.
        if (decode_window > 0 && prefetch_slots > 0) {
            lookahead.init(n_expert, last_moe_layer, prefetch_slots,
                    [this](int layer, int expert, const std::vector<int32_t> & keep) {
                        return install_prefetch_into_window(layer, expert, keep);
                    });
        } else {
            moe_log("lookahead-prefetch: off (%s)", decode_window <= 0
                    ? "decode window disabled"
                    : "K=0 (LLAMA_MOE_LOOKAHEAD_PREFETCH=0)");
        }

        // prefill bank layout: shared whole-bank prefill views when pf_k < 2; the
        // per-layer sub-segment layout (pf_k >= 2) is not supported in this build
        pf_k = (n_expert > 0 && n_slots > 0) ? (int) (n_slots / n_expert) : 1;
        if (pf_k < 1) {
            pf_k = 1;
        }
        prefill_pf = shared_bank && decode_window > 0 && pf_k < 2 && lookahead.enabled && lookahead.read_n > 0;
        if (lookahead.enabled) {
            moe_log("lookahead-split: read=%d predict=%d prefill_conc=%d prefill_prefetch=%s io_threads=%d",
                    (int) lookahead.read_n,
                    moe_env_on("LLAMA_MOE_PREFETCH_PREDICT", true) ? 1 : 0,
                    moe_prefill_prefetch_concurrency(),
                    prefill_pf ? "on" : "off",
                    les_io_threads());
        }

        // prefill-resident writeback (block 13): copy up to N experts per layer from the
        // just-installed prefill slots into the layer's decode window (pure memcpy, no disk).
        // Only enabled when the window tensors and the prefill views are disjoint in memory;
        // otherwise keeping the mapping across the prefill->decode switch would read stale
        // bytes silently.
        {
            promote_budget = model.moe_prefill_resident();
            promote_src_any = windows_disjoint_from_bank();
            if (model.arch == LLM_ARCH_QWEN35MOE && first_moe_layer == 0 && decode_window > 0 &&
                    n_slots == n_expert && layers[0].window_width < n_expert && promote_src_any &&
                    layers[0].same_window_pack && moe_env_on("LLAMA_MOE_BANK_L0", true)) {
                bank_resident.assign((size_t) n_expert, 0);
            }
            if (promote_budget > 0 && !promote_src_any) {
                moe_log("prefill-resident: off (decode window tensors overlap the prefill bank)");
                promote_budget = 0;
            }
            if (promote_budget > 0) {
                int32_t usable_min = 0;
                for (size_t il = 0; il < layers.size(); ++il) {
                    if (!layers[il].enabled || layer_width[il] <= 0) {
                        continue;
                    }
                    const int32_t usable = layer_width[il] - (prefetch_unified ? 0 : prefetch_slots);
                    if (usable > 0 && (usable_min == 0 || usable < usable_min)) {
                        usable_min = usable;
                    }
                }
                if (usable_min <= 0) {
                    usable_min = decode_window;
                }
                promote_budget = std::min(promote_budget, usable_min);
                size_t bytes_per_layer = 0;
                for (const auto & st : layers) {
                    if (st.enabled && st.pack_bytes > 0) {
                        bytes_per_layer = st.pack_bytes;
                        break;
                    }
                }
                const float mib = (float) ((double) promote_budget * (double) model.moe_experts_layer_count() *
                                           (double) bytes_per_layer / 1024.0 / 1024.0);
                moe_log("prefill-resident: on up to %d experts/layer written back to the decode window "
                        "(%.0f MiB memcpy per frame)",
                        (int) promote_budget, (double) mib);
            }
        }
    }

    ~impl() {
        stop_prefill.store(true, std::memory_order_relaxed);
        if (prefill_reads.valid()) {
            try {
                prefill_reads.get();
            } catch (...) {
            }
        }
        lookahead.stop();
        if (cur.n_layers > 0) {
            flush_ubatch();
        }
        lookahead.report();
        if (split_single) {
            moe_log("decode-split: reads=%llu", (unsigned long long) split_reads);
        }
        if (profile_decode) {
            for (size_t i = 0; i < layers.size(); ++i) {
                if (layers[i].profile.steps > 0) {
                    layers[i].profile.report(i);
                }
            }
        }
        if (!bank_resident.empty()) {
            moe_log("decode-bank-l0: hits=%llu loads=%llu", (unsigned long long) bank_hits, (unsigned long long) bank_loads);
        }
        if (promote_budget > 0 && promote_moved.load(std::memory_order_relaxed) > 0) {
            moe_log("prefill-resident: moved=%llu bytes=%.1fMiB",
                    (unsigned long long) promote_moved.load(std::memory_order_relaxed),
                    (double) promote_bytes.load(std::memory_order_relaxed) / 1024.0 / 1024.0);
        }
        if (pf_unique > 0) {
            moe_log("prefill-from-decode-window: unique=%llu disk=%llu wincopy=%llu (%.1f%%)",
                    (unsigned long long) pf_unique, (unsigned long long) pf_disk,
                    (unsigned long long) pf_win,
                    pf_unique ? 100.0 * (double) pf_win / (double) pf_unique : 0.0);
        }
        log_io("final");
        for (const auto & item : fds) {
#ifdef _WIN32
            if (item.second.buffered != INVALID_HANDLE_VALUE) {
                CloseHandle(item.second.buffered);
            }
            if (item.second.direct != INVALID_HANDLE_VALUE) {
                CloseHandle(item.second.direct);
            }
#else
            close(item.second.handle);
#endif
        }
    }

    void bind(layer_state & state, int32_t expect_slots, ggml_tensor * tensor,
              std::vector<binding> * out = nullptr) {
        if (!tensor) {
            return;
        }
        const auto * entry = model.moe_experts_entry(ggml_get_name(tensor));
        if (!entry) {
            throw std::runtime_error(format("missing experts entry for tensor '%s'", ggml_get_name(tensor)));
        }
        const int32_t slots = expect_slots > 0 ? expect_slots : (int32_t) tensor->ne[2];
        if (tensor->ne[2] != slots ||
            ggml_nbytes(tensor) != entry->bytes_per_expert * (size_t) slots) {
            throw std::runtime_error(format(
                "invalid virtual slot tensor '%s': ne2=%lld expected=%d nbytes=%zu expected=%zu",
                ggml_get_name(tensor), (long long) tensor->ne[2], (int) slots,
                ggml_nbytes(tensor), entry->bytes_per_expert * (size_t) slots));
        }
        if (out == nullptr) {
            out = &state.bindings;
        }
        out->push_back({ tensor, entry });
    }

    static void finalize_pack_impl(const std::vector<binding> & bindings,
                                   std::vector<size_t> & order,
                                   bool & ok, size_t & pack_base, size_t & pack_stride,
                                   size_t & pack_bytes, std::string & pack_path) {
        ok = false;
        if (bindings.empty()) {
            return;
        }
        const std::string & path = bindings[0].entry->path;
        const size_t stride = bindings[0].entry->expert_stride;
        if (stride == 0) {
            return;
        }
        size_t min_off = (size_t) -1;
        size_t max_end = 0;
        for (const auto & b : bindings) {
            if (b.entry->path != path || b.entry->expert_stride != stride) {
                return;
            }
            min_off = std::min(min_off, b.entry->offset);
            max_end = std::max(max_end, b.entry->offset + b.entry->bytes_per_expert);
        }
        if (min_off == (size_t) -1 || max_end <= min_off || (max_end - min_off) > stride) {
            return;
        }
        for (const auto & b : bindings) {
            if (b.entry->offset < min_off) {
                return;
            }
            if ((b.entry->offset - min_off) + b.entry->bytes_per_expert > stride) {
                return;
            }
        }
        ok = true;
        pack_base = min_off;
        pack_stride = stride;
        pack_path = path;
        pack_bytes = stride;

        order.resize(bindings.size());
        for (size_t i = 0; i < bindings.size(); ++i) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return bindings[a].entry->offset < bindings[b].entry->offset;
        });
    }

    static void finalize_pack(layer_state & state) {
        finalize_pack_impl(state.bindings, state.pack_order, state.pack_ok,
                           state.pack_base, state.pack_stride, state.pack_bytes, state.pack_path);
    }

    static void finalize_dec_pack(layer_state & state) {
        finalize_pack_impl(state.dec_bindings, state.dec_pack_order, state.dec_pack_ok,
                           state.dec_pack_base, state.dec_pack_stride, state.dec_pack_bytes, state.dec_pack_path);
    }

    // True when the prefill view ranges and the decode window ranges share no byte.
    // Keeping the window mapping across the prefill -> decode switch (prefill-resident
    // writeback) is only safe if prefill never writes into the window range.
    bool windows_disjoint_from_bank() const {
        struct range { uintptr_t lo, hi; };
        std::vector<range> bank;
        std::vector<range> win;
        auto add = [](std::vector<range> & v, const binding & b, int32_t slots) {
            if (!b.tensor || !b.tensor->data || !b.entry || b.entry->bytes_per_expert == 0 || slots <= 0) {
                return;
            }
            const uintptr_t lo = (uintptr_t) b.tensor->data;
            v.push_back({ lo, lo + (uintptr_t) b.entry->bytes_per_expert * (uintptr_t) slots });
        };
        for (const auto & st : layers) {
            if (!st.enabled) {
                continue;
            }
            for (const auto & b : st.bindings) {
                add(bank, b, n_slots);
            }
            for (const auto & b : st.dec_bindings) {
                add(win, b, st.window_width);
            }
        }
        for (const auto & a : bank) {
            for (const auto & b : win) {
                if (a.lo < b.hi && b.lo < a.hi) {
                    return false;
                }
            }
        }
        return true;
    }

    // Keep kSlotPending: an async prefetch worker has claimed that slot and is writing it.
    // `keep_promoted` is only for the prefill -> decode switch: re-register the slots that
    // this frame's prefill wrote back into the decode window (pure integer work). Those
    // slots were never touched by prefill (prefill uses the shared prefill views, decode
    // uses the `.dec` views, verified disjoint at init), so dropping the mapping would just
    // make the next step read them from the file again.
    static void clear_layer_cache(layer_state & st, bool keep_promoted = false) {
        std::vector<std::pair<int32_t, int32_t>> keep;
        if (keep_promoted) {
            for (size_t slot = 0; slot < st.slot_to_expert.size(); ++slot) {
                const int32_t resident = st.slot_to_expert[slot];
                if (resident >= 0 && slot < st.promoted.size() && st.promoted[slot]) {
                    keep.emplace_back(resident, (int32_t) slot);
                }
            }
        }
        for (auto & e : st.slot_to_expert) {
            if (e != kSlotPending) {
                e = kSlotFree;
            }
        }
        std::fill(st.prefetched.begin(), st.prefetched.end(), 0);
        std::fill(st.expert_to_slot.begin(), st.expert_to_slot.end(), kSlotFree);
        for (const auto & p : keep) {
            st.slot_to_expert[(size_t) p.second] = p.first;
            st.expert_to_slot[(size_t) p.first]  = p.second;
        }
    }

    // Resolve the decode window geometry from the model (single source of truth) and bind
    // the per-layer `.dec` tensors. Binding failure logs loudly and falls back to the shared
    // bank (the correct path) instead of silently pretending the window is active.
    void resolve_decode_window() {
        const int32_t want = model.moe_decode_window();
        if (want < 1) {
            moe_log("decode-cache: off (--moe-decode-window / LLAMA_MOE_DECODE_WINDOW not set)");
            return;
        }
        if (!shared_bank) {
            moe_log("decode-cache: off (per-layer window requires the shared slot bank layout)");
            return;
        }
        decode_window = want;
        prefetch_slots = model.moe_prefetch_slots();
        {
            // Default unified LRU: prefetch and the cache share the whole window (c + K).
            // LLAMA_MOE_PREFETCH_UNIFIED=0 falls back to the partitioned layout (A/B only).
            const char * u = std::getenv("LLAMA_MOE_PREFETCH_UNIFIED");
            prefetch_unified = !(u && *u && *u == '0');
            moe_log("decode-cache: %s (window %d slots/layer, K=%d)",
                    prefetch_unified ? "prefetch and cache share one LRU window" : "prefetch/cache partitioned",
                    (int) (decode_window + prefetch_slots), (int) prefetch_slots);
        }
        {
            const std::vector<int32_t> per_layer_c = model.moe_layer_windows();
            layer_width.assign(layers.size(), 0);
            std::string dist;
            size_t moe_index = 0;
            for (size_t il = 0; il < layers.size(); ++il) {
                auto & st = layers[il];
                if (!st.enabled) {
                    continue;
                }
                // widths are indexed by routed-layer ordinal; runtime state is indexed by
                // model layer and also contains dense layers
                const int32_t c_il = moe_index < per_layer_c.size() ? per_layer_c[moe_index] : decode_window;
                const int32_t w = c_il + prefetch_slots;
                st.window_start = 0;
                st.window_width = w;
                layer_width[il] = w;
                // per-layer state is sized by the prefill bank; a window wider than the bank
                // would index past it
                if ((size_t) w > st.slot_to_expert.size()) {
                    st.slot_to_expert.resize((size_t) w, kSlotFree);
                    st.slot_age.resize((size_t) w, 0);
                    st.promoted.resize((size_t) w, 0);
                }
                if (moe_index < 6) {
                    dist += format("%zu:%d ", moe_index, (int) w);
                }
                ++moe_index;
            }
            moe_log("decode-cache: per-layer widths %s (first MoE layers %s)",
                    std::getenv("LLAMA_MOE_LAYER_WINDOWS") ? "on" : "off (uniform)", dist.c_str());
        }
        {
            const char * rows_env = std::getenv("LLAMA_MOE_WINDOW_MAX_ROWS");
            const int32_t rows_want = std::max(1, rows_env && *rows_env ? std::atoi(rows_env) : 1);
            int32_t cache_min = 0;
            for (size_t il = 0; il < layer_width.size() && il < layers.size(); ++il) {
                if (!layers[il].enabled || layer_width[il] <= 0) {
                    continue;
                }
                // partitioned mode keeps the tail K slots away from the main path; the
                // worst-case union must fit in the part the main path can allocate
                const int32_t usable = layer_width[il] - (prefetch_unified ? 0 : prefetch_slots);
                if (usable > 0 && (cache_min == 0 || usable < cache_min)) {
                    cache_min = usable;
                }
            }
            if (cache_min <= 0) {
                cache_min = decode_window;
            }
            const int32_t n_used = (int32_t) model.hparams.n_expert_used();
            int32_t rows = rows_want;
            while (rows > 1 && cache_min < std::min(rows * n_used, n_expert)) {
                rows--;
            }
            window_max_rows = rows;
            if (rows != rows_want) {
                moe_log("decode-cache: narrowest window %d slots cannot hold %d rows worst-case union (%d), "
                        "window max rows clamped %d -> %d",
                        (int) cache_min, (int) rows_want,
                        (int) std::min(rows_want * n_used, n_expert), (int) rows_want, (int) rows);
            }
            moe_log("decode-cache: window covers batch width 1..%d%s", (int) window_max_rows,
                    window_max_rows > 1 ? " (speculative small batches use the window too)" : " (single-token decode only)");
        }

        if (decode_window > 0) {
            int n_dec = 0;
            int n_dec_pack_ok = 0;
            std::string fail;
            for (size_t il = 0; il < model.layers.size() && fail.empty(); ++il) {
                auto & state = layers[il];
                if (!state.enabled) {
                    continue;
                }
                const auto & layer = model.layers[il];
                const std::pair<ggml_tensor *, const char *> fam[4] = {
                    { layer.ffn_gate_up_exps_dec, "gate_up" },
                    { layer.ffn_gate_exps_dec,    "gate"    },
                    { layer.ffn_up_exps_dec,      "up"      },
                    { layer.ffn_down_exps_dec,    "down"    },
                };
                for (int k = 0; k < 4 && fail.empty(); ++k) {
                    if (!fam[k].first) {
                        continue;
                    }
                    try {
                        const int32_t expect = layer_width[il] > 0 ? layer_width[il] : decode_window + prefetch_slots;
                        bind(state, expect, fam[k].first, &state.dec_bindings);
                    } catch (const std::exception & e) {
                        ggml_tensor * t = fam[k].first;
                        fail = format("layer %zu family %s: name=%s ne2=%lld nbytes=%zu win=%d :: %s",
                                      il, fam[k].second, ggml_get_name(t),
                                      (long long) t->ne[2], ggml_nbytes(t),
                                      (int) decode_window, e.what());
                    }
                }
                if (fail.empty() && state.dec_bindings.empty()) {
                    fail = format("layer %zu has no decode tensors", il);
                }
                if (fail.empty()) {
                    finalize_dec_pack(state);
                    if (!state.dec_pack_ok) {
                        fail = format("layer %zu decode bindings are not packed consistently", il);
                    }
                }
                if (fail.empty()) {
                    for (const auto & b : state.dec_bindings) {
                        if (!b.tensor->buffer || !ggml_backend_buffer_is_host_addressable(b.tensor->buffer)) {
                            fail = format("layer %zu decode tensor '%s' is not CPU-addressable",
                                          il, ggml_get_name(b.tensor));
                            break;
                        }
                    }
                }
                if (fail.empty()) {
                    // prefill and decode views can be memcpy'd family-by-family only when
                    // both pack the families in the same order
                    state.same_window_pack = state.pack_ok && state.dec_pack_ok &&
                            state.pack_order.size() == state.dec_pack_order.size();
                    for (size_t k = 0; state.same_window_pack && k < state.pack_order.size(); ++k) {
                        const auto & pf = state.bindings[state.pack_order[k]];
                        const auto & dc = state.dec_bindings[state.dec_pack_order[k]];
                        if (pf.entry->tensor_family != dc.entry->tensor_family) {
                            state.same_window_pack = false;
                        }
                    }
                    n_dec++;
                    n_dec_pack_ok += state.dec_pack_ok;
                }
            }
            if (!fail.empty()) {
                moe_log("decode-cache: binding failed, falling back to shared bank (window off). reason: %s",
                        fail.c_str());
                moe_log("decode-cache: expected width %d = decode_window %d + prefetch %d; "
                        "if tensor ne2 differs, LLAMA_MOE_DECODE_WINDOW / LLAMA_MOE_LOOKAHEAD_PREFETCH[_DEPTH] "
                        "differed between model load and runtime",
                        (int) (decode_window + prefetch_slots), (int) decode_window, (int) prefetch_slots);
                for (auto & st : layers) {
                    st.dec_bindings.clear();
                    st.dec_pack_order.clear();
                    st.dec_pack_ok = false;
                }
                decode_window = 0;
                prefetch_slots = 0;
                window_max_rows = 1;
            } else {
                moe_log("decode-cache: %d layers bound decode tensors (base cache %d + prefetch %d slots, pack %d/%d)",
                        n_dec, (int) decode_window, (int) prefetch_slots, n_dec_pack_ok, n_dec);
            }
        }

        if (decode_window > 0) {
            const int32_t n_moe_layers = model.moe_experts_layer_count();
            const size_t total = (size_t) decode_window * (size_t) n_moe_layers;
            size_t bytes_per_layer = 0;
            for (const auto & st : layers) {
                if (st.enabled && st.pack_bytes > 0) {
                    bytes_per_layer = st.pack_bytes;
                    break;
                }
            }
            moe_log("decode-cache: on cache=%d + prefetch=%d slots/layer (%s) x %d layers = %zu slots (%.0f MiB, "
                    "separate from the %d-slot prefill bank)",
                    (int) decode_window, (int) prefetch_slots,
                    prefetch_unified ? "unified LRU" : "partitioned",
                    (int) n_moe_layers, total,
                    (double) total * (double) bytes_per_layer / 1024.0 / 1024.0, (int) n_slots);
        }
    }

    // Claim a slot in the target layer's decode window for an asynchronous prefetch.
    // The caller must hold st.mutex. The slot is marked kSlotPending until the read finishes;
    // main-path allocation/eviction skips pending slots so an in-flight write is never
    // overwritten. A speculative read may only evict an unprotected resident: an entry in
    // `keep` (the target layer's prediction set, which the main path is about to need) is
    // skipped. Returns -1 when the expert is already in the window, there is no room, or
    // every evictable slot is protected.
    int32_t claim_slot_in_window(layer_state & st, int32_t expert,
                                 const std::vector<int32_t> & keep) {
        if (decode_window <= 0 || expert < 0 || expert >= n_expert) {
            return -1;
        }
        if (st.expert_to_slot[(size_t) expert] >= 0) {
            return -1; // already in the window: the read would be wasted
        }
        const int32_t w_il = st.window_width > 0 ? st.window_width : (decode_window + prefetch_slots);
        const int32_t lo = st.window_start;
        const int32_t hi = st.window_start + w_il;
        // partitioned mode: prefetch only uses the tail K staging slots so it never evicts
        // an entry of the cache region [lo, lo + c_il); unified mode: the whole window
        const int32_t from = prefetch_unified ? lo : lo + std::max<int32_t>(1, w_il - prefetch_slots);
        int32_t slot = -1;
        for (int32_t cand = from; cand < hi; ++cand) {
            if (st.slot_to_expert[(size_t) cand] == kSlotFree) {
                slot = cand;
                break;
            }
        }
        if (slot < 0) {
            uint64_t oldest = UINT64_MAX;
            for (int32_t cand = from; cand < hi; ++cand) {
                const int32_t resident = st.slot_to_expert[(size_t) cand];
                if (resident == kSlotPending) {
                    continue;
                }
                if (resident >= 0 &&
                    std::find(keep.begin(), keep.end(), resident) != keep.end()) {
                    continue; // predicted for this layer: protect from speculative eviction
                }
                // prefill writeback slots are meant to save the next frame a read; a
                // speculative prefetch must not evict them
                if (resident >= 0 && (size_t) cand < st.promoted.size() && st.promoted[(size_t) cand]) {
                    continue;
                }
                if (st.slot_age[(size_t) cand] < oldest) {
                    oldest = st.slot_age[(size_t) cand];
                    slot = cand;
                }
            }
        }
        if (slot < 0) {
            return -1;
        }
        const int32_t evicted = st.slot_to_expert[(size_t) slot];
        if (evicted >= 0) {
            st.expert_to_slot[(size_t) evicted] = kSlotFree;
        }
        st.slot_to_expert[(size_t) slot] = kSlotPending;
        st.expert_pending_slot[(size_t) expert] = slot;
        if ((size_t) slot < st.promoted.size()) {
            st.promoted[(size_t) slot] = 0; // no longer a prefill writeback
        }
        if ((size_t) slot < st.prefetched.size()) {
            st.prefetched[(size_t) slot] = 0;
        }
        return slot;
    }

    // Publish a finished prefetch. The caller must hold st.mutex. Returns false when the main
    // path already installed the same expert in the meantime (the data is dropped and the
    // claimed slot released).
    bool publish_slot_in_window(layer_state & st, int32_t expert, int32_t slot) {
        st.expert_pending_slot[(size_t) expert] = -1;
        st.pend_cv.notify_all();
        if (st.expert_to_slot[(size_t) expert] >= 0) {
            st.slot_to_expert[(size_t) slot] = kSlotFree;
            return false;
        }
        st.slot_to_expert[(size_t) slot] = expert;
        st.expert_to_slot[(size_t) expert] = slot;
        st.slot_age[(size_t) slot] = ++st.age;
        if ((size_t) slot < st.prefetched.size()) {
            st.prefetched[(size_t) slot] = 1;
        }
        return true;
    }

    // Run one prefetch job item: claim a slot in the target layer's window (protecting the
    // target's prediction set `keep`), read into the `.dec` tensor outside the layer lock,
    // then publish. On a failed read the claimed slot is released (never left kSlotPending
    // forever) before the error propagates.
    bool install_prefetch_into_window(int layer, int32_t expert, const std::vector<int32_t> & keep) {
        if (layer < 0 || layer >= (int) layers.size() || decode_window <= 0 || prefetch_slots <= 0) {
            return false;
        }
        auto & st = layers[(size_t) layer];
        if (!st.enabled || expert < 0 || expert >= n_expert) {
            return false;
        }
        // Yield to a main-path install that is reading right now (bounded wait, 0.5 ms) so the
        // critical-path reads go first on the SSD. On by default; LLAMA_MOE_IO_PRIORITY=0
        // disables the switch for A/B.
        static const bool io_priority = [] {
            const char * e = std::getenv("LLAMA_MOE_IO_PRIORITY");
            return !(e && e[0] == '0');
        }();
        if (io_priority && main_io_active.load(std::memory_order_relaxed) > 0) {
            const int64_t t_start = now_ns();
            while (main_io_active.load(std::memory_order_relaxed) > 0 &&
                   now_ns() - t_start < 500000) {
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
        }
        int32_t slot = -1;
        {
            std::lock_guard<std::mutex> lock(st.mutex);
            // The main thread can select slots for this layer while we wait for the lock.
            if (layer <= active_layer.load(std::memory_order_relaxed)) {
                lookahead.n_pred_stale.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            slot = claim_slot_in_window(st, expert, keep);
            if (profile_decode && slot >= 0) {
                st.profile.slots[(size_t) slot].target_step = st.profile.steps + 1;
            }
        }
        if (slot < 0) {
            return false;
        }
        try {
            read_expert_directv(st, expert, slot, /*window_mode=*/true);
        } catch (...) {
            std::lock_guard<std::mutex> lock(st.mutex);
            st.expert_pending_slot[(size_t) expert] = -1;
            st.pend_cv.notify_all();
            if (st.slot_to_expert[(size_t) slot] == kSlotPending) {
                st.slot_to_expert[(size_t) slot] = kSlotFree;
            }
            throw;
        }
        std::lock_guard<std::mutex> lock(st.mutex);
        const bool published = publish_slot_in_window(st, expert, slot);
        if (published && profile_decode) {
            ++st.profile.published;
            st.profile.slots[(size_t) slot].ready_ns = now_ns();
        }
        return published;
    }

    // Hand the next layer's predicted experts to the lookahead machinery (decode only).
    // Called from the layer-(target-1) CPU op: process() for a MoE layer, or the
    // prediction-only op of a leading dense layer (map_custom_lookahead_only).
    void arm_lookahead(int32_t target, const std::vector<int32_t> & pred) {
        if (target < 0 || (size_t) target >= layers.size() || !layers[(size_t) target].enabled) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(pred_mtx);
            predicted[(size_t) target] = pred;
        }
        // Drop predictions that are already resident in the target layer's window: they need
        // no read, and leaving them in the batch only makes the worker run longer (arm drops
        // a new job while the previous one is still running).
        std::vector<int32_t> need_read;
        need_read.reserve(pred.size());
        float scores[lookahead_expert_prefetch::kMaxDepth] = {};
        {
            auto & tgt = layers[(size_t) target];
            std::lock_guard<std::mutex> lk(tgt.mutex);
            for (int32_t e : pred) {
                if (e >= 0 && e < n_expert && tgt.expert_to_slot[(size_t) e] < 0 &&
                        tgt.expert_pending_slot[(size_t) e] < 0) {
                    need_read.push_back(e);
                }
            }
            if (lookahead.adaptive) {
                tgt.candidates = need_read;
                std::copy_n(tgt.scores, lookahead_expert_prefetch::kMaxDepth, scores);
            }
        }
        lookahead.n_pred_cached.fetch_add(pred.size() - need_read.size(), std::memory_order_relaxed);
        if (!need_read.empty()) {
            // Cached predictions need no read, but the worker still needs the full set for
            // eviction protection when it claims a slot in the target window.
            lookahead.arm(target, need_read, pred, scores);
        }
    }

    // LLAMA_MOE_F_NOCACHE: whether experts reads bypass the page cache.
    //   unset / "auto" -> on for prefill (large sequential working set), off for decode
    //   "0"            -> never bypass
    //   "1"            -> always bypass
    // F_NOCACHE only exists on macOS/iOS; on other platforms this is a no-op and the
    // effective mode is logged as page cache.
    static int nocache_mode() {
        static const int m = [] {
#ifdef F_NOCACHE
            const char * e = std::getenv("LLAMA_MOE_F_NOCACHE");
            if (!e || !*e) {
                return -1;
            }
            if (std::strcmp(e, "0") == 0) {
                return 0;
            }
            return std::strcmp(e, "auto") == 0 ? -1 : 1;
#else
            return 0;
#endif
        }();
        return m;
    }

    bool experts_nocache_desired() const {
        const int m = nocache_mode();
        return m < 0 ? want_nocache.load(std::memory_order_relaxed) : m != 0;
    }

    void apply_experts_nocache(bool on) {
#ifdef F_NOCACHE
#ifndef _WIN32
        {
            std::lock_guard<std::mutex> lock(fd_mutex);
            for (const auto & kv : fds) {
                if (fcntl(kv.second.handle, F_NOCACHE, on ? 1 : 0) != 0) {
                    moe_log("F_NOCACHE toggle failed: %s", std::strerror(errno));
                }
            }
        }
        static bool logged[2] = { false, false };
        if (!logged[on ? 0 : 1]) {
            logged[on ? 0 : 1] = true;
            moe_log("experts read: %s page cache (%s phase)",
                    on ? "bypass" : "use", on ? "prefill" : "decode");
        }
#else
        (void) on;
#endif
#else
        (void) on;
#endif
    }

#ifdef _WIN32
    // Phase policy for the packed expert file on Windows, mirroring the macOS F_NOCACHE
    // auto policy:
    //   LLAMA_MOE_DIRECT_IO unset / "auto" -> direct I/O for prefill, page cache for decode
    //   "1"                                -> direct I/O (FILE_FLAG_NO_BUFFERING) always
    //   "0"                                -> buffered overlapped reads always
    // LLAMA_MOE_F_NOCACHE (the macOS switch) is honoured as a fallback when
    // LLAMA_MOE_DIRECT_IO is not set. Direct I/O reads land in a sector-aligned staging
    // buffer before being copied into the slot tensors; buffered reads go straight into the
    // slot tensors through the page cache.
    static int win_direct_env() {
        static const int m = [] {
            const char * e = std::getenv("LLAMA_MOE_DIRECT_IO");
            if (!e || !*e) {
                e = std::getenv("LLAMA_MOE_F_NOCACHE");
            }
            if (!e || !*e || std::strcmp(e, "auto") == 0) {
                return -1;
            }
            return std::strcmp(e, "0") == 0 ? 0 : 1;
        }();
        return m;
    }
#endif

    moe_file fd_for(const std::string & path) {
        std::lock_guard<std::mutex> lock(fd_mutex);
        const auto found = fds.find(path);
        if (found != fds.end()) {
            return found->second;
        }
        moe_file file;
#ifdef _WIN32
        // UTF-8 -> UTF-16 and CreateFileW with FILE_FLAG_OVERLAPPED: every read passes its
        // offset in OVERLAPPED, so the reader pool threads never share a file pointer and
        // do not need a global I/O lock.
        const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (wlen <= 0) {
            throw std::runtime_error(format("failed to convert MoE experts path '%s' to UTF-16", path.c_str()));
        }
        std::wstring wpath((size_t) wlen, L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wpath[0], wlen);
        auto open_handle = [&](DWORD extra_flags) {
            return CreateFileW(wpath.c_str(), GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED | extra_flags, nullptr);
        };
        file.buffered = open_handle(0);
        if (file.buffered == INVALID_HANDLE_VALUE) {
            throw std::runtime_error(format("failed to open MoE experts file '%s': win32 error %lu",
                    path.c_str(), (unsigned long) GetLastError()));
        }
        file.direct = INVALID_HANDLE_VALUE;
        file.direct_align = 0;
        if (win_direct_env() != 0) {
            file.direct = open_handle(FILE_FLAG_NO_BUFFERING);
            if (file.direct == INVALID_HANDLE_VALUE) {
                moe_log("direct I/O open failed for '%s' (win32 error %lu); falling back to buffered overlapped reads",
                        path.c_str(), (unsigned long) GetLastError());
            } else {
                // 4096 satisfies any volume sector size <= 4 KiB; refine with the storage geometry
                // when the system reports it (as llama-mmap.cpp does for its direct I/O handle)
                size_t align = 4096;
#if defined(NTDDI_VERSION) && defined(NTDDI_WIN8) && (NTDDI_VERSION >= NTDDI_WIN8)
                FILE_STORAGE_INFO info{};
                if (GetFileInformationByHandleEx(file.direct, FileStorageInfo, &info, (DWORD) sizeof(info))) {
                    const size_t sectors[] = {
                        (size_t) info.LogicalBytesPerSector,
                        (size_t) info.PhysicalBytesPerSectorForAtomicity,
                        (size_t) info.PhysicalBytesPerSectorForPerformance,
                        (size_t) info.FileSystemEffectivePhysicalBytesPerSectorForAtomicity,
                    };
                    size_t a = 1;
                    for (size_t s : sectors) {
                        if (s > a) {
                            a = s;
                        }
                    }
                    if (a > 1 && (a & (a - 1)) == 0 && a <= (1u << 20)) {
                        align = a;
                    }
                }
#endif
                file.direct_align = align;
            }
        }
#else
        file.handle = open(path.c_str(), O_RDONLY | O_CLOEXEC);
#ifdef F_NOCACHE
        if (experts_nocache_desired() && fcntl(file.handle, F_NOCACHE, 1) != 0) {
            moe_log("F_NOCACHE set failed: %s", std::strerror(errno));
        }
#endif
        if (file.handle < 0) {
            throw std::runtime_error(format("failed to open MoE experts file '%s': %s", path.c_str(), std::strerror(errno)));
        }
#endif
        fds.emplace(path, file);
        return file;
    }

#ifdef _WIN32
    // one overlapped read at a file offset; the handle is opened with FILE_FLAG_OVERLAPPED.
    // Returns the number of bytes read (short only at EOF for buffered reads; the direct path
    // treats a short read as an error).
    static size_t win_read_at(HANDLE h, uint64_t file_offs, void * dst, size_t len, size_t report_offset) {
        // one reusable auto-reset event per reader thread: every call waits for its own
        // operation before returning, so the event is never shared between two in-flight reads
        struct thread_event {
            HANDLE h = nullptr;
            ~thread_event() {
                if (h != nullptr) {
                    CloseHandle(h);
                }
            }
        };
        static thread_local thread_event ev;
        if (ev.h == nullptr) {
            ev.h = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            if (ev.h == nullptr) {
                throw std::runtime_error(format("failed to create MoE I/O event (win32 error %lu)",
                        (unsigned long) GetLastError()));
            }
        }
        OVERLAPPED ov = {};
        ov.Offset     = (DWORD) file_offs;
        ov.OffsetHigh = (DWORD) (file_offs >> 32);
        ov.hEvent     = ev.h;
        DWORD n = 0;
        BOOL ok = ReadFile(h, dst, (DWORD) len, nullptr, &ov);
        DWORD err = ok ? 0 : GetLastError();
        if (ok || err == ERROR_IO_PENDING) {
            ok = GetOverlappedResult(h, &ov, &n, TRUE);
            err = ok ? 0 : GetLastError();
        }
        if (!ok) {
            throw std::runtime_error(format(
                "failed to read MoE experts at offset %zu (win32 error %lu)",
                report_offset, (unsigned long) err));
        }
        return (size_t) n;
    }

    // Unbuffered read: FILE_FLAG_NO_BUFFERING requires sector-aligned file offset, transfer
    // size and destination buffer, while the expert spans and slot tensors are only 32-byte
    // aligned. Read the aligned superset into a per-thread aligned staging buffer in one call,
    // then copy each iovec segment into its slot.
    static void readv_span_direct(HANDLE h, size_t align, size_t offset, const struct iovec * iov, int niov) {
        size_t total = 0;
        for (int i = 0; i < niov; ++i) {
            total += iov[i].iov_len;
        }
        const size_t a_start = offset & ~(align - 1);
        const size_t a_end   = (offset + total + align - 1) & ~(align - 1);
        const size_t a_len   = a_end - a_start;
        struct aligned_stage {
            uint8_t * ptr = nullptr;
            size_t cap = 0;
            ~aligned_stage() {
                if (ptr) {
                    _aligned_free(ptr);
                }
            }
        };
        static thread_local aligned_stage stage;
        if (a_len > stage.cap) {
            _aligned_free(stage.ptr);
            stage.ptr = (uint8_t *) _aligned_malloc(a_len, align);
            stage.cap = stage.ptr ? a_len : 0;
            if (!stage.ptr) {
                throw std::runtime_error("failed to allocate aligned MoE I/O staging buffer");
            }
        }
        size_t done = 0;
        while (done < a_len) {
            const size_t chunk = std::min<size_t>(a_len - done, (size_t) 0x40000000u);
            const size_t got = win_read_at(h, (uint64_t) (a_start + done), stage.ptr + done, chunk, offset);
            if (got != chunk) {
                throw std::runtime_error(format(
                    "failed to read MoE experts at offset %zu: short direct read (%zu of %zu bytes)",
                    offset, got, chunk));
            }
            done += chunk;
        }
        size_t pos = offset - a_start;
        for (int i = 0; i < niov; ++i) {
            std::memcpy(iov[i].iov_base, stage.ptr + pos, iov[i].iov_len);
            pos += iov[i].iov_len;
        }
    }
#endif

    // read one contiguous file span into several disjoint buffers, adjusting the iovecs on partial reads
    void readv_span(const moe_file & file, size_t offset, struct iovec * iov, int niov, bool want_direct = false) {
        size_t total = 0;
        for (int i = 0; i < niov; ++i) {
            total += iov[i].iov_len;
        }
        io_bytes_all.fetch_add(total, std::memory_order_relaxed);
        io_calls_all.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
        if (want_direct && file.direct_align > 0) {
            readv_span_direct(file.direct, file.direct_align, offset, iov, niov);
            return;
        }
#endif
        size_t done = 0;
        while (done < total) {
            struct iovec cur[8];
            int cn = 0;
            size_t skip = done;
            for (int i = 0; i < niov; ++i) {
                if (skip >= iov[i].iov_len) {
                    skip -= iov[i].iov_len;
                    continue;
                }
                cur[cn].iov_base = (uint8_t *) iov[i].iov_base + skip;
                cur[cn].iov_len  = iov[i].iov_len - skip;
                skip = 0;
                cn++;
            }
            int64_t result = 0;
#ifdef _WIN32
            // OVERLAPPED ReadFile with an explicit offset on a FILE_FLAG_OVERLAPPED handle:
            // concurrent reader threads can have multiple reads in flight without a shared
            // file pointer (replaces the old _lseeki64 + _read under a global mutex).
            result = (int64_t) win_read_at(file.buffered, (uint64_t) (offset + done), cur[0].iov_base, cur[0].iov_len, offset + done);
#else
            result = preadv(file.handle, cur, cn, (off_t) (offset + done));
#endif
            if (result < 0 && errno == EINTR) {
                continue;
            }
            if (result <= 0) {
                throw std::runtime_error(format(
                    "failed to read MoE experts at offset %zu", offset + done));
            }
            done += (size_t) result;
        }
    }

    // Read packed families straight into the slot, normally with one preadv.
    int64_t read_expert_directv(const layer_state & state, int32_t expert, int32_t slot,
                                bool window_mode = false, bool split = false) {
        // decode reads go into the layer's own `.dec` window tensor; prefill reads go into the
        // shared prefill view. Both tensor set and file geometry switch together.
        const std::vector<binding> & bindings = window_mode ? state.dec_bindings   : state.bindings;
        const std::vector<size_t>  & order    = window_mode ? state.dec_pack_order : state.pack_order;
        const std::string          & path     = window_mode ? state.dec_pack_path  : state.pack_path;
        const size_t base   = window_mode ? state.dec_pack_base   : state.pack_base;
        const size_t stride = window_mode ? state.dec_pack_stride : state.pack_stride;

        struct iovec iov[8];
        const int n = (int) order.size();
        if (n <= 0 || n > 8) {
            throw std::runtime_error("invalid MoE packed family count for preadv");
        }
        size_t nbytes = 0;
        for (int i = 0; i < n; ++i) {
            const binding & b = bindings[order[(size_t) i]];
            iov[i].iov_base = (uint8_t *) b.tensor->data + (size_t) slot * b.entry->bytes_per_expert;
            iov[i].iov_len  = b.entry->bytes_per_expert;
            nbytes += b.entry->bytes_per_expert;
        }
        const moe_file fd = fd_for(path);
        const size_t offset = base + (size_t) expert * stride;

        const int64_t t0 = now_ns();
#ifdef _WIN32
        // auto: prefill streams through direct I/O, decode reads through the page cache
        const int dirmode = win_direct_env();
        const bool want_direct = dirmode != 0 && (dirmode > 0 || !window_mode);
#else
        const bool want_direct = false;
#endif
        // Only the caller of a single-item decode wave may submit to the main pool here.
        // All families must finish writing their own tensor before we expose the slot.
        if (split && n > 1 && les_io_threads() > 1) {
            size_t offsets[8] = { offset };
            for (int i = 1; i < n; ++i) {
                offsets[i] = offsets[i - 1] + iov[i - 1].iov_len;
            }
            std::exception_ptr errors[8];
            LesIoPool::get().run(n, les_io_threads(), [&](int i) {
                try {
                    readv_span(fd, offsets[i], &iov[i], 1, want_direct);
                } catch (...) {
                    errors[i] = std::current_exception();
                }
            });
            for (int i = 0; i < n; ++i) {
                if (errors[i]) {
                    std::rethrow_exception(errors[i]);
                }
            }
            ++split_reads;
        } else {
            readv_span(fd, offset, iov, n, want_direct);
        }
        const int64_t dt = now_ns() - t0;
        stats.pread_ns.fetch_add(dt, std::memory_order_relaxed);
        stats.n_bytes.fetch_add(nbytes, std::memory_order_relaxed);
        stats.n_miss.fetch_add(1, std::memory_order_relaxed);
        return dt;
    }

    static const uint8_t * host_data(const ggml_tensor * tensor) {
        if (!tensor || !tensor->data || (tensor->buffer && !ggml_backend_buffer_is_host(tensor->buffer))) {
            return nullptr;
        }
        return (const uint8_t *) tensor->data;
    }

    void read_i32_ids(const ggml_tensor * tensor, std::vector<int32_t> & ids) const {
        const int64_t n_ids = tensor->ne[0];
        const int64_t n_tokens = tensor->ne[1];
        const size_t row_bytes = (size_t) n_ids * sizeof(int32_t);
        ids.resize((size_t) (n_ids * n_tokens));
        if (const uint8_t * src = host_data(tensor)) {
            for (int64_t token = 0; token < n_tokens; ++token) {
                memcpy(ids.data() + token * n_ids, src + (size_t) token * tensor->nb[1], row_bytes);
            }
            return;
        }
        for (int64_t token = 0; token < n_tokens; ++token) {
            ggml_backend_tensor_get(
                tensor,
                ids.data() + token * n_ids,
                (size_t) token * tensor->nb[1],
                row_bytes);
        }
    }

    void write_i32_ids(ggml_tensor * tensor, const std::vector<int32_t> & ids) const {
        const int64_t n_ids = tensor->ne[0];
        const int64_t n_tokens = tensor->ne[1];
        const size_t row_bytes = (size_t) n_ids * sizeof(int32_t);
        if (ids.size() != (size_t) (n_ids * n_tokens)) {
            throw std::runtime_error("MoE slot id count does not match tensor shape");
        }
        if (uint8_t * dst = const_cast<uint8_t *>(host_data(tensor))) {
            for (int64_t token = 0; token < n_tokens; ++token) {
                memcpy(dst + (size_t) token * tensor->nb[1], ids.data() + token * n_ids, row_bytes);
            }
            return;
        }
        for (int64_t token = 0; token < n_tokens; ++token) {
            ggml_backend_tensor_set(
                tensor,
                ids.data() + token * n_ids,
                (size_t) token * tensor->nb[1],
                row_bytes);
        }
    }

    // Copy one family-by-family expert slot between the prefill bindings and the decode
    // window bindings. Both views pack the families in the same order (same_window_pack).
    size_t copy_slot_to_window(const layer_state & st, int32_t dst_slot, int32_t src_slot) const {
        size_t bytes = 0;
        const size_t n = std::min(st.bindings.size(), st.dec_bindings.size());
        for (size_t k = 0; k < n; ++k) {
            const binding & s = st.bindings[k];
            const binding & d = st.dec_bindings[k];
            const size_t nb = d.entry->bytes_per_expert;
            std::memcpy((uint8_t *) d.tensor->data + (size_t) dst_slot * nb,
                        (const uint8_t *) s.tensor->data + (size_t) src_slot * nb, nb);
            bytes += nb;
        }
        return bytes;
    }

    size_t copy_window_to_slot(const layer_state & st, int32_t dst_slot, int32_t src_slot) const {
        size_t bytes = 0;
        const size_t n = std::min(st.bindings.size(), st.dec_bindings.size());
        for (size_t k = 0; k < n; ++k) {
            const binding & d = st.bindings[k];
            const binding & s = st.dec_bindings[k];
            const size_t nb = d.entry->bytes_per_expert;
            std::memcpy((uint8_t *) d.tensor->data + (size_t) dst_slot * nb,
                        (const uint8_t *) s.tensor->data + (size_t) src_slot * nb, nb);
            bytes += nb;
        }
        return bytes;
    }

    install_timing install_packed_wave(layer_state & state, std::vector<pending_install> & pending,
                                       int readers, bool window_mode, const std::atomic<bool> * stop = nullptr) {
        install_timing t;
        const int n = (int) pending.size();
        if (n <= 0) {
            return t;
        }

        // Single-item fast path (the common decode case): run the read on the calling thread
        // instead of handing it to the I/O pool (no worker wakeup, no per-call scratch vectors).
        if (!stop && n == 1) {
            const auto & item = pending[0];
            t.n_th = 1;
            const int64_t wall0 = now_ns();
            if (item.window_slot >= 0) {
                const int64_t tw0 = now_ns();
                t.wincopy_bytes = copy_window_to_slot(state, item.slot, item.window_slot);
                t.wincopy_sum_ns = now_ns() - tw0;
                t.n = 1;
                t.n_win = 1;
            } else {
                if (window_mode && split_single) {
                    t.n_th = std::min(readers, (int) state.dec_pack_order.size());
                }
                t.pread_sum_ns = read_expert_directv(state, item.expert, item.slot, window_mode, t.n_th > 1);
                t.pread_max_ns = t.pread_sum_ns;
                t.n = 1;
                t.bytes = window_mode ? state.dec_pack_stride : state.pack_bytes;
            }
            t.wall_ns = now_ns() - wall0;
            return t;
        }

        std::vector<std::string> errs((size_t) n);
        std::vector<int64_t> dts((size_t) n, 0);
        std::vector<int64_t> win_dts((size_t) n, 0);
        std::vector<size_t> win_bytes((size_t) n, 0);
        auto read_one = [&](int i) {
            try {
                const auto & item = pending[(size_t) i];
                if (item.window_slot >= 0) {
                    // the layer lock pins published window slots until this wave has joined
                    const int64_t tw0 = now_ns();
                    win_bytes[(size_t) i] = copy_window_to_slot(state, item.slot, item.window_slot);
                    win_dts[(size_t) i] = now_ns() - tw0;
                } else {
                    dts[(size_t) i] = read_expert_directv(state, item.expert, item.slot, window_mode);
                }
            } catch (const std::exception & e) {
                errs[(size_t) i] = e.what();
            }
        };

        // speculative prefetch (stop != nullptr): the next layer stops whatever is not yet
        // claimed. Must not run in LesIoPool: the regular read owns the pool and a pool
        // thread taking the layer lock would deadlock with the main path. Own threads, and
        // check stop before claiming the next item. Already-claimed reads finish; after the
        // join only the claimed prefix is kept.
        if (stop) {
            t.n_th = std::max(1, std::min(readers, n));
            const int64_t wall0 = now_ns();
            std::atomic<int> next{0};
            auto read = [&]() {
                while (!stop->load(std::memory_order_relaxed)) {
                    const int i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n) {
                        break;
                    }
                    read_one(i);
                }
            };
            if (t.n_th == 1) {
                read();
            } else {
                std::vector<std::thread> threads;
                threads.reserve((size_t) t.n_th);
                for (int th = 0; th < t.n_th; ++th) {
                    threads.emplace_back(read);
                }
                for (auto & th : threads) {
                    th.join();
                }
            }
            t.wall_ns = now_ns() - wall0;
            pending.resize((size_t) std::min(n, next.load(std::memory_order_relaxed)));
            for (size_t i = 0; i < pending.size(); ++i) {
                if (!errs[i].empty()) {
                    throw std::runtime_error(errs[i]);
                }
                t.n += pending[i].window_slot < 0;
                t.n_win += pending[i].window_slot >= 0;
                t.pread_sum_ns += dts[i];
                t.pread_max_ns = std::max(t.pread_max_ns, dts[i]);
                t.wincopy_sum_ns += win_dts[i];
                t.wincopy_bytes += win_bytes[i];
            }
            t.bytes = (size_t) t.n * state.pack_bytes;
            return t;
        }

        t.n_th = std::max(1, std::min(readers, n));
        const int64_t wall0 = now_ns();
        LesIoPool::get().run(n, t.n_th, [&](int i) { read_one(i); });
        t.wall_ns = now_ns() - wall0;

        for (int i = 0; i < n; ++i) {
            if (!errs[(size_t) i].empty()) {
                throw std::runtime_error(errs[(size_t) i]);
            }
            t.pread_sum_ns += dts[(size_t) i];
            t.pread_max_ns = std::max(t.pread_max_ns, dts[(size_t) i]);
            t.wincopy_sum_ns += win_dts[(size_t) i];
            t.wincopy_bytes += win_bytes[(size_t) i];
            if (pending[(size_t) i].window_slot >= 0) {
                t.n_win++;
            }
        }
        t.n = n;
        t.bytes = (size_t) (n - t.n_win) * (window_mode ? state.dec_pack_stride : state.pack_bytes);
        return t;
    }

    // main-path install active (LLAMA_MOE_IO_PRIORITY=1 lets the lookahead worker yield)
    std::atomic<int> main_io_active{0};

    install_timing install_pending(layer_state & state, std::vector<pending_install> & pending, bool window_mode) {
        install_timing total;
        const int n = (int) pending.size();
        if (n <= 0) {
            return total;
        }
        main_io_active.fetch_add(1, std::memory_order_relaxed);
        install_timing t_total;
        if (n <= kLesIoChunk) {
            // common decode/prefill case: the whole pending list fits in one wave, pass it
            // straight through instead of copying it into a temporary vector every layer
            t_total = install_packed_wave(state, pending, les_io_threads(), window_mode);
            main_io_active.fetch_sub(1, std::memory_order_relaxed);
            return t_total;
        }
        for (int offset = 0; offset < n; offset += kLesIoChunk) {
            const int n_wave = std::min(kLesIoChunk, n - offset);
            std::vector<pending_install> wave(pending.begin() + offset, pending.begin() + offset + n_wave);
            const install_timing t = install_packed_wave(state, wave, les_io_threads(), window_mode);
            total.n += t.n;
            total.n_win += t.n_win;
            total.n_th = std::max(total.n_th, t.n_th);
            total.wall_ns += t.wall_ns;
            total.pread_sum_ns += t.pread_sum_ns;
            total.pread_max_ns = std::max(total.pread_max_ns, t.pread_max_ns);
            total.wincopy_sum_ns += t.wincopy_sum_ns;
            total.wincopy_bytes += t.wincopy_bytes;
            total.bytes += t.bytes;
        }
        main_io_active.fetch_sub(1, std::memory_order_relaxed);
        return total;
    }

    // Current-batch votes take precedence. Historical rank breaks ties and supplies
    // additional candidates only after the predicted experts.
    std::vector<int32_t> rank_prefill_experts(const std::vector<int32_t> & ids,
                                              const std::vector<int32_t> & history) const {
        std::vector<int64_t> score((size_t) n_expert, 0);
        for (size_t i = 0; i < history.size(); ++i) {
            score[(size_t) history[i]] = (int64_t) history.size() - (int64_t) i;
        }
        for (int32_t expert : ids) {
            if (expert >= 0 && expert < n_expert) {
                score[(size_t) expert] += (int64_t) n_expert + 1;
            }
        }
        std::vector<int32_t> ranked;
        for (int32_t expert = 0; expert < n_expert; ++expert) {
            if (score[(size_t) expert] != 0) {
                ranked.push_back(expert);
            }
        }
        std::stable_sort(ranked.begin(), ranked.end(), [&](int32_t a, int32_t b) {
            return score[(size_t) a] > score[(size_t) b];
        });
        return ranked;
    }

    static void order_prefill_reads(std::vector<pending_install> & pending, size_t band) {
        for (size_t start = 0; start < pending.size(); start += band) {
            const auto end = pending.begin() + std::min(start + band, pending.size());
            std::sort(pending.begin() + start, end, [](const pending_install & a, const pending_install & b) {
                const bool file_a = a.window_slot < 0;
                const bool file_b = b.window_slot < 0;
                return file_a != file_b ? file_a : a.expert < b.expert;
            });
        }
    }

    // Prefill slot assignment (block 13): the shared prefill bank is shared by every layer
    // and the decode window is a separate memory range, so the prefill slots can be
    // reclaimed per layer while the window mapping stays intact for the next decode step.
    // If a needed expert is already in the layer's decode window, the pending item records
    // its window slot and the install copies the bytes instead of reading the file.
    // Returns the still-free prefill slots (handed to prefetch_next for the next layer).
    std::vector<int32_t> map_prefill(int layer, int32_t rows, bool predict,
            const std::vector<int32_t> & experts, const std::vector<int32_t> & request_index,
            std::vector<int32_t> & slots, std::vector<pending_install> & pending) {
        auto & state = layers[(size_t) layer];
        std::vector<int32_t> assigned((size_t) n_expert, -1);
        std::vector<uint8_t> occupied((size_t) n_slots, 0);
        if (predict && prefill_target == layer) {
            for (const auto & read : prefill_batch) {
                if (request_index[(size_t) read.expert] >= 0) {
                    assigned[(size_t) read.expert] = read.slot;
                    occupied[(size_t) read.slot] = 1;
                }
            }
        }
        std::vector<int32_t> free_slots;
        free_slots.reserve((size_t) n_slots);
        for (int32_t s = n_slots - 1; s >= 0; --s) {
            if (!occupied[(size_t) s]) {
                free_slots.push_back(s);
            }
        }
        for (size_t i = 0; i < experts.size(); ++i) {
            const int32_t e = experts[i];
            if (assigned[(size_t) e] < 0) {
                if (free_slots.empty()) {
                    throw std::runtime_error(format(
                            "layer %d requires more than %d unique experts in one graph; reduce ubatch or increase --moe-slot-bank",
                            layer, n_slots));
                }
                assigned[(size_t) e] = free_slots.back();
                free_slots.pop_back();
                const int32_t win = (state.same_window_pack && state.expert_to_slot[(size_t) e] >= 0)
                                        ? state.expert_to_slot[(size_t) e] : -1;
                pending.push_back({ e, assigned[(size_t) e], win });
            }
            slots[i] = assigned[(size_t) e];
        }
        if (!predict) {
            return {};
        }
        state.ranked_experts = rank_prefill_experts(experts, {});
        state.previous_prefill_rows = rows;
        return free_slots;
    }

    // Launch the speculative cross-layer prefetch for the next layer (block 12). Runs in a
    // std::future so the current layer's GPU work overlaps with it; the next layer stops and
    // joins it at process() entry (only the already-claimed prefix is kept).
    void prefetch_next(int32_t layer, int32_t rows, std::vector<int32_t> & free_slots,
                       const ggml_tensor * prediction) {
        prefill_target = -1;
        if (free_slots.empty() || layer < 0 || layer > last_moe_layer) {
            return;
        }
        auto & target = layers[(size_t) layer];
        if (!prediction && target.previous_prefill_rows != rows) {
            return;
        }
        std::vector<int32_t> predicted;
        if (prediction) {
            read_i32_ids(prediction, predicted);
            const std::vector<int32_t> no_history;
            const auto & history = target.previous_prefill_rows == rows ? target.ranked_experts : no_history;
            predicted = rank_prefill_experts(predicted, history);
        }
        const auto & ranked = prediction ? predicted : target.ranked_experts;
        prefill_batch.clear();
        {
            std::lock_guard<std::mutex> lock(target.mutex);
            for (int32_t e : ranked) {
                if (e < 0 || e >= n_expert) {
                    continue;
                }
                if (target.same_window_pack && target.expert_to_slot[(size_t) e] >= 0) {
                    continue; // already in the decode window: next prefill will copy it
                }
                if (free_slots.empty()) {
                    break;
                }
                prefill_batch.push_back({ e, free_slots.back(), -1 });
                free_slots.pop_back();
                if (prefill_batch.size() == 64) {
                    break;
                }
            }
        }
        if (prefill_batch.empty()) {
            return;
        }
        stop_prefill.store(false, std::memory_order_relaxed);
        prefill_reads = std::async(std::launch::async, [this, layer]() {
            // keep likely hits early, with sequential file offsets within each band
            order_prefill_reads(prefill_batch, 16);
            install_packed_wave(layers[(size_t) layer], prefill_batch, moe_prefill_prefetch_concurrency(),
                                false, &stop_prefill);
        });
        prefill_target = layer;
    }

    // Stop and join the speculative prefetch issued by the previous layer, if any.
    // Called at process() entry before taking the layer lock. A failed speculative batch is
    // not a hit: prefill_target is reset and this layer reads what it needs normally.
    void join_prefill_prefetch() {
        if (prefill_reads.valid()) {
            const int64_t start = now_ns();
            stop_prefill.store(true, std::memory_order_relaxed);
            try {
                prefill_reads.get();
            } catch (const std::runtime_error &) {
                prefill_target = -1;
            }
            install_ns.fetch_add(now_ns() - start, std::memory_order_relaxed);
        } else {
            prefill_target = -1;
        }
    }

    // Copy the experts this prefill layer used into its decode window (block 13). The source
    // is the prefill slot that was just installed, so this is pure memcpy (no disk). Protected
    // slots (promoted) are re-registered on the prefill -> decode switch.
    // Caller holds state.mutex.
    void promote_prefill_to_window(int32_t layer, const std::vector<int32_t> & experts,
                                   const std::vector<int32_t> & slots) {
        if (promote_budget <= 0) {
            return;
        }
        auto & st = layers[(size_t) layer];
        if (!st.enabled || !st.same_window_pack || st.ranked_experts.empty()) {
            return;
        }
        const int32_t usable = prefetch_unified ? st.window_width : st.window_width - prefetch_slots;
        if (usable <= 0) {
            return;
        }
        std::vector<uint8_t> used_now((size_t) n_expert, 0);
        for (int32_t e : experts) {
            if (e >= 0 && e < n_expert) {
                used_now[(size_t) e] = 1;
            }
        }
        auto slot_of = [&](int32_t e) {
            const int32_t slot = st.expert_to_slot[(size_t) e];
            return (slot >= 0 && slot < usable && st.slot_to_expert[(size_t) slot] == e) ? slot : -1;
        };

        int32_t budget = promote_budget;
        int32_t moved = 0;
        size_t bytes = 0;
        for (int32_t e : st.ranked_experts) {
            if (budget <= 0) {
                break;
            }
            if (e < 0 || e >= n_expert) {
                continue;
            }
            const int32_t already = slot_of(e);
            if (already >= 0) {
                // already in the window: mark as retained, no copy
                st.promoted[(size_t) already] = 1;
                --budget;
                continue;
            }
            int32_t src = -1;
            for (size_t i = 0; i < experts.size(); ++i) {
                if (experts[i] == e) {
                    src = slots[i];
                    break;
                }
            }
            if (src < 0) {
                continue;
            }
            int32_t dst = -1;
            for (int32_t s = 0; s < usable; ++s) {
                if (st.slot_to_expert[(size_t) s] == kSlotFree) {
                    dst = s;
                    break;
                }
            }
            if (dst < 0) {
                uint64_t oldest = UINT64_MAX;
                for (int32_t s = 0; s < usable; ++s) {
                    const int32_t resident = st.slot_to_expert[(size_t) s];
                    if (resident == kSlotPending) {
                        continue; // prefetch worker is writing it
                    }
                    if (resident >= 0 && used_now[(size_t) resident]) {
                        continue; // needed by this prefill frame, leave it
                    }
                    if (st.slot_age[(size_t) s] < oldest) {
                        oldest = st.slot_age[(size_t) s];
                        dst = s;
                    }
                }
            }
            if (dst < 0) {
                break;
            }
            const int32_t evicted = st.slot_to_expert[(size_t) dst];
            if (evicted >= 0) {
                st.expert_to_slot[(size_t) evicted] = kSlotFree;
            }
            bytes += copy_slot_to_window(st, dst, src);
            st.slot_to_expert[(size_t) dst] = e;
            st.expert_to_slot[(size_t) e] = dst;
            st.slot_age[(size_t) dst] = ++st.age;
            st.promoted[(size_t) dst] = 1;
            if ((size_t) dst < st.prefetched.size()) {
                st.prefetched[(size_t) dst] = 0;
            }
            ++moved;
            --budget;
        }
        if (moved > 0) {
            promote_moved.fetch_add((uint64_t) moved, std::memory_order_relaxed);
            promote_bytes.fetch_add((uint64_t) bytes, std::memory_order_relaxed);
        }
    }

    bool should_log_ubatch(int n_tokens, uint64_t idx) const {
        static const bool every = [] {
            const char * s = std::getenv("LLAMA_MOE_LOG_EVERY_STEP");
            return s && *s && *s != '0';
        }();
        if (every) {
            return true;
        }
        if (idx <= 4) {
            return true;
        }
        if (n_tokens <= 1) {
            return (idx % 32) == 0;
        }
        return (idx % 8) == 0;
    }

    void flush_ubatch() {
        if (cur.n_layers <= 0) {
            return;
        }
        const uint64_t idx = cur.n_tokens <= 1 ? n_decode_step : n_prefill_ubatch;
        if (should_log_ubatch(cur.n_tokens, idx)) {
            const double uniq = (double) cur.unique_sum / (double) cur.n_layers;
            moe_log("%s #%llu tok=%d layers=%d unique/l=%.0f miss=%d hit=%d win=%d pack=%d/%d nth=%d "
                    "pread_wall=%.1fms pread_sum=%.1fms bytes=%.1fMiB pmgmt=%.2fms",
                    cur.n_tokens <= 1 ? "decode" : "prefill",
                    (unsigned long long) idx,
                    cur.n_tokens, cur.n_layers, uniq, cur.miss_sum,
                    cur.unique_sum - cur.miss_sum, cur.win_sum,
                    n_pack_ok, n_enabled, cur.n_th,
                    cur.wall_ns / 1e6, cur.pread_sum_ns / 1e6,
                    cur.bytes / (1024.0 * 1024.0),
                    process_ns.load(std::memory_order_relaxed) / 1e6);
        }
        cur = ubatch_acc{};
    }

    void log_io(const char * tag) const {
        const uint64_t miss = stats.n_miss.load(std::memory_order_relaxed);
        if (miss == 0) {
            return;
        }
        const int64_t pread_ns = stats.pread_ns.load(std::memory_order_relaxed);
        const uint64_t bytes = stats.n_bytes.load(std::memory_order_relaxed);
        moe_log("total[%s]: miss=%llu bytes=%.1f MiB pread=%.0fms",
                tag, (unsigned long long) miss, bytes / (1024.0 * 1024.0), pread_ns / 1e6);
    }
};

void llama_moe_slot_runtime::map_custom(
        ggml_tensor * dst,
        const ggml_tensor * src,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process(data->layer, src, dst);
    data->runtime->add_process_ns(now_ns() - t0);
}

void llama_moe_slot_runtime::map_custom_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process(data->layer, a, dst, b);
    data->runtime->add_process_ns(now_ns() - t0);
}

void llama_moe_slot_runtime::map_custom_lookahead_only(
        ggml_tensor * dst,
        const ggml_tensor * pred,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    auto * p = data->runtime->pimpl.get();
    const int target = data->layer; // userdata of the *target* layer
    std::vector<int32_t> ids;
    p->read_i32_ids(pred, ids);
    p->write_i32_ids(dst, ids);
    if (!p->lookahead.enabled) {
        return;
    }
    // First window-mode process() of a phase clears every layer's mapping and republishes
    // nothing yet; arming before that would let the worker write into a slot that is cleared
    // under a different expert. Skip until the first decode layer has switched the phase.
    if (p->decode_window > 0 && !p->was_window) {
        return;
    }
    p->arm_lookahead(target, ids);
}

llama_moe_slot_runtime::llama_moe_slot_runtime(const llama_model & model) :
    pimpl(std::make_unique<impl>(model)) {
    for (auto & item : pimpl->userdata) {
        item.runtime = this;
    }
}

llama_moe_slot_runtime::~llama_moe_slot_runtime() = default;

bool llama_moe_slot_runtime::uses_layer(int layer) const {
    return layer >= 0 && layer < (int) pimpl->layers.size() && pimpl->layers[(size_t) layer].enabled;
}

void llama_moe_slot_runtime::add_process_ns(int64_t ns) {
    pimpl->process_ns.fetch_add(ns, std::memory_order_relaxed);
}

int llama_moe_slot_runtime::decode_window() const {
    return pimpl->decode_window;
}

bool llama_moe_slot_runtime::decode_uses_bank(int layer) const {
    return layer == 0 && !pimpl->bank_resident.empty();
}

int llama_moe_slot_runtime::window_max_rows() const {
    return pimpl->window_max_rows;
}

bool llama_moe_slot_runtime::lookahead_prefetch_enabled() const {
    return pimpl->lookahead.enabled;
}

int llama_moe_slot_runtime::lookahead_prefetch_depth() const {
    return pimpl->lookahead.enabled ? (int) pimpl->lookahead.depth : 0;
}

int llama_moe_slot_runtime::routing_prediction_width(int64_t rows) const {
    if (rows == 1) {
        return lookahead_prefetch_depth();
    }
    // 0 = do not build "this batch's hidden state x next layer's router"; if the prefill
    // prefetch is still active the candidates are only the previous frame's ranking
    if (!moe_env_on("LLAMA_MOE_PREFETCH_PREDICT", true)) {
        return 0;
    }
    // pf_k >= 2 is the per-layer sub-segment layout: prefill prefetch is off, building this
    // graph would only waste compute
    if (!pimpl->lookahead.enabled || pimpl->lookahead.read_n == 0 || !pimpl->shared_bank ||
        !pimpl->decode_window || pimpl->pf_k >= 2 || rows <= pimpl->window_max_rows) {
        return 0;
    }
    return (int) pimpl->model.hparams.n_expert_used();
}

void llama_moe_slot_runtime::set_lookahead_pred(ggml_tensor * pred_ids) {
    pimpl->lookahead_pending = pred_ids;
}

ggml_tensor * llama_moe_slot_runtime::build_lookahead_only(ggml_context * ctx, ggml_tensor * pred, int target_layer) {
    if (!pred || !uses_layer(target_layer) || !pimpl->lookahead.enabled) {
        return nullptr;
    }
    return ggml_map_custom1(ctx, pred, map_custom_lookahead_only, 1, &pimpl->userdata[(size_t) target_layer]);
}

ggml_tensor * llama_moe_slot_runtime::build_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer) {
    if (!uses_layer(layer)) {
        return expert_ids;
    }
    ggml_tensor * pred = pimpl->lookahead_pending;
    pimpl->lookahead_pending = nullptr;
    if (pimpl->lookahead.enabled && pred) {
        return ggml_map_custom2(ctx, expert_ids, pred, map_custom_lookahead, 1, &pimpl->userdata[(size_t) layer]);
    }
    return ggml_map_custom1(ctx, expert_ids, map_custom, 1, &pimpl->userdata[(size_t) layer]);
}

void llama_moe_slot_runtime::process(
        int layer,
        const ggml_tensor * expert_ids,
        ggml_tensor * slot_ids,
        const ggml_tensor * lookahead_pred) {
    impl & p = *pimpl;
    const int64_t profile_start = p.profile_decode ? now_ns() : 0;
    if (!uses_layer(layer) ||
        expert_ids->type != GGML_TYPE_I32 ||
        slot_ids->type != GGML_TYPE_I32 ||
        expert_ids->ne[0] != slot_ids->ne[0] ||
        expert_ids->ne[1] != slot_ids->ne[1]) {
        throw std::runtime_error(format(
            "invalid MoE slot map tensors at layer %d type=%s/%s shape=%lldx%lld vs %lldx%lld",
            layer,
            ggml_type_name(expert_ids ? expert_ids->type : GGML_TYPE_COUNT),
            ggml_type_name(slot_ids ? slot_ids->type : GGML_TYPE_COUNT),
            expert_ids ? (long long) expert_ids->ne[0] : -1,
            expert_ids ? (long long) expert_ids->ne[1] : -1,
            slot_ids ? (long long) slot_ids->ne[0] : -1,
            slot_ids ? (long long) slot_ids->ne[1] : -1));
    }

    auto & state = p.layers[(size_t) layer];
    const int32_t n_rows = (int32_t) expert_ids->ne[1];

    // Start of a new ubatch: flush the previous ubatch's stats and remember this ubatch's
    // token count HERE (before deriving the phase), not after the layer runs. The last layer
    // of a multi-token prefill ubatch can be skipped (cropped to 0 rows / not called), so
    // the previous ubatch's stats may still be pending at this first MoE layer; reading the
    // stale token count there would classify this ubatch with the previous one's width and
    // disagree with the graph phase (moe_decode_phase).
    if (layer == p.first_moe_layer) {
        if (p.cur.n_layers > 0) {
            p.flush_ubatch();
        }
        if (n_rows <= 1) {
            p.n_decode_step++;
        } else {
            p.n_prefill_ubatch++;
        }
        p.cur.n_tokens = n_rows;
    }

    // the stage is judged on the ubatch-level token count, not the rows of this layer: the
    // last layer may collect fewer rows (inp_out_ids), which must not change the phase
    const int32_t n_tokens_ub = p.cur.n_layers > 0 ? p.cur.n_tokens : n_rows;

    // Per-layer decode window: small batches use each layer's own `.dec` view and keep their
    // slot mapping across steps; large batches (prefill) use the shared bank and clear it per
    // layer. This must match the graph phase (moe_decode_phase): same window_max_rows and
    // ubatch width. A mismatch would run a layer against the wrong slot segment.
    const bool window_mode = p.decode_window > 0 && n_tokens_ub <= p.window_max_rows;

    // auto mode: bypass the page cache for prefill (large working set), use it for decode
    if (impl::nocache_mode() < 0) {
        const bool want = n_tokens_ub > p.window_max_rows;
        if (p.want_nocache.load(std::memory_order_relaxed) != want) {
            p.want_nocache.store(want, std::memory_order_relaxed);
            p.apply_experts_nocache(want);
        }
    }

    // Prefill cross-layer prefetch (block 12): stop and join the speculative batch issued by
    // the previous layer before taking the layer lock. Only the claimed prefix is kept; a
    // failed speculative batch is not a hit (prefill_target resets and this layer reads what
    // it needs normally). Only prefill (not the decode window) uses this path.
    if (p.prefill_reads.valid()) {
        p.join_prefill_prefetch();
    } else {
        p.prefill_target = -1;
    }
    // reuse_windows: single-context runtime, the decode window is always exclusive (see
    // LES-BIGPR-PROGRESS.md for the pending multi-context window_users check)
    const bool reuse_windows = p.decode_window > 0;
    const bool separate_prefill = reuse_windows && !window_mode && p.pf_k < 2;
    const bool predict_prefill = separate_prefill && p.lookahead.enabled && p.lookahead.read_n > 0;
    if (!predict_prefill) {
        p.prefill_target = -1;
    }

    // Entering the window phase (prefill -> decode): the mappings left by prefill refer to
    // the shared prefill region, which is separate memory from the decode windows, so every
    // layer's mapping is stale. Clear all layers once. When entering prefill the per-layer
    // clear below handles each layer as it runs. Unless LLAMA_MOE_KEEP_DECODE=1, in which
    // case the mapping is kept (the windows were not touched by prefill).
    bool clear_current = false;
    if (window_mode && !p.was_window) {
        static const bool keep_decode = [] {
            const char * e = std::getenv("LLAMA_MOE_KEEP_DECODE");
            return e && e[0] == '1' && e[1] == '\0';
        }();
        if (keep_decode) {
            static bool logged = false;
            if (!logged) {
                moe_log("decode-cache: keeping window mapping across prefill (LLAMA_MOE_KEEP_DECODE=1)");
                logged = true;
            }
        } else {
            for (size_t il = 0; il < p.layers.size(); ++il) {
                if ((int) il == layer) {
                    clear_current = true;
                    continue;
                }
                auto & st = p.layers[il];
                if (!st.enabled) {
                    continue;
                }
                std::lock_guard<std::mutex> lk(st.mutex);
                // keep the slots this frame's prefill wrote back into the decode window
                impl::clear_layer_cache(st, /*keep_promoted=*/true);
            }
        }
    }
    // Any prefill layer can overwrite the shared bank. Never retain its decode
    // mapping across a prefill, even when LLAMA_MOE_KEEP_DECODE is enabled.
    if (!window_mode && p.was_window) {
        std::fill(p.bank_resident.begin(), p.bank_resident.end(), 0);
    }
    const bool bank_decode = window_mode && decode_uses_bank(layer);
    p.was_window = window_mode;

    std::unique_lock<std::mutex> lock(state.mutex);
    p.active_layer.store(layer, std::memory_order_relaxed);
    auto * profile = p.profile_decode && window_mode && n_tokens_ub == 1 ? &state.profile : nullptr;
    if (profile) {
        ++profile->steps;
    }

    // Shared bank (prefill phase): all layers are views of the same physical slot tensors, so
    // the mapping of one layer is invalidated by the next layer's reads: clear it on every
    // call. Decode reuse comes from the per-layer windows instead.
    // separate_prefill does NOT clear: expert_to_slot is still the decode window mapping,
    // and map_prefill uses it to copy window hits into the prefill slots instead of reading
    // the file again. Prefill hits are tracked by prefill_batch, not by this table.
    if ((p.shared_bank && !window_mode && !clear_current && !separate_prefill) || clear_current) {
        impl::clear_layer_cache(state, /*keep_promoted=*/clear_current);
    }

    // Arm the lookahead prefetch for the next MoE layer as early as possible: the worker
    // then reads the predicted experts while the main path maps and installs this layer's
    // experts and while the GPU computes. The prediction tensor is the next layer's router
    // top-K over this layer's normed hidden state; the real routing below is unchanged.
    if (p.lookahead.enabled && n_tokens_ub == 1 && lookahead_pred != nullptr) {
        const int64_t t0 = now_ns();
        p.read_i32_ids(lookahead_pred, p.scratch_pred);
        p.readids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
        p.arm_lookahead(layer + 1, p.scratch_pred);
    }
    auto & experts = p.scratch_experts;
    {
        const int64_t t0 = now_ns();
        p.read_i32_ids(expert_ids, experts);
        p.readids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }
    const size_t count = experts.size();
    auto & slots = p.scratch_slots;
    slots.resize(count);
    auto & request_index = p.scratch_request_index;
    request_index.assign((size_t) p.n_expert, -1);
    int32_t n_unique = 0;
    for (size_t i = 0; i < count; ++i) {
        if (experts[i] < 0 || experts[i] >= p.n_expert) {
            throw std::runtime_error("MoE expert id is out of range");
        }
        if (request_index[(size_t) experts[i]] < 0) {
            request_index[(size_t) experts[i]] = n_unique++;
        }
    }

    if (p.lookahead.adaptive && window_mode && n_tokens_ub == 1) {
        // Learn from the actual router, including candidates we chose not to read.
        const size_t n = std::min(state.candidates.size(), (size_t) lookahead_expert_prefetch::kMaxDepth);
        for (size_t i = 0; i < n; ++i) {
            const float hit = request_index[(size_t) state.candidates[i]] >= 0 ? 0.5f : -0.5f;
            state.scores[i] += (hit - state.scores[i]) / 16.0f;
        }
        state.candidates.clear();
    }

    int32_t alloc_lo = 0;
    int32_t alloc_hi = p.n_slots;
    if (window_mode) {
        // allocate only inside this layer's own window: per-layer LRU does not interfere
        // across layers and entries survive across steps. Unified LRU: the main path may use
        // the whole window (c + K); partitioned mode: the tail K slots belong to prefetch.
        alloc_lo = state.window_start;
        const int32_t w_il = state.window_width > 0 ? state.window_width : (p.decode_window + p.prefetch_slots);
        alloc_hi = state.window_start + w_il - (p.prefetch_unified ? 0 : p.prefetch_slots);
    }
    const auto bank_full = [&]() {
        return std::runtime_error(format(
            "layer %d requires more than %d unique experts in one graph; reduce ubatch or increase --moe-slot-bank",
            layer, alloc_hi - alloc_lo));
    };
    if (!bank_decode && n_unique > alloc_hi - alloc_lo) {
        throw bank_full();
    }

    // Cache + prediction (zero I/O): the previous layer's prediction for this layer includes
    // experts this layer has not been asked for yet but is likely to need on the next step
    // (or later in this batch). Eviction must avoid them, otherwise the entry that was just
    // predicted to be useful happens to be the oldest and gets swapped out.
    auto & keep = p.scratch_keep;
    keep.clear();
    if (window_mode && p.lookahead.enabled) {
        std::lock_guard<std::mutex> lk(p.pred_mtx);
        auto & slot = p.predicted[(size_t) layer];
        if (!slot.empty()) {
            keep.assign((size_t) p.n_expert, 0);
            for (int32_t e : slot) {
                if (e >= 0 && e < p.n_expert) {
                    keep[(size_t) e] = 1;
                }
            }
            slot.clear(); // consumed: the next arm overwrites it
        }
    }

    auto & pending = p.scratch_pending;
    pending.clear();
    if (pending.capacity() < (size_t) std::min((int32_t) p.n_slots, p.n_expert)) {
        pending.reserve((size_t) std::min((int32_t) p.n_slots, p.n_expert));
    }
    // Prefill with per-layer window reuse (block 13): assign the shared prefill bank slots
    // from the top down, reusing whatever the previous layer's speculative prefetch already
    // brought in for this layer, and copy experts that are resident in the decode window
    // instead of reading the file.
    std::vector<int32_t> free_for_next;
    if (separate_prefill) {
        free_for_next = p.map_prefill(layer, n_rows, predict_prefill, experts, request_index, slots, pending);
    }
    if (bank_decode) {
        // The graph uses the prefill tensor for layer zero. Copy promoted
        // window hits on demand, otherwise read straight into the bank.
        for (size_t i = 0; i < count; ++i) {
            const int32_t expert = experts[i];
            slots[i] = expert;
            if (request_index[(size_t) expert] < 0) {
                continue;
            }
            request_index[(size_t) expert] = -1;
            if (p.bank_resident[(size_t) expert]) {
                ++p.bank_hits;
            } else {
                pending.push_back({ expert, expert, state.expert_to_slot[(size_t) expert] });
            }
        }
    }
    // A layer may need both uncached experts and reads the worker has already started.
    // Install the former before waiting on the latter. Retain the original top-k order
    // in slots, including when a failed or timed-out prefetch needs a second wave.
    auto & deferred = p.scratch_deferred;
    deferred.clear();
    impl::install_timing early;
    for (size_t i = 0; !separate_prefill && !bank_decode && i < count + deferred.size(); ++i) {
        if (i == count && !pending.empty()) {
            // active_layer was set under this mutex. The worker cannot claim any more
            // slots for this layer, but it can publish its own disjoint pending slots.
            lock.unlock();
            const int64_t start = now_ns();
            early = p.install_pending(state, pending, window_mode);
            p.install_ns.fetch_add(now_ns() - start, std::memory_order_relaxed);
            lock.lock();
            pending.clear();
        }
        const size_t pos = i < count ? i : deferred[i - count];
        const int32_t expert = experts[pos];
        if (state.expert_to_slot[(size_t) expert] >= 0) {
            const int32_t hit_slot = state.expert_to_slot[(size_t) expert];
            slots[pos] = hit_slot;
            if (p.lookahead.enabled && (size_t) hit_slot < state.prefetched.size() &&
                    state.prefetched[(size_t) hit_slot]) {
                p.lookahead.n_pf_used.fetch_add(1, std::memory_order_relaxed);
                if (profile) {
                    profile->consume(hit_slot);
                }
                state.prefetched[(size_t) hit_slot] = 0;
            }
            continue;
        }
        // A lookahead worker may already be reading this expert into the window right now
        // (claimed slot, kSlotPending): wait briefly for its publish instead of reading the
        // same bytes again on the critical path. On timeout fall back to the normal install.
        if (window_mode && p.lookahead.enabled && state.expert_pending_slot[(size_t) expert] >= 0) {
            if (n_tokens_ub == 1 && i < count) {
                deferred.push_back(pos);
                continue;
            }
            const int64_t wait_start = profile ? now_ns() : 0;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(3000);
            const bool done = state.pend_cv.wait_until(lock, deadline, [&] {
                return state.expert_pending_slot[(size_t) expert] < 0;
            });
            if (profile) {
                ++profile->waits;
                profile->wait_ns += now_ns() - wait_start;
            }
            if (state.expert_to_slot[(size_t) expert] >= 0) {
                const int32_t hit_slot = state.expert_to_slot[(size_t) expert];
                slots[pos] = hit_slot;
                if ((size_t) hit_slot < state.prefetched.size() && state.prefetched[(size_t) hit_slot]) {
                    p.lookahead.n_pf_used.fetch_add(1, std::memory_order_relaxed);
                    if (profile) {
                        profile->consume(hit_slot);
                    }
                    state.prefetched[(size_t) hit_slot] = 0;
                }
                p.lookahead.n_wait_hit.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            if (!done) {
                p.lookahead.n_wait_timeout.fetch_add(1, std::memory_order_relaxed);
            }
        }
        int32_t slot = -1;
        for (int32_t candidate = alloc_lo; candidate < alloc_hi; ++candidate) {
            if (state.slot_to_expert[(size_t) candidate] == kSlotFree) {
                slot = candidate;
                break;
            }
        }
        if (slot < 0) {
            // LRU eviction among entries not requested in this call; slots claimed by an
            // asynchronous prefetch (kSlotPending) are never touched.
            //
            // Two passes: pass 0 only considers residents the prediction set does not
            // protect (keep[]==0); pass 1 relaxes the protection if no unprotected
            // candidate exists. The predicted entries therefore survive one more step
            // at zero I/O cost.
            for (int pass = 0; pass < 2 && slot < 0; ++pass) {
                uint64_t oldest = UINT64_MAX;
                for (int32_t candidate = alloc_lo; candidate < alloc_hi; ++candidate) {
                    const int32_t resident = state.slot_to_expert[(size_t) candidate];
                    if (resident == kSlotPending) {
                        continue;
                    }
                    if (pass == 0 && resident >= 0 && !keep.empty() && keep[(size_t) resident]) {
                        continue; // predicted to be needed: do not evict yet
                    }
                    if (resident >= 0 && request_index[(size_t) resident] < 0 &&
                        state.slot_age[(size_t) candidate] < oldest) {
                        oldest = state.slot_age[(size_t) candidate];
                        slot = candidate;
                    }
                }
                if (pass == 0 && !keep.empty()) {
                    if (slot >= 0) {
                        p.lookahead.n_evict_saved.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        // every evictable resident was in the prediction set: the
                        // protection really constrained the choice
                        p.lookahead.n_evict_forced.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        }
        if (slot < 0) {
            throw bank_full();
        }
        if (window_mode && p.lookahead.enabled) {
            if (!keep.empty() && keep[(size_t) expert]) {
                p.lookahead.n_miss_pred.fetch_add(1, std::memory_order_relaxed);
            } else {
                p.lookahead.n_miss_unpred.fetch_add(1, std::memory_order_relaxed);
            }
        }
        const int32_t evicted = state.slot_to_expert[(size_t) slot];
        if (evicted >= 0) {
            state.expert_to_slot[(size_t) evicted] = kSlotFree;
        }
        if ((size_t) slot < state.promoted.size()) {
            state.promoted[(size_t) slot] = 0; // reassigned: no longer a prefill writeback
        }
        if ((size_t) slot < state.prefetched.size()) {
            state.prefetched[(size_t) slot] = 0;
        }
        state.slot_age[(size_t) slot] = ++state.age;
        state.slot_to_expert[(size_t) slot] = expert;
        state.expert_to_slot[(size_t) expert] = slot;
        slots[pos] = slot;
        pending.push_back({ expert, slot });
    }

    const int64_t t_inst0 = now_ns();
    const impl::install_timing timing = p.install_pending(state, pending, window_mode && !bank_decode);
    if (bank_decode) {
        for (const auto & item : pending) {
            p.bank_resident[(size_t) item.expert] = 1;
            if (item.window_slot < 0) {
                ++p.bank_loads;
                p.lookahead.n_miss_unpred.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    p.install_ns.fetch_add(now_ns() - t_inst0, std::memory_order_relaxed);
    if (timing.n_win > 0) {
        p.wincopy_ns.fetch_add((uint64_t) timing.wincopy_sum_ns, std::memory_order_relaxed);
        p.wincopy_bytes.fetch_add((uint64_t) timing.wincopy_bytes, std::memory_order_relaxed);
    }
    // Cross-layer prefill prefetch: launch the read for the next layer's likely experts now
    // (overlaps with this layer's GPU work); the next layer stops and joins it on entry.
    if (predict_prefill) {
        p.prefetch_next(layer + 1, n_rows, free_for_next, lookahead_pred);
    }
    // Prefill-resident writeback: after the prefill slots are filled, copy this frame's
    // experts into the layer's decode window so the next decode step hits them.
    if (separate_prefill && n_rows > 1) {
        p.promote_prefill_to_window(layer, experts, slots);
    }

    // refresh the LRU ages: the later a position in the batch, the newer its entry
    for (size_t i = 0; i < count; ++i) {
        if (slots[i] < 0) {
            throw std::runtime_error("MoE expert was not installed");
        }
        if (!bank_decode) {
            state.slot_age[(size_t) slots[i]] = ++state.age;
        }
    }
    {
        const int64_t t0 = now_ns();
        p.write_i32_ids(slot_ids, slots);
        p.writeids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }

    p.cur.n_layers++;
    p.cur.unique_sum += n_unique;
    p.cur.miss_sum += early.n + timing.n - (bank_decode ? timing.n_win : 0);
    p.cur.win_sum += timing.n_win;
    if (n_rows > 1) {
        p.pf_unique += (uint64_t) n_unique;
        p.pf_disk += (uint64_t) timing.n;
        p.pf_win += (uint64_t) timing.n_win;
    }
    p.cur.n_th = std::max({ p.cur.n_th, early.n_th, timing.n_th });
    p.cur.wall_ns += early.wall_ns + timing.wall_ns;
    p.cur.pread_sum_ns += early.pread_sum_ns + timing.pread_sum_ns;
    p.cur.bytes += early.bytes + timing.bytes;
    if (profile) {
        profile->elapsed_ns += now_ns() - profile_start;
        profile->deferred += (int) deferred.size();
        const impl::install_timing * waves[] = { &early, &timing };
        for (const auto * wave : waves) {
            profile->misses += wave->n - wave->n_win;
            profile->install_ns += wave->wall_ns;
            if (wave->n == 1 && wave->n_win == 0) {
                ++profile->one;
                profile->single_ns += wave->wall_ns;
            }
        }
    }
    if (layer == p.last_moe_layer) {
        p.flush_ubatch();
    }
}
