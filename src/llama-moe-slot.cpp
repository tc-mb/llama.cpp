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
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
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

// slot_to_expert sentinel: free slot, may be allocated
constexpr int32_t kSlotFree = -1;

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
    };

    struct install_timing {
        int n = 0;
        int n_th = 0;
        int64_t wall_ns = 0;
        int64_t pread_sum_ns = 0;
        int64_t pread_max_ns = 0;
        size_t bytes = 0;
    };

    struct ubatch_acc {
        int n_tokens = 0;
        int n_layers = 0;
        int unique_sum = 0;
        int miss_sum = 0;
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

    struct layer_state {
        bool enabled = false;
        bool pack_ok = false;
        size_t pack_base = 0;
        size_t pack_bytes = 0;
        size_t pack_stride = 0;
        std::string pack_path;
        std::vector<binding> bindings;
        // bindings sorted by file offset (the order the families are packed in)
        std::vector<size_t> pack_order;
        std::vector<int32_t> slot_to_expert;
        std::vector<int32_t> expert_to_slot;
        std::vector<uint64_t> slot_age;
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

    uint64_t n_prefill_ubatch = 0;
    uint64_t n_decode_step = 0;
    ubatch_acc cur;

    std::unordered_map<std::string, int> fds;
    std::mutex fd_mutex;
    std::mutex io_mutex;

    explicit impl(const llama_model & model) :
        model(model),
        n_expert((int32_t) model.hparams.n_expert),
        n_slots(model.moe_slot_bank_size()),
        layers(model.layers.size()),
        userdata(model.layers.size()) {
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
            state.slot_to_expert.assign((size_t) n_slots, kSlotFree);
            state.expert_to_slot.assign((size_t) n_expert, kSlotFree);
            state.slot_age.assign((size_t) n_slots, 0);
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
        moe_log("experts page cache policy: page cache (F_NOCACHE is not available on this platform)");
#endif
    }

    ~impl() {
        if (cur.n_layers > 0) {
            flush_ubatch();
        }
        log_io("final");
        for (const auto & item : fds) {
#ifdef _WIN32
            _close(item.second);
#else
            close(item.second);
#endif
        }
    }

    void bind(layer_state & state, int32_t expect_slots, ggml_tensor * tensor) {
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
        state.bindings.push_back({ tensor, entry });
    }

    static void finalize_pack(layer_state & state) {
        state.pack_ok = false;
        const auto & bindings = state.bindings;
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
        state.pack_ok = true;
        state.pack_base = min_off;
        state.pack_stride = stride;
        state.pack_path = path;
        state.pack_bytes = stride;

        state.pack_order.resize(bindings.size());
        for (size_t i = 0; i < bindings.size(); ++i) {
            state.pack_order[i] = i;
        }
        std::sort(state.pack_order.begin(), state.pack_order.end(), [&](size_t a, size_t b) {
            return bindings[a].entry->offset < bindings[b].entry->offset;
        });
    }

    static void clear_layer_cache(layer_state & st) {
        std::fill(st.slot_to_expert.begin(), st.slot_to_expert.end(), kSlotFree);
        std::fill(st.expert_to_slot.begin(), st.expert_to_slot.end(), kSlotFree);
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
                if (fcntl(kv.second, F_NOCACHE, on ? 1 : 0) != 0) {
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

    int fd_for(const std::string & path) {
        std::lock_guard<std::mutex> lock(fd_mutex);
        const auto found = fds.find(path);
        if (found != fds.end()) {
            return found->second;
        }
#ifdef _WIN32
        const int fd = _open(path.c_str(), _O_RDONLY | _O_BINARY);
#else
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
#ifdef F_NOCACHE
        if (experts_nocache_desired() && fcntl(fd, F_NOCACHE, 1) != 0) {
            moe_log("F_NOCACHE set failed: %s", std::strerror(errno));
        }
#endif
#endif
        if (fd < 0) {
            throw std::runtime_error(format("failed to open MoE experts file '%s': %s", path.c_str(), std::strerror(errno)));
        }
        fds.emplace(path, fd);
        return fd;
    }

    // read one contiguous file span into several disjoint buffers, adjusting the iovecs on partial reads
    void readv_span(int fd, size_t offset, struct iovec * iov, int niov) {
        size_t total = 0;
        for (int i = 0; i < niov; ++i) {
            total += iov[i].iov_len;
        }
        io_bytes_all.fetch_add(total, std::memory_order_relaxed);
        io_calls_all.fetch_add(1, std::memory_order_relaxed);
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
            {
                std::lock_guard<std::mutex> lock(io_mutex);
                if (_lseeki64(fd, (int64_t) (offset + done), SEEK_SET) < 0) {
                    throw std::runtime_error("failed to seek MoE experts");
                }
                result = _read(fd, cur[0].iov_base, (unsigned int) cur[0].iov_len);
            }
#else
            result = preadv(fd, cur, cn, (off_t) (offset + done));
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

    // Read the packed gate|up|down span of one expert with a single preadv, writing each family
    // straight into its own slot. One syscall, one write per byte: no staging buffer and no
    // second copy into the device buffer.
    int64_t read_expert_directv(const layer_state & state, int32_t expert, int32_t slot) {
        const auto & bindings = state.bindings;
        const auto & order    = state.pack_order;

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
        const int fd = fd_for(state.pack_path);
        const size_t offset = state.pack_base + (size_t) expert * state.pack_stride;

        const int64_t t0 = now_ns();
        readv_span(fd, offset, iov, n);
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

    install_timing install_packed_wave(layer_state & state, std::vector<pending_install> & pending, int readers) {
        install_timing t;
        const int n = (int) pending.size();
        if (n <= 0) {
            return t;
        }

        std::vector<std::string> errs((size_t) n);
        std::vector<int64_t> dts((size_t) n, 0);
        auto read_one = [&](int i) {
            try {
                dts[(size_t) i] = read_expert_directv(state, pending[(size_t) i].expert, pending[(size_t) i].slot);
            } catch (const std::exception & e) {
                errs[(size_t) i] = e.what();
            }
        };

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
        }
        t.n = n;
        t.bytes = (size_t) n * state.pack_bytes;
        return t;
    }

    install_timing install_pending(layer_state & state, std::vector<pending_install> & pending) {
        install_timing total;
        const int n = (int) pending.size();
        if (n <= 0) {
            return total;
        }
        for (int offset = 0; offset < n; offset += kLesIoChunk) {
            const int n_wave = std::min(kLesIoChunk, n - offset);
            std::vector<pending_install> wave(pending.begin() + offset, pending.begin() + offset + n_wave);
            const install_timing t = install_packed_wave(state, wave, les_io_threads());
            total.n += t.n;
            total.n_th = std::max(total.n_th, t.n_th);
            total.wall_ns += t.wall_ns;
            total.pread_sum_ns += t.pread_sum_ns;
            total.pread_max_ns = std::max(total.pread_max_ns, t.pread_max_ns);
            total.bytes += t.bytes;
        }
        return total;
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
            moe_log("%s #%llu tok=%d layers=%d unique/l=%.0f miss=%d hit=%d pack=%d/%d nth=%d "
                    "pread_wall=%.1fms pread_sum=%.1fms bytes=%.1fMiB pmgmt=%.2fms",
                    cur.n_tokens <= 1 ? "decode" : "prefill",
                    (unsigned long long) idx,
                    cur.n_tokens, cur.n_layers, uniq, cur.miss_sum,
                    cur.unique_sum - cur.miss_sum,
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

ggml_tensor * llama_moe_slot_runtime::build_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer) {
    if (!uses_layer(layer)) {
        return expert_ids;
    }
    return ggml_map_custom1(ctx, expert_ids, map_custom, 1, &pimpl->userdata[(size_t) layer]);
}

void llama_moe_slot_runtime::process(
        int layer,
        const ggml_tensor * expert_ids,
        ggml_tensor * slot_ids) {
    impl & p = *pimpl;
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

    // the stage is judged on the ubatch-level token count, not the rows of this layer: the
    // last layer may collect fewer rows (inp_out_ids), which must not change the phase
    const int32_t n_tokens_ub = p.cur.n_layers > 0 ? p.cur.n_tokens : n_rows;

    // auto mode: bypass the page cache for prefill (large working set), use it for decode
    if (impl::nocache_mode() < 0) {
        const bool want = n_tokens_ub > 1;
        if (p.want_nocache.load(std::memory_order_relaxed) != want) {
            p.want_nocache.store(want, std::memory_order_relaxed);
            p.apply_experts_nocache(want);
        }
    }

    std::lock_guard<std::mutex> lock(state.mutex);

    // Shared bank: all layers are views of the same physical slot tensors, so the mapping of
    // one layer is invalidated by the next layer's reads: clear it on every call. Cross-token
    // reuse comes from the per-layer decode windows (see the window layout in the model code).
    if (p.shared_bank) {
        impl::clear_layer_cache(state);
    }

    std::vector<int32_t> experts;
    {
        const int64_t t0 = now_ns();
        p.read_i32_ids(expert_ids, experts);
        p.readids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }
    const size_t count = experts.size();
    std::vector<int32_t> slots(count);
    std::vector<int32_t> request_index((size_t) p.n_expert, -1);
    int32_t n_unique = 0;
    for (size_t i = 0; i < count; ++i) {
        if (experts[i] < 0 || experts[i] >= p.n_expert) {
            throw std::runtime_error("MoE expert id is out of range");
        }
        if (request_index[(size_t) experts[i]] < 0) {
            request_index[(size_t) experts[i]] = n_unique++;
        }
    }

    const int32_t alloc_lo = 0;
    const int32_t alloc_hi = p.n_slots;
    const auto bank_full = [&]() {
        return std::runtime_error(format(
            "layer %d requires more than %d unique experts in one graph; reduce ubatch or increase --moe-slot-bank",
            layer, alloc_hi - alloc_lo));
    };
    if (n_unique > alloc_hi - alloc_lo) {
        throw bank_full();
    }

    std::vector<impl::pending_install> pending;
    pending.reserve((size_t) std::min((int32_t) p.n_slots, p.n_expert));
    for (size_t pos = 0; pos < count; ++pos) {
        const int32_t expert = experts[pos];
        if (state.expert_to_slot[(size_t) expert] >= 0) {
            slots[pos] = state.expert_to_slot[(size_t) expert];
            continue;
        }
        int32_t slot = -1;
        for (int32_t candidate = alloc_lo; candidate < alloc_hi; ++candidate) {
            if (state.slot_to_expert[(size_t) candidate] == kSlotFree) {
                slot = candidate;
                break;
            }
        }
        if (slot < 0) {
            // LRU eviction among entries not requested in this call
            uint64_t oldest = UINT64_MAX;
            for (int32_t candidate = alloc_lo; candidate < alloc_hi; ++candidate) {
                const int32_t resident = state.slot_to_expert[(size_t) candidate];
                if (resident >= 0 && request_index[(size_t) resident] < 0 &&
                    state.slot_age[(size_t) candidate] < oldest) {
                    oldest = state.slot_age[(size_t) candidate];
                    slot = candidate;
                }
            }
        }
        if (slot < 0) {
            throw bank_full();
        }
        const int32_t evicted = state.slot_to_expert[(size_t) slot];
        if (evicted >= 0) {
            state.expert_to_slot[(size_t) evicted] = kSlotFree;
        }
        state.slot_age[(size_t) slot] = ++state.age;
        state.slot_to_expert[(size_t) slot] = expert;
        state.expert_to_slot[(size_t) expert] = slot;
        slots[pos] = slot;
        pending.push_back({ expert, slot });
    }

    const int64_t t_inst0 = now_ns();
    const impl::install_timing timing = p.install_pending(state, pending);
    p.install_ns.fetch_add(now_ns() - t_inst0, std::memory_order_relaxed);

    // refresh the LRU ages: the later a position in the batch, the newer its entry
    for (size_t i = 0; i < count; ++i) {
        if (slots[i] < 0) {
            throw std::runtime_error("MoE expert was not installed");
        }
        state.slot_age[(size_t) slots[i]] = ++state.age;
    }
    {
        const int64_t t0 = now_ns();
        p.write_i32_ids(slot_ids, slots);
        p.writeids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }

    const int n_tokens = (int) expert_ids->ne[1];
    if (layer == p.first_moe_layer) {
        if (p.cur.n_layers > 0) {
            p.flush_ubatch();
        }
        if (n_tokens <= 1) {
            p.n_decode_step++;
        } else {
            p.n_prefill_ubatch++;
        }
        p.cur.n_tokens = n_tokens;
    }
    p.cur.n_layers++;
    p.cur.unique_sum += n_unique;
    p.cur.miss_sum += timing.n;
    p.cur.n_th = std::max(p.cur.n_th, timing.n_th);
    p.cur.wall_ns += timing.wall_ns;
    p.cur.pread_sum_ns += timing.pread_sum_ns;
    p.cur.bytes += timing.bytes;
    if (layer == p.last_moe_layer) {
        p.flush_ubatch();
    }
}
