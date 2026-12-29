#pragma once

#include "llama.h"

#include "llama-impl.h"
#include "llama-arch.h"
#include "llama-hparams.h"
#include "llama-mmap.h"

#include "ggml-cpp.h"

#include <cstddef>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>

// lists of buffer types used for each layer
using buft_list_t = std::vector<std::pair<ggml_backend_dev_t, ggml_backend_buffer_type_t>>;

enum llama_fver {
    GGUF_FILE_VERSION_V1 = 1,
    GGUF_FILE_VERSION_V2 = 2,
    GGUF_FILE_VERSION_V3 = 3,
};

const char * llama_file_version_name(llama_fver version);

struct llama_model_loader {
    // Holds information on a model weight
    struct llama_tensor_weight {
        uint16_t  idx; // source file index
        size_t   offs; // tensor data offset in the original file

        ggml_tensor * tensor;

        llama_tensor_weight(const llama_file * file, uint16_t idx, const struct gguf_context * gguf_ctx, ggml_tensor * tensor) : idx(idx), tensor(tensor) {
            const int tensor_idx = gguf_find_tensor(gguf_ctx,  ggml_get_name(tensor));
            if (tensor_idx < 0) {
                throw std::runtime_error(format("tensor '%s' not found in the model", ggml_get_name(tensor)));
            }

            offs = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, tensor_idx);
            if (offs + ggml_nbytes(tensor) < offs || offs + ggml_nbytes(tensor) > file->size()) {
                throw std::runtime_error(format("tensor '%s' data is not within the file bounds, model is corrupted or incomplete", ggml_get_name(tensor)));
            }
        }
    };

    // custom comparator to sort weights more nicely by layer
    struct weight_name_comparer {
        bool operator()(const std::string & a, const std::string & b) const {
            int a_layer = -1;
            int b_layer = -1;
            sscanf(a.c_str(), "blk.%d.", &a_layer);
            sscanf(b.c_str(), "blk.%d.", &b_layer);
            if (a_layer != b_layer) {
                return a_layer < b_layer;
            }
            return a < b;
        }
    };

    static const int TENSOR_NOT_REQUIRED    = 1 << 0;
    static const int TENSOR_DUPLICATED      = 1 << 1;
    static const int TENSOR_SKIP            = 1 << 2;
    static const int TENSOR_SKIP_IF_VIRTUAL = 1 << 3;
    static const int TENSOR_ALLOW_RESHAPE   = 1 << 4;
    static const int TENSOR_READ_LAZY       = 1 << 5; // read rows on demand instead of loading whole tensor; requires mmap for now
    static const int TENSOR_NO_SCALE        = 1 << 6; // this weight takes no dequantization scale

    int n_kv      = 0;
    int n_tensors = 0;
    int n_created = 0;

    // number of the tensors above that were synthesized (not present in the GGUF, e.g. routed
    // experts stripped from an LES file and rebuilt from the layout manifest)
    int n_created_synthesized = 0;

    // context of the last tensor created by create_tensor()/create_tensor_alloc()
    struct ggml_context * last_create_ctx = nullptr;
    // context of the routed expert tensors, captured by virtualize_expert_tensor()
    struct ggml_context * expert_ctx = nullptr;

    uint64_t n_elements = 0;
    size_t   n_bytes    = 0;

    bool use_mmap = false;
    bool use_direct_io = false;
    bool check_tensors;
    bool no_alloc;
    bool load_mtp;

    // handle TENSOR_READ_LAZY
    // use case: keep PLE / engrams embd tensors on disk, read them on demand
    struct lazy_read {
        // set by the caller before the create_tensor() calls
        enum llama_lazy_mode mode = LLAMA_LAZY_MODE_OFF;

        // decide whether this tensor is read lazily
        // pass w to also record it, or nullptr to only ask
        bool add(const std::string & name, const ggml_tensor * t, const llama_tensor_weight * w);

        bool any() const {
            return !ranges.empty();
        }

        bool has(const ggml_tensor * t) const {
            return tensors.count(ggml_get_name(t)) > 0;
        }

        const llama_mmap::ranges & for_file(uint32_t idx) const {
            static const llama_mmap::ranges none;

            const auto it = ranges.find(idx);
            return it == ranges.end() ? none : it->second;
        }

        size_t n_bytes() const {
            size_t res = 0;
            for (const auto & it : ranges) {
                for (const auto & range : it.second) {
                    res += range.second - range.first;
                }
            }
            return res;
        }

        // lazy tensors are gathered on the host, so no offload setting applies to them
        static ggml_backend_buffer_type_t buft();

    private:
        std::map<uint32_t, llama_mmap::ranges> ranges;
        std::set<std::string>                  tensors;
    } lazy;

    llama_files files;
    llama_ftype ftype;
    llama_fver  fver;

    llama_mmaps mappings;

    std::map<std::string, llama_tensor_weight, weight_name_comparer> weights_map;

    // LES packed expert layout: a carrier tensor that holds the routed experts of one layer
    struct llama_moe_region {
        uint16_t idx;    // source file index
        size_t   offs;   // tensor data offset in the original file
        size_t   nbytes;
    };
    // carriers taken out of weights_map by take_expert_region()
    std::map<std::string, llama_moe_region> moe_regions;
    // offset of the first carrier, (size_t) -1 if none
    size_t moe_region_begin = (size_t) -1;

    // create_packed_carrier(): carrier tensor -> the context it was created in
    std::map<const struct ggml_tensor *, struct ggml_context *> packed_carrier_ctx;

    std::unordered_map<std::string, llama_model_kv_override> kv_overrides;
    const llama_model_tensor_buft_override * tensor_buft_overrides;

    gguf_context_ptr metadata_ptr;
    struct gguf_context * metadata; // either metadata_ptr.get() or externally set
    llama_model_set_tensor_data_t set_tensor_data;
    void * set_tensor_data_ud;
    std::vector<ggml_context_ptr> contexts;

    std::string arch_name;
    LLM_KV      llm_kv    = LLM_KV(LLM_ARCH_UNKNOWN);

    size_t size_done = 0;
    size_t size_data = 0;
    std::vector<std::pair<size_t, size_t>> mmaps_used;

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };

    // lazy tensors need dedicated context
    struct ctx_key {
        ggml_backend_buffer_type_t buft;
        bool lazy;
    };

    struct ctx_key_comparator {
        bool operator()(const ctx_key & lhs, const ctx_key & rhs) const {
            if (lhs.lazy != rhs.lazy) {
                return lhs.lazy < rhs.lazy;
            }
            return strcmp(ggml_backend_buft_name(lhs.buft), ggml_backend_buft_name(rhs.buft)) < 0;
        }
    };

    std::map<ctx_key, ggml_context_ptr, ctx_key_comparator> ctx_map;

    // buffer types of the matmul weights, their scales are placed with them
    std::unordered_map<std::string, ggml_backend_buffer_type_t> matmul_weight_bufts;

    // track tensors that had to be moved for debugging:
    size_t n_tensors_moved = 0;
    std::string first_tensor_moved_name;
    std::string first_tensor_moved_type_name;
    ggml_backend_buffer_type_t first_moved_from_buft = nullptr;
    ggml_backend_buffer_type_t first_moved_to_buft = nullptr;

    llama_model_loader(
        struct gguf_context * metadata,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & fname,
        std::vector<std::string> & splits, // optional, only need if the split does not follow naming scheme
        FILE * file,
        llama_load_mode load_mode,
        bool check_tensors,
        bool no_alloc,
        bool load_mtp,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p);

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    get_arr_n(const std::string & key, T & result, bool required = true);

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    get_arr_n(enum llm_kv kid, T & result, bool required = true);

    template<typename T>
    bool get_arr(const std::string & key, std::vector<T> & result, bool required = true);

    template<typename T, size_t N_MAX>
    bool get_arr(const std::string & key, std::array<T, N_MAX> & result, bool required = true);

    template<typename T>
    bool get_arr(enum llm_kv kid, T & result, bool required = true);

    template<typename T>
    bool get_key(const std::string & key, T & result, bool required = true);

    template<typename T>
    bool get_key(enum llm_kv kid, T & result, bool required = true);

    template<typename T, size_t N_MAX>
    bool get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, bool required = true);

    template<typename T>
    bool get_key_or_arr(enum llm_kv kid, T & result, uint32_t n, bool required = true);

    bool get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required = true);

    std::string get_arch_name() const;

    enum llm_arch get_arch() const;

    const llama_tensor_weight * get_weight(const char * name) const;

    const llama_tensor_weight & require_weight(const char * name) const;

    struct ggml_tensor * get_tensor_meta(const char * name) const;

    struct ggml_tensor * require_tensor_meta(const std::string & name) const;

    const struct ggml_tensor * check_tensor_dims(
            const std::string & name,
            const std::vector<int64_t> & ne,
            bool required,
            bool allow_reshape) const;

    // Get (or create) the ggml context that holds the tensor metadata for this buffer type.
    struct ggml_context * ctx_for_buft(const llama_hparams & hparams, ggml_backend_buffer_type_t buft, bool is_lazy = false);

    struct ggml_tensor * create_tensor(
        const llama_hparams & hparams, const buft_list_t * buft_list_cpu, const buft_list_t * buft_list_input, const buft_list_t * buft_list_output,
        const buft_list_t * buft_list_layer, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);

    // Create an empty tensor on the given buft; it does not come from the GGUF and is not added
    // to weights_map (so load_all_data() leaves it alone). Used to synthesize routed experts
    // that are stored in the LES expert region and filled by the slot runtime.
    struct ggml_tensor * create_tensor_alloc(
        const llama_hparams & hparams,
        ggml_backend_buffer_type_t buft,
        const std::string & name,
        const std::initializer_list<int64_t> & ne,
        enum ggml_type type);

    // Change an expert tensor from n_expert to n_slots slots (ne[2]) and drop it from
    // weights_map, so the slot runtime owns its contents.
    void virtualize_expert_tensor(
        struct ggml_tensor * tensor,
        int64_t n_expert,
        int64_t n_slots,
        enum ggml_type experts_type,
        size_t bytes_per_expert);

    // Make dst a view of src so that the backend allocates only src.
    void alias_expert_slot_tensor(struct ggml_tensor * dst, struct ggml_tensor * src);

    // Create a new tensor (metadata only) that is a view of `n_slots` consecutive expert slots
    // of `base`, starting at `slot_offset`. The tensor gets its data pointer when the base is
    // allocated.
    struct ggml_tensor * window_expert_slot_tensor(
        const char * name,
        struct ggml_tensor * base,
        int64_t slot_offset,
        int64_t n_slots,
        size_t bytes_per_expert);

    void done_getting_tensors(bool partial = false) const;

    // LES packed expert layout: take a carrier tensor out of weights_map, so that
    // load_all_data() and the mapping range do not cover the expert region.
    // Returns nullptr if no such tensor exists.
    const llama_moe_region * take_expert_region(const char * name);

    // offset of the expert region (the first carrier taken by take_expert_region()),
    // (size_t) -1 if none
    size_t expert_region_offset() const;

    // LES packed expert layout: create the tensor that carries the expert bytes of one
    // layer (`blk.N.moe_exps_packed.weight`). It stays in weights_map, so the load
    // places it where a standard expert tensor of `expert_type` / `expert_ne` would go.
    struct ggml_tensor * create_packed_carrier(
        const llama_hparams & hparams, const buft_list_t * buft_list_layer, const std::string & name,
        enum ggml_type expert_type, const std::initializer_list<int64_t> & expert_ne);

    // A typed 3-D view of one expert family inside a packed carrier: `ne` = {cols, rows,
    // n_expert}, rows contiguous, experts `expert_stride` bytes apart starting at
    // `offset_in_expert`. Created in the carrier's context; it gets its data pointer from
    // the carrier when the carrier is allocated.
    struct ggml_tensor * packed_expert_view(
        struct ggml_tensor * carrier, const std::string & name, enum ggml_type type,
        const std::initializer_list<int64_t> & ne,
        size_t offset_in_expert, size_t expert_stride);

    // prefetch_limit: only prefetch the file prefix up to this offset; the rest is
    // marked lazy so that it is not populated at load time. (size_t) -1 = whole file.
    void init_mappings(bool prefetch = true, llama_mlocks * mlock_mmaps = nullptr,
                       size_t prefetch_limit = (size_t) -1);

    // byte range within a mapped file
    struct mapping_range {
        size_t first; // inclusive
        size_t last;  // exclusive
    };

    // sorted, non-overlapping ranges of file 'idx' that back the tensors of 'ctx'
    // ranges owned by other contexts are excluded, so that a buffer wrapping them won't pin
    // data that this context never reads (lazy tensors, -cmoe tensors, ...)
    std::vector<mapping_range> get_mapping_ranges(uint32_t idx, ggml_context * ctx) const;

    // release a weight's mmap pages
    void unmap_weight(const llama_tensor_weight & w) const;

    // read a byte range of a weight's data
    // with mmap, returns a pointer into the mapping, otherwise reads into buf and returns buf
    const void * load_data_range(const llama_tensor_weight & w, size_t offs, size_t size, void * buf) const;

    // Returns false if cancelled by progress_callback
    bool load_all_data(
            struct ggml_context * ctx,
            std::vector<ggml_backend_buffer_t> & bufs,
            llama_mlocks * lmlocks,
            llama_progress_callback progress_callback,
            void * progress_callback_user_data);

    std::string ftype_name() const;

    void print_info() const;
};
