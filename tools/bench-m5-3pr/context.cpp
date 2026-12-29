// Run two independent sequences on the same LES model. No model content is printed.
#include "llama.h"
#include "llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <vector>

using model_ptr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using ctx_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;

static void require(bool ok, const char * what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

static model_ptr load(const char * path, bool plan) {
    auto p = llama_model_default_params();
    p.n_gpu_layers = 99;
    p.moe_slot_bank = 256;
    p.moe_decode_window = 12;
    p.moe_prefill_resident = 8;
    p.no_alloc = plan;
    model_ptr model(llama_model_load_from_file(path, p), llama_model_free);
    require(model != nullptr, "model load");
    return model;
}

static ctx_ptr create(llama_model * model) {
    auto p = llama_context_default_params();
    p.n_ctx = 512;
    p.n_batch = p.n_ubatch = 128;
    p.n_threads = p.n_threads_batch = 4;
    ctx_ptr ctx(llama_init_from_model(model, p), llama_free);
    require(ctx && llama_get_model(ctx.get()) == model, "context creation");
    return ctx;
}

static size_t memory(llama_context * ctx, const char * name) {
    llama_memory_breakdown_data total;
    for (const auto & item : llama_get_memory_breakdown(ctx)) {
        total.model   += item.second.model;
        total.context += item.second.context;
        total.compute += item.second.compute;
    }
    printf("name=%s model=%zu context=%zu compute=%zu\n", name, total.model, total.context, total.compute);
    fflush(stdout);
    return total.context;
}

using tokens = std::vector<llama_token>;
static tokens prompt(const llama_vocab * vocab, const char * path) {
    std::ifstream f(path, std::ios::binary);
    std::string text(std::istreambuf_iterator<char>(f), {});
    require(!text.empty(), "missing input");
    tokens result(256);
    int n = llama_tokenize(vocab, text.data(), text.size(), result.data(), result.size(), true, true);
    require(n > 1 && n <= 128, "prompt length");
    result.resize(n);
    return result;
}

struct trace {
    tokens ids;
    std::vector<std::vector<float>> logits;
    double max_delta = 0;
    size_t checked = 0;
};

static void step(llama_context * ctx, int size, tokens & input, trace & ref, int index) {
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx), llama_batch_ext_free);
    require(batch != nullptr, "batch");
    llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1;
    int last = -1;
    for (llama_token id : input) {
        last = llama_batch_ext_add_token(batch.get(), 0, id);
        require(last >= 0 && llama_batch_ext_set_pos(batch.get(), last, &pos), "token position");
        ++pos;
    }
    require(llama_batch_ext_set_output_logits(batch.get(), last, true), "output");
    require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode");
    const auto * scores = llama_get_logits_ith(ctx, -1);
    require(scores != nullptr, "no logits");
    llama_token best = std::max_element(scores, scores + size) - scores;
    if (index < 0) {
        ref.ids.push_back(best);
        ref.logits.emplace_back(scores, scores+size);
    } else {
        require(best == ref.ids.at(index), "token differs from standalone run");
        for (int i = 0; i < size; ++i) {
            double delta = std::abs(double(scores[i]) - ref.logits.at(index)[i]);
            require(std::isfinite(delta), "invalid logits");
            ref.max_delta = std::max(delta, ref.max_delta);
        }
        ref.checked += size;
    }
    input.assign(1, best);
}

static trace reference(llama_model * model, int size, tokens input, int count) {
    auto ctx = create(model);
    trace ref;
    for (int i = 0; i < count; ++i) {
        step(ctx.get(), size, input, ref, -1);
    }
    return ref;
}

static void check_contexts(char ** args) {
    size_t estimate;
    {
        auto model = load(args[1], true);
        auto ctx = create(model.get());
        estimate = memory(ctx.get(), "plan");
    }
    auto model = load(args[1], false);
    auto * vocab = llama_model_get_vocab(model.get());
    int size = llama_vocab_n_tokens(vocab);
    tokens a = prompt(vocab, args[2]);
    tokens b = prompt(vocab, args[3]);
    require(a != b, "identical inputs");
    printf("prompts=%zu,%zu vocab=%d\n", a.size(), b.size(), size);
    auto ref_a = reference(model.get(), size, a, 24);
    auto ref_b = reference(model.get(), size, b, 16);
    require(!std::equal(ref_b.ids.begin(), ref_b.ids.end(), ref_a.ids.begin()), "identical outputs");

    auto left = create(model.get());
    const size_t bytes = memory(left.get(), "left");
    require(bytes == estimate, "context differs from allocation plan");
    for (int i = 0; i < 4; ++i) {
        step(left.get(), size, a, ref_a, i);
    }
    {
        auto right = create(model.get());
        require(memory(right.get(), "right") == bytes, "different context sizes");
        for (int i = 0; i < 16; ++i) {
            step(right.get(), size, b, ref_b, i);
            step(left.get(), size, a, ref_a, i+4);
        }
    }
    for (int i = 20; i < 24; ++i) {
        step(left.get(), size, a, ref_a, i);
    }
    require(ref_a.checked+ref_b.checked == size_t(size)*40, "missing logits");
    printf("tokens=40 matched=40 checked=%zu max_delta_a=%.9g max_delta_b=%.9g after_free=4\n",
            ref_a.checked+ref_b.checked, ref_a.max_delta, ref_b.max_delta);
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        return 2;
    }
    llama_backend_init();
    int result = 0;
    try {
        check_contexts(argv);
    } catch (const std::exception & e) {
        fprintf(stderr, "check failed: %s\n", e.what());
        result = 1;
    }
    llama_backend_free();
    return result;
}
