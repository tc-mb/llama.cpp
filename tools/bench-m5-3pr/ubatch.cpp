// Compare one logical prompt against independently synchronized calls with identical boundaries.
#include "llama.h"
#ifdef INSPECT_FEAT
#include "llama-model.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void check(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static void run(char ** argv) {
    const std::string mode = argv[1];
    const bool split = mode == "sync";
    const bool full = split || mode == "single" || mode == "standard";
    const int width = std::stoi(argv[4]);
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
#ifdef STANDARD_ONLY
    check(mode == "standard", "mode");
#else
    if (split || mode == "single" || mode == "folded" || mode == "bank" || mode == "bindings") {
        mp.moe_slot_bank = full ? 256 : 16;
        mp.moe_decode_window = full ? 39 : mode == "bank" ? 0 : 12;
        mp.moe_prefill_resident = full ? 32 : 0;
    } else {
        check(mode == "plain" || mode == "standard", "mode");
    }
#endif

    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[2], mp), llama_model_free);
    if (!model && !full && mode != "plain") {
        // The compatibility probe records a loader refusal separately from a completed inference.
        puts("load=rejected");
        return;
    }
    check(model != nullptr, "load");
#ifdef INSPECT_FEAT
    if (!full) {
        for (size_t i = 0; i < model->layers.size(); ++i) {
            const auto & layer = model->layers[i];
            const std::string key = "blk." + std::to_string(i) + ".ffn_down_exps.weight";
            size_t names = 0;
            for (const auto & item : model->tensors_by_name) {
                names += item.first == key;
            }
            fprintf(stderr, "binding layer=%zu names=%zu prefill=%zu window=%zu separate=%d\n", i, names,
                    model->hdmd.rot.count(layer.ffn_down_exps), model->hdmd.rot.count(layer.ffn_down_exps_dec),
                    int(layer.ffn_down_exps_dec != nullptr));
        }
        if (mode == "bindings") {
            return;
        }
    }
#endif
    auto cp = llama_context_default_params();
    cp.n_batch = full ? 4608 : 512;
    cp.n_ubatch = width;
    cp.n_outputs_max = 1;
    cp.n_ctx = full ? 8192 : 512;
    cp.n_threads = cp.n_threads_batch = 4;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    check(ctx && llama_n_batch(ctx.get()) == cp.n_batch && llama_n_ubatch(ctx.get()) == cp.n_ubatch, "batch sizing");

    const auto * vocab = llama_model_get_vocab(model.get());
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::ifstream input(argv[3], std::ios::binary);
    std::string text(std::istreambuf_iterator<char>(input), {});
    // Match the prompt-file handling of llama-completion.
    if (!text.empty() && text.back() == '\n') {
        text.pop_back();
    }
    check(!text.empty(), "prompt");
    std::vector<llama_token> tokens(cp.n_batch);
    int count = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), true, true);
    check(count > 1 && (!full || count > width), "prompt length");
    const auto process = [&](const llama_token * ids, int offset, int n, bool output) {
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
            llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
        check(batch != nullptr, "batch");
        for (int i = 0; i < n; ++i) {
            llama_pos pos = offset + i;
            int idx = llama_batch_ext_add_token(batch.get(), 0, ids[i]);
            check(idx == i && llama_batch_ext_set_pos(batch.get(), idx, &pos), "position");
            check(llama_batch_ext_set_output_logits(batch.get(), idx, output && i == n-1), "output");
        }
        check(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "process");
    };

    int calls = 0;
    for (int offset = 0; offset < count;) {
        int n = split ? std::min(width, count-offset) : count;
        process(tokens.data()+offset, offset, n, offset+n == count);
        if (split) {
            llama_synchronize(ctx.get());
        }
        offset += n;
        ++calls;
    }

    printf("mode=%s tokens=%d width=%d calls=%d vocab=%d\n", mode.c_str(), count, width, calls, n_vocab);
    std::ofstream out(argv[5], std::ios::binary);
    for (int step = 0; step < 16; ++step) {
        const float * logits = llama_get_logits_ith(ctx.get(), -1);
        check(logits && std::all_of(logits, logits+n_vocab, [](float v) { return std::isfinite(v); }), "logits");
        llama_token next = std::max_element(logits, logits+n_vocab)-logits;
        printf("%d\n", next);
        out.write(reinterpret_cast<const char *>(logits), n_vocab*sizeof(float));
        if (step < 15) {
            process(&next, count+step, 1, true);
        }
    }
    out.close();
    check(out.good(), "output file");
}

int main(int argc, char ** argv) {
    if (argc != 6) {
        return 2;
    }
    llama_backend_init();
    int rc = 0;
    try {
        run(argv);
    } catch (const std::exception & e) {
        fprintf(stderr, "probe failed: %s\n", e.what());
        rc = 1;
    }
    llama_backend_free();
    return rc;
}
