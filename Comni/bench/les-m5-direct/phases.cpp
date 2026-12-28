// Exercise repeated prefill / decode transitions in a single context without a server.
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 7) {
        return 1;
    }
    const int window = std::atoi(argv[2]);
    if (window != 32 && window != 48 && window != 64 && window != 80) {
        return 1;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.use_extra_bufts = false;
    mp.moe_slot_bank = 256;
    mp.moe_decode_window = window;
    mp.moe_prefill_resident = 32;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 2;
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        return 3;
    }
    auto * batch = llama_batch_ext_init(ctx);
    auto * sampler = llama_sampler_init_greedy();
    auto * vocab = llama_model_get_vocab(model);
    llama_pos pos = 0;
    for (int turn = 3; turn < argc; ++turn) {
        std::ifstream file(argv[turn]);
        std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        if (text.empty()) {
            return 4;
        }
        std::vector<llama_token> tokens(512);
        int n = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), 512, turn == 3, true);
        if (n <= 1 || n > 512) {
            return 5;
        }
        tokens.resize(n);
        for (int step = 0; step < 128; ++step) {
            llama_batch_ext_clear(batch);
            for (auto token : tokens) {
                const int idx = llama_batch_ext_add_token(batch, 0, token);
                llama_batch_ext_set_pos(batch, idx, &pos);
                ++pos;
            }
            llama_batch_ext_set_output_logits(batch, (int) tokens.size() - 1, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
                return 6;
            }
            const auto next = llama_sampler_sample(sampler, ctx, -1);
            std::printf("%d %d %d\n", turn - 2, step, next);
            tokens.assign(1, next);
        }
        // Commit the final generated token to the same context before the next prompt.
        if (turn + 1 < argc) {
            llama_batch_ext_clear(batch);
            const int idx = llama_batch_ext_add_token(batch, 0, tokens[0]);
            llama_batch_ext_set_pos(batch, idx, &pos);
            ++pos;
            llama_batch_ext_set_output_logits(batch, 0, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
                return 7;
            }
        }
    }
    llama_batch_ext_free(batch);
    llama_sampler_free(sampler);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
