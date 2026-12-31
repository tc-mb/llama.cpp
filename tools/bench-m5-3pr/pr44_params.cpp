#include "common.h"
#include "speculative.h"

#include <cstdio>

int main() {
    for (bool mtp : { false, true }) {
        for (bool standalone : { false, true }) {
            common_params p;
            p.model.path = "target.gguf";
            p.moe_slot_bank = 256;
            p.moe_decode_window = 39;
            p.moe_prefill_resident = 32;
            if (standalone) {
                p.speculative.draft.mparams.path = "draft.gguf";
            }
            p.speculative.types = { mtp ? COMMON_SPECULATIVE_TYPE_DRAFT_MTP : COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
            if (!standalone && !mtp) {
                p.speculative.types.clear();
            }
            auto draft = common_base_params_to_speculative(p);
            auto d = common_model_params_to_llama(draft);
            auto t = common_model_params_to_llama(p);
            printf("standalone=%d mtp=%d target=%d/%d/%d draft=%d/%d/%d load_mtp=%d\n",
                   standalone, mtp, t.moe_slot_bank, t.moe_decode_window, t.moe_prefill_resident,
                   d.moe_slot_bank, d.moe_decode_window, d.moe_prefill_resident, d.load_mtp);
            if (t.moe_slot_bank != 256 || t.moe_decode_window != 39 || t.moe_prefill_resident != 32 ||
                d.moe_slot_bank != (standalone ? 0 : 256) || d.moe_decode_window != (standalone ? 0 : 39) ||
                d.moe_prefill_resident != (standalone ? 0 : 32) || d.load_mtp != mtp ||
                draft.model.path != (standalone ? "draft.gguf" : "target.gguf")) {
                return 1;
            }
        }
    }
    return 0;
}
