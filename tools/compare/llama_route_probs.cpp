#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string_view>
#include <vector>

using Trace = std::map<int, std::vector<float>>;
static const int kExperts = 128;

static bool capture(ggml_tensor * tensor, bool ask, void * user_data) {
    const std::string_view name = ggml_get_name(tensor);
    if (ask) {
        return name.starts_with("ffn_moe_probs_biased-");
    }
    auto & trace = *static_cast<Trace *>(user_data);
    auto & values = trace[std::atoi(name.data() + 21)];
    values.resize(tensor->ne[1] * kExperts);
    if (tensor->type != GGML_TYPE_F32 || tensor->ne[0] != kExperts) {
        std::fprintf(stderr, "Expected contiguous FP32 at %s\n", name.data());
        return false;
    }
    for (int i = 0; i < tensor->ne[1]; ++i) {
        ggml_backend_tensor_get(tensor, values.data() + i * kExperts, i * tensor->nb[1], kExperts * sizeof(float));
    }
    return true;
}

static void dump(const float * data, size_t width) {
    if (!data || std::fwrite(data, sizeof(float), width, stdout) != width) {
        throw std::runtime_error("could not write dump");
    }
}

int main(int argc, char ** argv) try {
    if (argc != 7) {
        throw std::runtime_error("usage: llama_route_probs trace MODEL TOKEN_FILE PREFILL_COUNT THREADS UBATCH");
    }
    const bool tracing = std::string_view(argv[1]) == "trace";
    std::ifstream file(argv[3]);
    std::vector<llama_token> tokens;
    for (llama_token token; file >> token;) {
        tokens.push_back(token);
    }
    const int prefill = std::stoi(argv[4]);
    const int threads = std::stoi(argv[5]);
    const int ubatch = std::stoi(argv[6]);
    if (!file.eof() || prefill < 1 || size_t(prefill) > tokens.size() || threads < 1 || ubatch < 1) {
        throw std::runtime_error("invalid tokens, prefill count, threads, or ubatch");
    }
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    // Use the canonical quantized CPU kernels, rather than backend-specific repacked weights.
    model_params.use_extra_bufts = false;
    auto * model = llama_model_load_from_file(argv[2], model_params);
    if (!model) {
        throw std::runtime_error("model load failed");
    }
    const auto vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const auto width = kExperts;
    const auto layers = llama_model_n_layer(model);
    const auto key = [&](const char * name) {
        char value[32];
        if (llama_model_meta_val_str(model, name, value, sizeof(value)) < 0) {
            throw std::runtime_error(name);
        }
        return std::stoi(value);
    };
    const int start = key("inkling2_loop.loop.start");
    const int end = key("inkling2_loop.loop.end");
    const int passes = key("inkling2_loop.loop.count");
    const int physical = layers - (passes - 1) * (end - start);
    std::vector<int> slots;
    for (int layer = 0; layer < start; ++layer) {
        slots.push_back(layer);
    }
    for (int pass = 0; pass < passes; ++pass) {
        for (int layer = start; layer < end; ++layer) {
            slots.push_back(pass == 0 ? layer : physical + (pass - 1) * (end - start) + layer - start);
        }
    }
    for (int layer = end; layer < physical; ++layer) {
        slots.push_back(layer);
    }

    Trace trace;
    auto params = llama_context_default_params();
    params.n_ctx = uint32_t(tokens.size());
    params.n_batch = ubatch;
    params.n_ubatch = ubatch;
    params.n_threads = params.n_threads_batch = threads;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.type_k = params.type_v = GGML_TYPE_F32;
    if (tracing) {
        params.cb_eval = capture;
        params.cb_eval_user_data = &trace;
    }
    auto * ctx = llama_init_from_model(model, params);
    if (!ctx) {
        throw std::runtime_error("context init failed");
    }
    auto * batch = llama_batch_ext_init(ctx);
    for (size_t pos = 0; pos < tokens.size();) {
        const int count = pos < size_t(prefill) ? std::min(ubatch, prefill - int(pos)) : 1;
        llama_batch_ext_clear(batch);
        trace.clear();
        for (int index = 0; index < count; ++index) {
            const auto entry = llama_batch_ext_add_token(batch, 0, tokens[pos + index]);
            const llama_pos position = int(pos) + index;
            if (entry < 0 || !llama_batch_ext_set_pos(batch, entry, &position) ||
                !llama_batch_ext_set_output_logits(batch, entry, true)) {
                throw std::runtime_error("batch construction failed");
            }
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            throw std::runtime_error("llama_process failed");
        }
        for (int index = 0; index < count; ++index) {
            if (tracing) {
                for (const int slot : slots) {
                    const auto & values = trace.at(slot);
                    if (values.size() != size_t(count) * width) {
                        throw std::runtime_error("unexpected trace tensor shape");
                    }
                    if (std::fwrite(values.data() + index * width, sizeof(float), width, stdout) != size_t(width)) {
                        throw std::runtime_error("could not write expert IDs");
                    }
                }
            } else {
                dump(llama_get_logits_ith(ctx, index), vocab);
            }
        }
        pos += count;
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return std::fflush(stdout) == 0 ? 0 : 1;
} catch (const std::exception & error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
