#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static std::string read_text(const std::string & path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("could not open " + path);
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

static void write_floats(const std::string & path, const float * data, size_t count) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(count * sizeof(float)));
    if (!file) {
        throw std::runtime_error("could not write " + path);
    }
}

static void write_ids(const std::string & path, const std::vector<long long> & ids) {
    std::ofstream file(path);
    for (size_t i = 0; i < ids.size(); ++i) {
        file << (i ? " " : "") << ids[i];
    }
    file << '\n';
    if (!file) {
        throw std::runtime_error("could not write " + path);
    }
}

int main(int argc, char ** argv) try {
    if (argc != 7) {
        throw std::runtime_error("usage: llama_mtmd_logits TEXT_MODEL MMPROJ IMAGE PROMPT_FILE STEPS OUT_PREFIX");
    }
    const std::string model_path = argv[1];
    const std::string mmproj_path = argv[2];
    const std::string image_path = argv[3];
    const std::string prompt = read_text(argv[4]);
    const int steps = std::stoi(argv[5]);
    const std::string prefix = argv[6];

    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(model_path.c_str(), model_params), llama_model_free);
    if (!model) {
        throw std::runtime_error("could not load " + model_path);
    }
    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));

    mtmd_context_params ctx_params = mtmd_context_params_default();
    ctx_params.use_gpu = false;
    ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    ctx_params.warmup = false;
    ctx_params.n_threads = threads;
    mtmd::context_ptr mctx(mtmd_init_from_file(mmproj_path.c_str(), model.get(), ctx_params));
    if (!mctx) {
        throw std::runtime_error("could not load " + mmproj_path);
    }
    const bool has_image = image_path != "-";
    mtmd_helper_bitmap_wrapper wrapper = {};
    if (has_image) {
        wrapper = mtmd_helper_bitmap_init_from_file(
            mctx.get(), image_path.c_str(), false, mtmd_helper_init_opt_default());
    }
    mtmd::bitmap_ptr bitmap(wrapper.bitmap);
    std::unique_ptr<mtmd_helper_video, decltype(&mtmd_helper_video_free)> video(
        wrapper.video_ctx, mtmd_helper_video_free);
    if (has_image && !bitmap) {
        throw std::runtime_error("could not decode " + image_path);
    }

    mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    const mtmd_input_text text = {prompt.c_str(), prompt.size(), false, true};
    const mtmd_bitmap * bitmaps[1] = {bitmap.get()};
    if (mtmd_tokenize(mctx.get(), chunks.get(), &text, bitmaps, has_image ? 1 : 0) != 0) {
        throw std::runtime_error("mtmd_tokenize failed");
    }
    std::vector<long long> layout;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks.get(), i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t count = 0;
            const llama_token * tokens = mtmd_input_chunk_get_tokens_text(chunk, &count);
            layout.insert(layout.end(), tokens, tokens + count);
        } else {
            layout.insert(layout.end(), mtmd_input_chunk_get_n_tokens(chunk), -1);
        }
    }
    write_ids(prefix + ".layout.txt", layout);

    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = static_cast<uint32_t>(layout.size() + steps + 16);
    context_params.n_batch = 512;
    context_params.n_ubatch = 512;
    context_params.n_threads = threads;
    context_params.n_threads_batch = threads;
    context_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> lctx(
        llama_init_from_model(model.get(), context_params), llama_free);
    if (!lctx) {
        throw std::runtime_error("could not create a llama context");
    }
    llama_pos n_past = 0;
    if (mtmd_helper_eval_chunks(mctx.get(), lctx.get(), chunks.get(), 0, 0, 512, true, &n_past) != 0) {
        throw std::runtime_error("mtmd_helper_eval_chunks failed");
    }
    std::vector<float> rows;
    std::vector<long long> greedy;
    for (int step = 0; step <= steps; ++step) {
        const float * logits = llama_get_logits_ith(lctx.get(), -1);
        if (!logits) {
            throw std::runtime_error("no logits");
        }
        rows.insert(rows.end(), logits, logits + n_vocab);
        if (step == steps) {
            break;
        }
        llama_token next = static_cast<llama_token>(std::max_element(logits, logits + n_vocab) - logits);
        greedy.push_back(next);
        llama_batch batch = llama_batch_get_one(&next, 1);
        if (llama_decode(lctx.get(), batch) != 0) {
            throw std::runtime_error("llama_decode failed");
        }
    }
    write_floats(prefix + ".logits.f32", rows.data(), rows.size());
    write_ids(prefix + ".greedy.txt", greedy);
    std::fprintf(stderr, "tokens %zu vocab %d steps %d\n", layout.size(), n_vocab, steps);
    return 0;
} catch (const std::exception & error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
