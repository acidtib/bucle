#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "mtmd-image.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

static double elapsed(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

static std::string json_string(const std::string & value) {
    std::string out = "\"";
    for (unsigned char c : value) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    out += '"';
    return out;
}

static const void * meta_array(const gguf_context * gguf, const char * key, gguf_type type, size_t min_count) {
    const int64_t id = gguf_find_key(gguf, key);
    if (id < 0) {
        throw std::runtime_error(std::string("missing metadata: ") + key);
    }
    if (gguf_get_arr_type(gguf, id) != type) {
        throw std::runtime_error(std::string("wrong array type: ") + key);
    }
    if (gguf_get_arr_n(gguf, id) < min_count) {
        throw std::runtime_error(std::string("short array: ") + key);
    }
    return gguf_get_arr_data(gguf, id);
}

static uint32_t meta_u32(const gguf_context * gguf, const char * key) {
    const int64_t id = gguf_find_key(gguf, key);
    if (id < 0) {
        throw std::runtime_error(std::string("missing metadata: ") + key);
    }
    if (gguf_get_kv_type(gguf, id) != GGUF_TYPE_UINT32) {
        throw std::runtime_error(std::string("wrong type: ") + key);
    }
    return gguf_get_val_u32(gguf, id);
}

static void write_floats(const std::string & path, const float * data, size_t count) {
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("could not open " + path);
    }
    file.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(count * sizeof(float)));
    if (!file) {
        throw std::runtime_error("could not write " + path);
    }
}

int main(int argc, char ** argv) try {
    if (argc != 5) {
        throw std::runtime_error("usage: llama_mtmd_dump TEXT_MODEL MMPROJ IMAGE OUT_PREFIX");
    }
    const std::string model_path = argv[1];
    const std::string mmproj_path = argv[2];
    const std::string image_path = argv[3];
    const std::string prefix = argv[4];
    const Clock::time_point total_start = Clock::now();

    if (sizeof(float) != 4 || !std::numeric_limits<float>::is_iec559) {
        throw std::runtime_error("float32 is not available");
    }
    const uint16_t endian_probe = 1;
    if (*reinterpret_cast<const uint8_t *>(&endian_probe) != 1) {
        throw std::runtime_error("this tool writes little-endian dumps and needs a little-endian host");
    }

    gguf_init_params gguf_params = {};
    gguf_params.no_alloc = true;
    gguf_params.ctx = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_from_file(mmproj_path.c_str(), gguf_params), gguf_free);
    if (!gguf) {
        throw std::runtime_error("could not read " + mmproj_path);
    }
    const int64_t projector_id = gguf_find_key(gguf.get(), "clip.vision.projector_type");
    if (projector_id < 0 || std::string(gguf_get_val_str(gguf.get(), projector_id)) != "inkling2v") {
        throw std::runtime_error("mmproj projector is not inkling2v");
    }
    const int32_t patch_size = static_cast<int32_t>(meta_u32(gguf.get(), "clip.vision.patch_size"));
    const int32_t n_merge = static_cast<int32_t>(meta_u32(gguf.get(), "clip.vision.spatial_merge_size"));
    if (patch_size <= 0 || n_merge <= 0) {
        throw std::runtime_error("invalid patch size or merge size");
    }
    const int32_t align = patch_size * n_merge;
    float mean[3] = {};
    float std[3] = {};
    const float * mean_data = static_cast<const float *>(meta_array(gguf.get(), "clip.vision.image_mean", GGUF_TYPE_FLOAT32, 3));
    const float * std_data = static_cast<const float *>(meta_array(gguf.get(), "clip.vision.image_std", GGUF_TYPE_FLOAT32, 3));
    for (int i = 0; i < 3; ++i) {
        mean[i] = mean_data[i];
        std[i] = std_data[i];
    }
    gguf.reset();

    const Clock::time_point load_start = Clock::now();
    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    model_params.use_extra_bufts = false;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(model_path.c_str(), model_params), llama_model_free);
    if (!model) {
        throw std::runtime_error("could not load text model vocabulary from " + model_path);
    }
    const int32_t n_embd = llama_model_n_embd_inp(model.get());
    if (n_embd <= 0) {
        throw std::runtime_error("text model has no input embedding width");
    }
    const double load_seconds = elapsed(load_start, Clock::now());

    mtmd_context_params ctx_params = mtmd_context_params_default();
    ctx_params.use_gpu = false;
    ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    ctx_params.print_timings = true;
    ctx_params.warmup = false;
    const unsigned int hardware_threads = std::thread::hardware_concurrency();
    ctx_params.n_threads = static_cast<int>(std::max(1u, hardware_threads));
    const Clock::time_point init_start = Clock::now();
    mtmd::context_ptr ctx(mtmd_init_from_file(mmproj_path.c_str(), model.get(), ctx_params));
    if (!ctx) {
        throw std::runtime_error("could not load mmproj " + mmproj_path);
    }
    if (!mtmd_support_vision(ctx.get())) {
        throw std::runtime_error("mmproj has no vision encoder");
    }
    const double init_seconds = elapsed(init_start, Clock::now());

    const Clock::time_point decode_start = Clock::now();
    mtmd_helper_bitmap_wrapper wrapper = mtmd_helper_bitmap_init_from_file(
        ctx.get(), image_path.c_str(), false, mtmd_helper_init_opt_default());
    mtmd::bitmap_ptr bitmap(wrapper.bitmap);
    std::unique_ptr<mtmd_helper_video, decltype(&mtmd_helper_video_free)> video(
        wrapper.video_ctx, mtmd_helper_video_free);
    if (!bitmap || !mtmd_bitmap_get_data(bitmap.get())) {
        throw std::runtime_error("could not decode image " + image_path);
    }
    const int32_t width = static_cast<int32_t>(mtmd_bitmap_get_nx(bitmap.get()));
    const int32_t height = static_cast<int32_t>(mtmd_bitmap_get_ny(bitmap.get()));
    if (width <= 0 || height <= 0) {
        throw std::runtime_error("decoded image has invalid size");
    }
    const double decode_seconds = elapsed(decode_start, Clock::now());

    mtmd_image_u8 image;
    image.set_size({width, height}, false);
    const unsigned char * image_data = mtmd_bitmap_get_data(bitmap.get());
    image.cpy_buf(std::vector<uint8_t>(image_data, image_data + mtmd_bitmap_get_n_bytes(bitmap.get())));

    mtmd_hparams hparams;
    hparams.patch_size = patch_size;
    hparams.n_merge = n_merge;
    hparams.image_max_pixels = 4096 * align * align;
    for (int i = 0; i < 3; ++i) {
        hparams.image_mean[i] = mean[i];
        hparams.image_std[i] = std[i];
    }
    const Clock::time_point preprocess_start = Clock::now();
    mtmd_image_preprocessor_inkling2v preprocessor(hparams);
    mtmd_image_preproc_out preprocessed = preprocessor.preprocess(image);
    if (preprocessed.entries.size() != 1) {
        throw std::runtime_error("expected one preprocessed image entry");
    }
    const mtmd_image_f32 & pixels = preprocessed.entries[0];
    const int32_t preprocessed_nx = pixels.nx();
    const int32_t preprocessed_ny = pixels.ny();
    const double preprocess_seconds = elapsed(preprocess_start, Clock::now());
    if (pixels.is_placeholder()) {
        throw std::runtime_error("preprocessed image is a placeholder");
    }

    const std::string marker = mtmd_default_marker();
    const mtmd_input_text input_text = {marker.c_str(), marker.size(), false, false};
    mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    const mtmd_bitmap * bitmaps[1] = {bitmap.get()};
    const Clock::time_point tokenize_start = Clock::now();
    const int32_t tokenize_status = mtmd_tokenize(ctx.get(), chunks.get(), &input_text, bitmaps, 1);
    if (tokenize_status != 0) {
        throw std::runtime_error("mtmd_tokenize failed with code " + std::to_string(tokenize_status));
    }
    const mtmd_input_chunk * image_chunk = nullptr;
    const size_t n_input_chunks = mtmd_input_chunks_size(chunks.get());
    for (size_t i = 0; i < n_input_chunks; ++i) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks.get(), i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            image_chunk = chunk;
            break;
        }
    }
    if (!image_chunk) {
        throw std::runtime_error("prompt marker produced no image chunk");
    }
    const size_t n_tokens = mtmd_input_chunk_get_n_tokens(image_chunk);
    const double tokenize_seconds = elapsed(tokenize_start, Clock::now());
    if (preprocessed_nx % align != 0 || preprocessed_ny % align != 0) {
        throw std::runtime_error("preprocessed size is not a multiple of the token stride");
    }
    const int32_t grid_nx = preprocessed_nx / align;
    const int32_t grid_ny = preprocessed_ny / align;
    if (n_tokens != static_cast<size_t>(grid_nx) * static_cast<size_t>(grid_ny)) {
        throw std::runtime_error("token count does not match the token grid");
    }

    const Clock::time_point encode_start = Clock::now();
    if (mtmd_encode_chunk(ctx.get(), image_chunk) != 0) {
        throw std::runtime_error("mtmd_encode_chunk failed");
    }
    const float * embedding = mtmd_get_output_embd(ctx.get());
    if (!embedding) {
        throw std::runtime_error("mtmd_get_output_embd returned null");
    }
    const double encode_seconds = elapsed(encode_start, Clock::now());

    const Clock::time_point write_start = Clock::now();
    const std::string embd_path = prefix + ".embd.f32";
    const std::string pixels_path = prefix + ".pixels.f32";
    const std::string json_path = prefix + ".json";
    write_floats(embd_path, embedding, n_tokens * static_cast<size_t>(n_embd));
    write_floats(pixels_path, pixels.get_ro_buf().data(), pixels.n_elements());

    const std::string pixels_layout = "row-major [ny, nx, 3] RGB float32 little-endian, (byte/255 - mean) / std, "
                                      "right and bottom padding filled with -1 before normalization";

    std::ofstream json(json_path);
    if (!json) {
        throw std::runtime_error("could not open " + json_path);
    }
    const double total_seconds = elapsed(total_start, Clock::now());
    json << "{\n";
    json << "  \"image\": " << json_string(image_path) << ",\n";
    json << "  \"mmproj\": " << json_string(mmproj_path) << ",\n";
    json << "  \"width\": " << width << ",\n";
    json << "  \"height\": " << height << ",\n";
    json << "  \"preprocessed_nx\": " << preprocessed_nx << ",\n";
    json << "  \"preprocessed_ny\": " << preprocessed_ny << ",\n";
    json << "  \"n_tokens\": " << n_tokens << ",\n";
    json << "  \"n_embd\": " << n_embd << ",\n";
    json << "  \"token_grid_nx\": " << grid_nx << ",\n";
    json << "  \"token_grid_ny\": " << grid_ny << ",\n";
    json << "  \"embd_file\": " << json_string(embd_path) << ",\n";
    json << "  \"embd_layout\": \"row-major [n_tokens, n_embd] float32 little-endian\",\n";
    json << "  \"pixels_file\": " << json_string(pixels_path) << ",\n";
    json << "  \"pixels_layout\": " << json_string(pixels_layout) << ",\n";
    json << "  \"image_mean\": [" << mean[0] << ", " << mean[1] << ", " << mean[2] << "],\n";
    json << "  \"image_std\": [" << std[0] << ", " << std[1] << ", " << std[2] << "],\n";
    json << "  \"timing_seconds\": {\n";
    json << "    \"load_text\": " << load_seconds << ",\n";
    json << "    \"init_mtmd\": " << init_seconds << ",\n";
    json << "    \"decode\": " << decode_seconds << ",\n";
    json << "    \"preprocess\": " << preprocess_seconds << ",\n";
    json << "    \"tokenize\": " << tokenize_seconds << ",\n";
    json << "    \"encode\": " << encode_seconds << ",\n";
    json << "    \"write\": " << elapsed(write_start, Clock::now()) << ",\n";
    json << "    \"total\": " << total_seconds << "\n";
    json << "  }\n";
    json << "}\n";
    if (!json) {
        throw std::runtime_error("could not write " + json_path);
    }

    std::fprintf(stderr,
        "image %s decoded %dx%d preprocessed %dx%d tokens %zu grid %dx%d embd %d "
        "load %.3fs init %.3fs decode %.3fs preprocess %.3fs tokenize %.3fs encode %.3fs total %.3fs\n",
        image_path.c_str(), width, height, preprocessed_nx, preprocessed_ny, n_tokens, grid_nx, grid_ny,
        n_embd, load_seconds, init_seconds, decode_seconds, preprocess_seconds, tokenize_seconds,
        encode_seconds, total_seconds);
    return 0;
} catch (const std::exception & error) {
    std::fprintf(stderr, "llama_mtmd_dump: %s\n", error.what());
    return 1;
}
