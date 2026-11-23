#include "jinja/parser.h"
#include "json.h"
#include "llama.h"

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

int main(int argc, char **argv) {
    try {
        if (argc != 2) {
            throw std::runtime_error("usage: llama_render_chat MODEL");
        }
        llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
        auto params = llama_model_default_params();
        params.vocab_only = true;
        params.n_gpu_layers = 0;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], params), llama_model_free);
        const char *source = model ? llama_model_chat_template(model.get(), nullptr) : nullptr;
        if (!source) {
            throw std::runtime_error("could not load GGUF chat template");
        }
        const auto program = jinja::parse_from_tokens(jinja::lexer().tokenize(source));
        for (std::string line; std::getline(std::cin, line);) {
            auto input = common_json::parse(line);
            jinja::context context;
            jinja::global_from_json(context, input, true);
            const auto result = jinja::runtime::gather_string_parts(jinja::runtime(context).execute(program));
            std::cout << common_json(result->as_string().str()).dump() << '\n';
        }
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
