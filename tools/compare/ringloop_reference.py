"""Dump the local RingLoop causal LM with eager FP32 compute on CPU."""

import argparse
import json
import os
from pathlib import Path
import resource
import time
from unittest.mock import patch


def local_metadata(checkpoint):
    for filename in ("config.json", "tokenizer_config.json"):
        metadata = json.loads((checkpoint / filename).read_text())
        for entry in metadata.get("auto_map", {}).values():
            references = entry if isinstance(entry, (tuple, list)) else [entry]
            for reference in references:
                if reference is None:
                    continue
                module, _, cls = reference.partition(".")
                source = checkpoint / f"{module}.py"
                if not (module.isidentifier() and cls.isidentifier()
                        and source.resolve().parent == checkpoint and source.is_file()):
                    raise ValueError(f"{filename}: expected local model code, got {reference!r}")
    revision = (checkpoint / "REVISION").read_text().strip()
    if not revision:
        raise ValueError("REVISION is empty")
    return revision


def load_model(checkpoint, config, torch):
    from safetensors import safe_open
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    def default_rope(config, device=None):
        rope = config.rope_parameters
        width = int(config.head_dim * rope["partial_rotary_factor"])
        powers = torch.arange(0, width, 2, dtype=torch.float32, device=device) / width
        return 1.0 / (rope["rope_theta"] ** powers), 1.0

    model_class = get_class_from_dynamic_module(
        config.auto_map["AutoModelForCausalLM"], checkpoint, local_files_only=True
    )
    config._attn_implementation = "eager"
    rope_functions = {"default": ROPE_INIT_FUNCTIONS.get("default", default_rope)}
    with patch.dict(ROPE_INIT_FUNCTIONS, rope_functions), torch.device("meta"):
        model = model_class(config).eval()

    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    expected = model.state_dict()
    if expected.keys() != weight_map.keys():
        missing = sorted(expected.keys() - weight_map.keys())
        unexpected = sorted(weight_map.keys() - expected.keys())
        raise ValueError(f"checkpoint keys differ: missing={missing}, unexpected={unexpected}")
    shards = {}
    for key, shard in weight_map.items():
        shards.setdefault(shard, []).append(key)
    for shard, keys in shards.items():
        with safe_open(checkpoint / shard, framework="pt", device="cpu") as weights:
            model.load_state_dict({key: weights.get_tensor(key) for key in keys},
                                  strict=False, assign=True)

    rotary = model.model.rotary_emb
    rotary.inv_freq, rotary.attention_scaling = rotary.rope_init_fn(config, torch.device("cpu"))
    rotary.original_inv_freq = rotary.inv_freq
    return model


def forward_chunks(model, tokens, prefill, streams, torch):
    layers = model.model.layers
    physical_layers = {id(layer): index for index, layer in enumerate(layers)}
    visits = (
        [(layer, 0) for layer in range(model.core_start)]
        + [(layer, pass_index) for pass_index in range(model.num_passes)
           for layer in range(model.core_start, model.core_end)]
        + [(layer, 0) for layer in range(model.core_end, model.config.num_hidden_layers)]
    )
    route_slots = [slot for slot, (layer, _) in enumerate(visits)
                   if layer >= model.config.first_k_dense_replace]
    hidden, routes = [], []

    def capture_routes(_module, _inputs, output):
        routes.append(output[0])

    run_slot = model._run_layer_slot

    def capture_visit(layer, states, mask, positions, cache, slot, *args):
        if slot != len(hidden) or physical_layers[id(layer)] != visits[slot][0]:
            raise RuntimeError(f"unexpected HF execution order at slot {slot}")
        result = run_slot(layer, states, mask, positions, cache, slot, *args)
        hidden.append(result[0])
        return result

    def fp32_linear(layer, inputs):
        bias = layer.bias.float() if layer.bias is not None else None
        return torch.nn.functional.linear(inputs.float(), layer.weight.float(), bias)

    for layer in layers[model.config.first_k_dense_replace:model.config.num_hidden_layers]:
        layer.mlp.gate.register_forward_hook(capture_routes)
    model.get_input_embeddings().register_forward_hook(
        lambda _module, _inputs, output: output.float()
    )
    model._run_layer_slot = capture_visit
    use_cache = prefill is not None
    first = prefill if use_cache else len(tokens)
    cache, greedy = None, []
    with torch.inference_mode(), patch.object(torch.nn.Linear, "forward", fp32_linear):
        start = 0
        while start < len(tokens):
            end = first if start == 0 else start + 1
            output = model(input_ids=torch.tensor([tokens[start:end]]), use_cache=use_cache,
                           past_key_values=cache, return_dict=True)
            cache = output.past_key_values
            if use_cache and (cache is None or len(cache.layers) != len(visits)
                              or any(layer.get_seq_length() != end for layer in cache.layers)):
                raise RuntimeError(f"unexpected cache length or slot count after position {end}")
            if len(hidden) != len(visits) or len(routes) != len(route_slots):
                raise RuntimeError("missing HF visits or routes")
            logits = output.logits[0]
            torch.stack(hidden, dim=2)[0].numpy().astype("<f4", copy=False).tofile(streams[0])
            torch.stack(routes, dim=1).numpy().astype("<i4", copy=False).tofile(streams[1])
            logits.numpy().astype("<f4", copy=False).tofile(streams[2])
            greedy.extend(logits.argmax(dim=-1).tolist())
            hidden.clear()
            routes.clear()
            start = end
    return visits, route_slots, greedy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="local safetensors directory with REVISION")
    parser.add_argument("--out", required=True, type=Path, help="new dump directory")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tokens", type=int, nargs="+")
    source.add_argument("--prompt", help="one user message, rendered with the checkpoint chat template")
    parser.add_argument("--prefill", type=int, help="cache this many tokens, then decode one by one")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.out.exists():
        parser.error("--out must be a new directory")

    start = time.monotonic()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer

    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    checkpoint = args.checkpoint.resolve()
    revision = local_metadata(checkpoint)
    config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True)
    tokens = args.tokens if args.tokens is not None else tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}], tokenize=True,
        add_generation_prompt=True, return_dict=False,
    )
    if not tokens or any(not 0 <= token < config.vocab_size for token in tokens):
        parser.error("expected nonempty token IDs in the model vocabulary")
    if args.prefill is not None and not 1 <= args.prefill < len(tokens):
        parser.error("--prefill must leave at least one token for cached decode")
    if config.loop_num_passes < 2:
        parser.error("the reference requires the HF looped forward (at least two passes)")

    model = load_model(checkpoint, config, torch)
    loaded = time.monotonic()
    args.out.mkdir(parents=True)
    with (args.out / "trace.f32").open("wb") as trace, \
         (args.out / "routes.i32").open("wb") as routes, \
         (args.out / "logits.f32").open("wb") as logits:
        visits, route_slots, greedy = forward_chunks(model, tokens, args.prefill,
                                                     (trace, routes, logits), torch)
    pieces = [tokenizer.decode([token], clean_up_tokenization_spaces=False) for token in greedy]
    end = time.monotonic()
    manifest = {
        "format": 1,
        "checkpoint": str(checkpoint),
        "revision": revision,
        "options": {"prefill": args.prefill, "threads": args.threads, "prompt": args.prompt,
                    "attention": "eager", "compute": "float32", "device": "cpu"},
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "tokens": tokens,
        "visits": [{"layer": layer, "pass": pass_index} for layer, pass_index in visits],
        "route_visits": route_slots,
        "files": {
            "trace": {"name": "trace.f32", "dtype": "<f4",
                      "shape": [len(tokens), len(visits), config.hidden_size]},
            "routes": {"name": "routes.i32", "dtype": "<i4",
                       "shape": [len(tokens), len(route_slots), config.num_experts_per_tok]},
            "logits": {"name": "logits.f32", "dtype": "<f4",
                       "shape": [len(tokens), config.vocab_size]},
        },
        "greedy_ids": greedy,
        "greedy_pieces": pieces,
        "seconds": {"load": loaded - start, "forward_and_dump": end - loaded, "total": end - start},
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(tokens)} tokens, {len(visits)} visits, next token {greedy[-1]} {pieces[-1]!r}")
    print(f"{end - start:.2f}s total, {end - loaded:.2f}s forward and dump, "
          f"peak RSS {manifest['peak_rss_kib'] / (1024 ** 2):.2f} GiB")


if __name__ == "__main__":
    main()
