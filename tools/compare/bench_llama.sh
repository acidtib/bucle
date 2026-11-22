#!/usr/bin/env bash
set -euo pipefail

if (( $# != 4 )); then
    echo "usage: $0 LLAMA_BENCH MODEL CHAT_CONTINUATION OUTPUT_DIR" >&2
    exit 2
fi

bench=$1 model=$2 continuation=$3 output=$4
prompts=$(dirname "$0")/prompts
mkdir -p "$output"
cat "$prompts/chat.txt" "$continuation" > "$output/chat-replay.txt"
steps=$(wc -w < "$continuation")
depth=$(wc -w < "$prompts/chat.txt")

failed=0
for placement in experts automatic automatic-op; do
    case "$placement" in
        experts) args=(-ub 32 -ngl 99 -ot exps=CPU -nopo 1) ;;
        automatic) args=(-ub 32 -fitt 1024 -fitc 2186 -nopo 1) ;;
        automatic-op) args=(-ub 8 -fitt 1024 -fitc 4096) ;;
    esac
    for name in prose code chat; do
        if [[ $name == chat ]]; then
            ids=$output/chat-replay.txt
            shape=(-p 0 -n "$steps" -d "$depth")
        else
            ids=$prompts/$name.txt
            shape=(-p "$(wc -w < "$ids")" -n 0)
        fi
        if ! LLAMA_BENCH_TOKEN_FILE="$ids" "$bench" -m "$model" -b 128 -t 8 -fa off -r "${LLAMA_BENCH_REPEATS:-1}" --no-warmup \
            -o json "${args[@]}" "${shape[@]}" > "$output/$placement-$name.json" \
            2> "$output/$placement-$name.log"; then
            failed=1
        fi
    done
done
exit "$failed"
