#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 )); then
    echo "usage: $0 BUCLE MODEL OUTPUT_DIR [BUDGET_MIB ...]" >&2
    exit 2
fi

bucle=$1 model=$2 output=$3
shift 3
if (( $# == 0 )); then set -- 0 1024 2048 3072 4096; fi
prompts=$(dirname "$0")/prompts
mkdir -p "$output"
export RAYON_NUM_THREADS=8

failed=0
for budget in "$@"; do
    for name in prose code chat; do
        args=(--steps 0)
        if [[ $name == chat ]]; then
            args=(--steps 128 --replay-decode-tokens "$prompts/chat-continuation.txt")
        fi
        readarray -t ids < <(tr -s '[:space:]' '\n' < "$prompts/$name.txt")
        if ! "$bucle" bench "$model" --device cuda --expert-cache-mib "$budget" \
            "${args[@]}" --tokens "${ids[@]}" > "$output/$name-$budget.txt" \
            2> "$output/$name-$budget.log"; then
            failed=1
        fi
    done
done
exit "$failed"
