#!/bin/zsh
set -u
if (( $# < 2 )); then
  echo "usage: $0 ROUNDS MODEL [BUCLE ...]" >&2
  echo "opencode prompt (8,451 tokens) prefill and 128 decode steps, one card then two; binaries alternate" >&2
  exit 2
fi
rounds=$1 model=$2; shift 2
bins=(${@:-target/release/bucle})
ids=${BENCH_IDS:-compare-output/bench/opencode.ids}
tokens=$(tr -d '\n ' < $ids) || exit 1
[[ -n $tokens ]] || { echo "empty token file: $ids" >&2; exit 1; }
result=0
for cards in 1 2; do
  if [[ $cards == 1 ]]; then export CUDA_VISIBLE_DEVICES=0; else unset CUDA_VISIBLE_DEVICES; fi
  for round in $(seq $rounds); do
    for bin in $bins; do
      label="c$cards r$round ${bin:t}"
      if ! output=$($bin bench $model --device cuda --steps 128 --tokens $tokens 2>&1); then
        echo "$label: FAILED"; echo $output | tail -5 >&2; result=1; continue
      fi
      timings=(${(f)"$(echo $output | grep -E '^(prefill|decode):')"})
      if (( ${#timings} != 2 )) || [[ ${timings[1]} != prefill:* || ${timings[2]} != decode:* ]]; then
        echo "$label: FAILED (missing prefill or decode line)"; result=1; continue
      fi
      echo "$label: ${(j: :)timings}"
    done
  done
done
exit $result
