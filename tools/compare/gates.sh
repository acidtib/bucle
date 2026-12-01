#!/bin/zsh
set -u
if (( $# < 3 )); then
  echo "usage: $0 MODEL ORACLE_DIR OUT_DIR [CASE ...]" >&2
  echo "pinned CUDA gates against the FP32 CPU oracle: cache off, cache on two cards, cache on one card; wrap adds a physical ring wrap test" >&2
  exit 2
fi
model=$1 oracle=$2 out=$3; shift 3
cases=(short second trace decode)
(( $# )) && cases=($@)
bin=${BUCLE:-target/release/bucle}
args=(--bucle $bin --cpu-dir $oracle --reuse-cpu --skip-unpinned --cases $cases)
result=0
run() {
  local name=$1; shift
  if "$@" > $out-$name.log 2>&1; then echo "$name: pass"; else echo "$name: FAIL (see $out-$name.log)"; result=1; fi
}
mkdir -p ${out:h}
run off python3 tools/compare/compare_cuda.py $model $args --out $out-off
run on python3 tools/compare/compare_cuda.py $model $args --out $out-on --expert-cache-mib 3072
run on1 env CUDA_VISIBLE_DEVICES=0 python3 tools/compare/compare_cuda.py $model $args --out $out-on1 --expert-cache-mib 3072
if (( ${cases[(Ie)wrap]} )); then
  run ring env CUDA_VISIBLE_DEVICES=0 BUCLE_TEST_MODEL=${model:A} cargo test --release --features cuda -p bucle-engine --lib -- \
    --ignored --exact cuda::tests::wrapped_sliding_ring_matches_unwrapped_ring
fi
exit $result
