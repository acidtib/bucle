#!/bin/zsh
set -u
if (( $# < 3 )); then
  echo "usage: $0 REFERENCE_GGUF OUT_DIR GGUF ..." >&2
  echo "teacher-forced prose, code and agent text against REFERENCE_GGUF, F32 prefill activations" >&2
  exit 2
fi
reference=$1 out=$2; shift 2
bin=${BUCLE:-target/release/bucle}
agent=${AGENT_TEXT:-compare-output/m78/agent.txt}
mkdir -p $out
logits() {
  $bin logits $1 --device cuda --prefill-activations f32 --binary --tokens-file $2 > $3 2> ${3:r}.err
}
for text in prose code agent; do
  file=tools/compare/prompts/$text.txt
  [[ $text == agent ]] && file=$agent
  logits $reference $file $out/$text-reference.f32 || { echo "$text: reference failed"; continue; }
  for model in $@; do
    name=${${model:t}:r}
    logits $model $file $out/$text-$name.f32 || { echo "$text $name: failed"; continue; }
    python3 tools/compare/compare_logits_quality.py $out/$text-reference.f32 $out/$text-$name.f32 \
      --vocab 200058 --json $out/$text-$name.json > /dev/null
    python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(f'{sys.argv[2]} {sys.argv[3]}: mean KL {d[\"mean_kl_nats\"]:.4f}, top-1 {d[\"top1_agreement_percent\"]:.2f}%')" $out/$text-$name.json $text $name
    rm -f $out/$text-$name.f32
  done
  rm -f $out/$text-reference.f32
done
