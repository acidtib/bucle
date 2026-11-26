#!/bin/sh
# Follow an OpenCode delegate worker live: what it says and each command or edit it runs.
# usage: tools/agents/watch-worker.sh [run-dir]     follow one run (default: newest still running)
#        tools/agents/watch-worker.sh --list        list runs, running or done, newest first
# Workers run `opencode run --standalone`, so they never appear in the OpenCode app.
# Run folders are deleted by the delegate cleanup step.
set -eu
runs=$(ls -dt "${TMPDIR:-/tmp}"/opencode-delegate-*/ 2>/dev/null || true)
state() { [ -f "$1/summary.json" ] && echo done || echo running; }
if [ "${1:-}" = "--list" ]; then
  for d in $runs; do
    title=$(grep -m1 '^# ' "$d/task.txt" 2>/dev/null | cut -c3-80)
    echo "$(state "$d")  $d  ${title:-?}"
  done
  exit 0
fi
dir=${1:-}
if [ -z "$dir" ]; then
  for d in $runs; do [ "$(state "$d")" = running ] && { dir=$d; break; }; done
  dir=${dir:-$(echo "$runs" | head -1)}
fi
[ -n "$dir" ] && [ -f "$dir/events.jsonl" ] || { echo "no worker run found" >&2; exit 1; }
echo "== $dir ($(state "$dir"))"
grep -m1 '^# ' "$dir/task.txt" 2>/dev/null || true
tail -n +1 -f "$dir/events.jsonl" | jq --unbuffered -r '
  select(.type == "tool_use" or .type == "text")
  | if .type == "text" then "SAY: " + (.part.text | .[0:600])
    else "RUN \(.part.tool): " + ((.part.state.input.command // .part.state.input.path
         // .part.state.input.filePath // (.part.state.input | tostring)) | tostring | .[0:200])
    end'
