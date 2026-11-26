#!/bin/sh
# Follow an OpenCode delegate worker live: what it says and each command or edit it runs.
# usage: tools/agents/watch-worker.sh [run-dir]   (default: the newest /tmp/opencode-delegate-*)
# Run folders are deleted by the delegate cleanup step, so this only works while a run's folder exists.
set -eu
dir=${1:-$(ls -dt "${TMPDIR:-/tmp}"/opencode-delegate-*/ 2>/dev/null | head -1)}
[ -n "$dir" ] && [ -f "$dir/events.jsonl" ] || { echo "no worker run found" >&2; exit 1; }
echo "== $dir"
sed -n '1,3p' "$dir/task.txt" 2>/dev/null || true
tail -n +1 -f "$dir/events.jsonl" | jq --unbuffered -r '
  select(.type == "tool_use" or .type == "text")
  | if .type == "text" then "SAY: " + (.part.text | .[0:600])
    else "RUN \(.part.tool): " + ((.part.state.input.command // .part.state.input.path
         // .part.state.input.filePath // (.part.state.input | tostring)) | tostring | .[0:200])
    end'
