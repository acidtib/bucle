# Agent tools

`watch-worker.sh` follows an OpenCode delegate run live: what the worker says and each command or
edit it runs. With no argument it follows the newest run that is still going; `--list` lists every
run folder with its state and task title; pass a run folder to follow that one. It needs `jq`.
Workers run `opencode run --standalone`, so they never appear in the OpenCode app. The worker's code
is in the run folder's `worktree/` (`git -C <run>/worktree diff`), its brief in `task.txt`, and its
result in `final.md` once it finishes. The delegate clean-up step deletes run folders, so follow a
run before it is reviewed.
