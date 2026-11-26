# Agent plugins

`pstack/` is pstack 0.15.48, copied from `cursor/plugins` at `harness/pstack/claude-code` (the generated Claude Code build), MIT licensed (see `pstack/LICENSE`). The guide images were dropped.

Local changes, and nothing else:

- `pstack/docs/harness/claude-code.md`: the "Bucle overrides" section at the end. Every subagent becomes an OpenCode worker through `.claude/skills/opencode-delegate`, so pstack spends no Claude subagent tokens.
- `pstack/skills/poteto-mode/SKILL.md`: one paragraph at the top of "Subagents" pointing at those overrides.
- `pstack/bucle-models.md`: the per-role models, in place of `/setup-pstack`'s global rule file.
- `pstack/skills/setup-pstack/SKILL.md`: a "Bucle fork" section so it writes `bucle-models.md` with OpenCode models instead of a global rule.
- `pstack/agents/`: removed so no Claude agent types register. `comment-sicko.md` moved to `pstack/briefs/` as an OpenCode brief; `poteto-agent.md` deleted.
- `version` in both `plugin.json` files ends in `-bucle.N`.

To update: copy the new `harness/pstack/claude-code` over `pstack/`, re-apply the changes above, bump the version, then run `claude plugin update pstack@bucle-agents`.

## Following a worker

`watch-worker.sh` follows an OpenCode delegate run live: what the worker says and each command or
edit it runs. With no argument it picks the newest `/tmp/opencode-delegate-*` run; pass a run folder
to pick another. It needs `jq`. The worker's code is in that folder's `worktree/` (`git -C <run>/worktree
diff`), its brief in `task.txt`, and its result in `final.md` once it finishes. The delegate clean-up
step deletes run folders, so follow a run before it is reviewed.
