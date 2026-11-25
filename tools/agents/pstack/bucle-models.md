# pstack model configuration for Bucle. Read by the "Bucle overrides" section of docs/harness/claude-code.md.
# This file replaces ~/.cursor/rules/pstack-models.mdc and ~/.claude/rules/pstack-models.md. Change it with /pstack:setup-pstack or by hand.
# Values:
#   inline            the main session does the work itself, no subagent.
#   opencode <model>  an OpenCode worker through the opencode-delegate skill, with `--model <model>`.
# The Claude plan is small, so no role spawns a Claude subagent.
# defaults: 3
# budget: large (xhigh)
feature, refactoring: opencode opencode-go/deepseek-v4.1-flash#max
bug-fix: opencode opencode-go/deepseek-v4.1-flash#max
perf-issue: opencode opencode-go/deepseek-v4.1-flash#max
hillclimb: opencode opencode-go/deepseek-v4.1-flash#max
judgment and prose: inline
arena runners: opencode opencode-go/deepseek-v4.1-flash#max, opencode openai/gpt-6.2-sol
arena cross-judge pool: opencode openai/gpt-6.2-sol
swarm workers: opencode opencode/deepseek-v4.1-flash-free
interrogate reviewers: opencode opencode-go/deepseek-v4.1-flash#max, opencode openai/gpt-6.2-sol
