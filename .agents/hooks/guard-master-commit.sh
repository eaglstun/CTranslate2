#!/usr/bin/env bash
# PreToolUse guard: refuse `git commit` while HEAD is on a protected branch
# (master/main). The recurring mistake this prevents is work landing directly on
# the default branch when it should have been on a feature branch.
#
# Contract: reads the PreToolUse JSON event on stdin. Exit 0 = allow. Exit 2 =
# block the tool call and feed stderr back to Claude as the reason.
#
# Scope is deliberately narrow: only `git commit` is blocked (that is the moment
# work lands). Amends, merges, and everything else are untouched. To bypass for a
# legitimate commit-to-master, switch to a branch first (`git switch -c <name>`)
# or temporarily disable this hook in .claude/settings.json.

set -euo pipefail

PROTECTED_RE='^(master|main)$'

input="$(cat)"

tool="$(printf '%s' "$input" | jq -r '.tool_name // empty')"
[ "$tool" = "Bash" ] || exit 0

cmd="$(printf '%s' "$input" | jq -r '.tool_input.command // empty')"

# Only care about actual commits. Match `git commit` as a word, tolerating
# leading env/`cd`, pipes, and `&&` chains. Skip if there's no commit verb.
# `-C <dir>` takes a separate argument, so it is matched explicitly (otherwise
# `git -C /path commit` slips past the guard).
printf '%s' "$cmd" | grep -Eq '(^|[^[:alnum:]_])git([[:space:]]+(-C[[:space:]]+[^[:space:]]+|-[^[:space:]]+))*[[:space:]]+commit([[:space:]]|$)' || exit 0

# Resolve the branch of the repo the commit will actually land in: the
# `git -C <dir>` target, else a leading `cd <dir> &&`/`;`, else the CWD. Without
# this, a commit inside a linked worktree on a feature branch is judged by the
# main checkout's branch (a false positive).
# Only a -C that is followed by `commit` counts: the command text can also carry
# `git -C <dir>` inside a heredoc commit message or PR body.
q='("[^"]+"|'"'"'[^'"'"']+'"'"'|[^[:space:]]+)'
# Every pipeline ends in `|| true`: under `set -e -o pipefail` a grep with no
# match would otherwise exit 1, which Claude Code treats as NON-blocking, i.e.
# the guard would silently allow the commit.
c_targets="$(printf '%s' "$cmd" | grep -Eo "git([[:space:]]+-[^C[:space:]][^[:space:]]*)*[[:space:]]+-C[[:space:]]+$q([[:space:]]+-[^[:space:]]+)*[[:space:]]+commit([[:space:]]|\$)" \
  | sed -nE "s/.*-C[[:space:]]+$q.*/\1/p" || true)"
cd_target="$(printf '%s' "$cmd" | sed -nE 's/^[[:space:]]*cd[[:space:]]+("[^"]+"|'"'"'[^'"'"']+'"'"'|[^[:space:];&]+)[[:space:]]*(&&|;).*/\1/p' | head -n1 || true)"

unquote() {
  local t="$1"
  t="${t#\"}"; t="${t%\"}"; t="${t#\'}"; t="${t%\'}"
  case "$t" in "~"|"~/"*) t="$HOME${t#\~}" ;; esac
  printf '%s' "$t"
}

# Fail closed: if ANY explicit target (each `-C … commit`, or a leading `cd`) is
# on a protected branch, block. Only with no explicit target fall back to CWD.
branch=""
found_target=0
while IFS= read -r t; do
  t="$(unquote "$t")"
  [ -n "$t" ] && [ -d "$t" ] || continue
  found_target=1
  b="$(git -C "$t" branch --show-current 2>/dev/null || true)"
  if printf '%s' "$b" | grep -Eq "$PROTECTED_RE"; then branch="$b"; break; fi
  branch="$b"
done <<EOF_TARGETS
$c_targets
$cd_target
EOF_TARGETS
[ "$found_target" = 1 ] || branch="$(git branch --show-current 2>/dev/null || true)"

if printf '%s' "$branch" | grep -Eq "$PROTECTED_RE"; then
  cat >&2 <<EOF
BLOCKED: you are about to commit directly onto '$branch', a protected branch.

Work is not supposed to land on the default branch. Create a feature branch first:

    git switch -c <descriptive-branch-name>

then re-run the commit. If this really must go on '$branch' (e.g. a release
merge), disable this guard in .claude/settings.json first.
EOF
  exit 2
fi

exit 0
