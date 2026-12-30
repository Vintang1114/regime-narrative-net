#!/bin/sh
# Fails if a tracked file matches a pattern in scripts/secret_patterns.txt.
# Run by `make leak-scan` and by the CI leak scan, so both use the same list.
# No path is excluded: the pattern file is written so that it cannot match itself.
# Only file:line is printed, never the match, so a key never lands in a public CI log.
set -u
cd "$(dirname "$0")/.." || exit 2
patterns=scripts/secret_patterns.txt
if [ ! -f "$patterns" ]; then
	echo "leak scan: $patterns is missing" >&2
	exit 2
fi
rc=0
out=$(grep -vE '^[[:space:]]*(#|$)' "$patterns" | git grep -nIE -f -) || rc=$?
if [ "$rc" -eq 0 ]; then
	printf '%s\n' "$out" | cut -d: -f1,2
	if [ -n "${GITHUB_ACTIONS:-}" ]; then
		echo "::error::Possible secret in the tracked files above. Remove it and rotate the key."
	fi
	echo "Possible secret in the tracked files above. Remove it and rotate the key." >&2
	exit 1
elif [ "$rc" -ne 1 ]; then
	echo "git grep failed (exit $rc)" >&2
	exit "$rc"
fi
echo "Leak scan: no matches."
