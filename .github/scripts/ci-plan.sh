#!/usr/bin/env bash
# Decide whether this CI run needs the macOS test job, and on which Python versions.
#
# macOS runners are scarce (jobs can queue for hours), and the maintainer runs the same
# gate on Apple Silicon before pushing, so GitHub's macOS job is a final check, not the
# development loop. Policy:
#   - pull requests touching code: one Python version (the newest supported);
#   - release PRs, the weekly schedule and manual runs: the full matrix;
#   - draft PRs, docs-only changes and pushes to main (already tested in the PR): no
#     macOS job;
#   - the weekly schedule is skipped when main did not change during the week.
#
# Inputs (env): EVENT, BASE_SHA, HEAD_SHA, HEAD_REF, DRAFT.
# Outputs (GITHUB_OUTPUT, or stdout when run locally): run_tests, pythons.
set -euo pipefail

FULL='["3.11", "3.12"]'
DEFAULT='["3.12"]'
# Paths that never change what the test job checks.
DOCS_ONLY_RE='(\.md$|^docs/|^LICENSE|^\.github/(ISSUE_TEMPLATE|PULL_REQUEST_TEMPLATE)|^\.github/dependabot\.yml$)'

run_tests=true
pythons=$DEFAULT
reason=""

case "${EVENT:-}" in
  pull_request)
    if [[ "${DRAFT:-false}" == "true" ]]; then
      run_tests=false; reason="draft pull request"
    elif [[ "${HEAD_REF:-}" == release-please--* ]]; then
      pythons=$FULL; reason="release PR: full matrix"
    else
      changed=$(git diff --name-only "$BASE_SHA" "$HEAD_SHA")
      if [[ -n "$changed" ]] && ! grep -qvE "$DOCS_ONLY_RE" <<<"$changed"; then
        run_tests=false; reason="docs-only change"
      else
        reason="code change: newest Python only"
      fi
    fi
    ;;
  push)
    run_tests=false; reason="push to main: already tested in the pull request"
    ;;
  schedule)
    if [[ -z "$(git log --since='7 days ago' --format=%H -1)" ]]; then
      run_tests=false; reason="weekly run: main unchanged for 7 days"
    else
      pythons=$FULL; reason="weekly run: full matrix"
    fi
    ;;
  *)
    pythons=$FULL; reason="${EVENT:-manual} run: full matrix"
    ;;
esac

echo "macOS tests: run=$run_tests pythons=$pythons ($reason)" >&2
out=${GITHUB_OUTPUT:-/dev/stdout}
{
  echo "run_tests=$run_tests"
  echo "pythons=$pythons"
} >>"$out"
