#!/usr/bin/env bash
# Decide whether this CI run needs the macOS jobs, and on which Python versions.
#
# GitHub's macOS runners are scarce (jobs can queue for hours) and the maintainer runs
# the same gate on Apple Silicon before pushing, so the macOS jobs are a final check,
# not the development loop. Policy:
#   - pull requests: macOS jobs only when the change can affect them (any file outside
#     docs, or only the paths matching MAC_PATHS when the workflow sets it), on
#     PR_MATRIX;
#   - release PRs, the weekly schedule and manual runs: the full matrix (FULL_MATRIX);
#   - draft PRs and pushes to main (already tested in the PR): no macOS job;
#   - the weekly schedule is skipped when main did not change during the week.
#
# Inputs (env): EVENT, BASE_SHA, HEAD_SHA, HEAD_REF, DRAFT, and optionally
#   PR_MATRIX / FULL_MATRIX (JSON lists, default ["default"]) and MAC_PATHS (ERE).
# Outputs (GITHUB_OUTPUT, or stdout when run locally): run_tests, pythons.
set -euo pipefail

FULL=${FULL_MATRIX:-'["default"]'}
PR=${PR_MATRIX:-$FULL}
# Paths that never change what the macOS jobs check.
DOCS_ONLY_RE='(\.md$|^docs/|^LICENSE|^\.github/(ISSUE_TEMPLATE|PULL_REQUEST_TEMPLATE)|^\.github/dependabot\.yml$)'

run_tests=true
pythons=$PR
reason=""

case "${EVENT:-}" in
  pull_request)
    if [[ "${DRAFT:-false}" == "true" ]]; then
      run_tests=false; reason="draft pull request"
    elif [[ "${HEAD_REF:-}" == release-please--* ]]; then
      pythons=$FULL; reason="release PR: full matrix"
    else
      changed=$(git diff --name-only "$BASE_SHA" "$HEAD_SHA")
      relevant=$(grep -vE "$DOCS_ONLY_RE" <<<"$changed" || true)
      if [[ -n "${MAC_PATHS:-}" ]]; then
        relevant=$(grep -E "$MAC_PATHS" <<<"$relevant" || true)
      fi
      if [[ -z "$changed" ]]; then
        reason="no diff detected: run to be safe"
      elif [[ -z "$relevant" ]]; then
        run_tests=false; reason="no change relevant to the macOS jobs"
      else
        reason="relevant change: PR matrix"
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

echo "macOS jobs: run=$run_tests matrix=$pythons ($reason)" >&2
out=${GITHUB_OUTPUT:-/dev/stdout}
{
  echo "run_tests=$run_tests"
  echo "pythons=$pythons"
} >>"$out"
