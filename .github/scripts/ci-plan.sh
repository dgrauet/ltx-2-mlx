#!/usr/bin/env bash
# Decide whether this CI run needs the macOS jobs, and on which Python versions.
#
# GitHub's macOS runners are scarce (jobs can queue for hours) and the maintainer runs
# the same gate on Apple Silicon before pushing, so the macOS jobs are a final check,
# not the development loop. Policy:
#   - pull requests: macOS jobs only when the change can affect them (any file outside
#     docs, or only the paths matching MAC_PATHS when the workflow sets it, plus the
#     docs matching TESTED_DOCS), on PR_MATRIX;
#   - release PRs, the weekly schedule and manual runs: the full matrix (FULL_MATRIX);
#   - draft PRs and pushes to main (already tested in the PR): no macOS job;
#   - the weekly schedule is skipped when main did not change during the week.
#   - pull requests whose head commit the repository owner already tested on a Mac: no
#     macOS job. The proof is one successful commit status per matrix entry, named
#     "local/macos (<entry>)" and created by the owner's account. Posting a status needs
#     write access, and it is tied to the commit: any new push needs a new one. If the
#     statuses are missing or cannot be read, the macOS jobs run as usual.
#
# Inputs (env): EVENT, BASE_SHA, HEAD_SHA, HEAD_REF, DRAFT, and optionally
#   PR_MATRIX / FULL_MATRIX (JSON lists, default ["default"]) and MAC_PATHS (ERE);
#   TESTED_DOCS (ERE), the docs that the tests of the macOS jobs read;
#   REPO, OWNER and GH_TOKEN to accept the owner's local runs.
# Outputs (GITHUB_OUTPUT, or stdout when run locally): run_tests, pythons.
set -euo pipefail

FULL=${FULL_MATRIX:-'["default"]'}
PR=${PR_MATRIX:-$FULL}
# Paths that never change what the macOS jobs check, except those matching TESTED_DOCS.
DOCS_ONLY_RE='(\.md$|^docs/|^LICENSE|^\.github/(ISSUE_TEMPLATE|PULL_REQUEST_TEMPLATE)|^\.github/dependabot\.yml$)'

# Succeeds when the owner's latest status is a success for every entry of matrix $1.
attested() {
  [[ -n "${REPO:-}" && -n "${OWNER:-}" ]] || return 1
  local statuses
  statuses=$(gh api --paginate --slurp "repos/$REPO/commits/$HEAD_SHA/statuses?per_page=100") || return 1
  # The API lists statuses newest first, so [0] is the current one of its context.
  jq -e --arg owner "$OWNER" --argjson matrix "$1" '
    add as $all
    | ($matrix | length > 0) and all($matrix[]; . as $entry
        | [$all[] | select(.context == "local/macos (\($entry))")][0]
        | .state == "success" and .creator.login == $owner)
  ' <<<"$statuses" >/dev/null
}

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
      # --no-renames: a file moved into docs/ must also be listed under its old path.
      changed=$(git diff --no-renames --name-only "$BASE_SHA" "$HEAD_SHA")
      relevant=$(grep -vE "$DOCS_ONLY_RE" <<<"$changed" || true)
      if [[ -n "${MAC_PATHS:-}" ]]; then
        relevant=$(grep -E "$MAC_PATHS" <<<"$relevant" || true)
      fi
      if [[ -n "${TESTED_DOCS:-}" ]]; then
        # grep exits 1 without a match; an invalid pattern (2) must fail the plan, not skip tests.
        relevant+=$(grep -E "$TESTED_DOCS" <<<"$changed" || [[ $? -eq 1 ]])
      fi
      if [[ -z "$changed" ]]; then
        reason="no diff detected: run to be safe"
      elif [[ -z "$relevant" ]]; then
        run_tests=false; reason="no change relevant to the macOS jobs"
      else
        reason="relevant change: PR matrix"
      fi
    fi
    if [[ "$run_tests" == "true" ]] && attested "$pythons"; then
      run_tests=false; reason="tested locally by $OWNER on ${HEAD_SHA:0:7}: $pythons"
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
