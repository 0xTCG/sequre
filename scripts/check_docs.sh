#!/usr/bin/env bash
# Checks the documentation: builds the site in strict mode, then runs every example the pages include.
#
#   scripts/check_docs.sh [--build-only | --examples-only]
#
# build     `mkdocs build --strict` into a temporary directory: a broken link or anchor, a page missing from the
#           navigation, or an include of a file or section that does not exist fails it. Needs the packages of
#           docs/requirements.txt (pip install -r docs/requirements.txt). Also checks that the program the README
#           shows is examples/first_program.codon.
# examples  every examples/*.codon that a page includes (a `--8<-- "examples/..."` line) is compiled in release mode
#           and run locally, from a fresh temporary directory (local runs leave their socket files in the working
#           directory, and collective_load.codon writes its stand-in data under examples/data/). An example passes
#           when it exits with status 0 and every compute party printed its `Done` line. Needs `sequre` on PATH; takes
#           a minute or two per example.
#
# Run it from anywhere in the repository. Exit status: the number of failed steps.

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TIMEOUT="${CHECK_DOCS_TIMEOUT:-900}"   # seconds per example
BUILD=1 EXAMPLES=1
case "${1:-}" in
    "") ;;
    --build-only) EXAMPLES=0 ;;
    --examples-only) BUILD=0 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "check_docs.sh: unknown option $1 (see --help)" >&2; exit 2 ;;
esac

# macOS has no timeout(1) unless coreutils is installed: the examples then run without a limit
if command -v timeout > /dev/null; then
    run_limited() { timeout "$TIMEOUT" "$@"; }
else
    run_limited() { "$@"; }
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/sequre-check-docs.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
FAILED=0

if [ "$BUILD" = 1 ]; then
    if ! command -v mkdocs > /dev/null; then
        echo "FAIL  build: mkdocs is not on PATH (pip install -r docs/requirements.txt)"
        FAILED=$((FAILED + 1))
    # Not -q: with it mkdocs drops its warnings, and strict mode then passes whatever they were
    elif (cd "$REPO" && NO_MKDOCS_2_WARNING=1 DISABLE_MKDOCS_2_WARNING=true mkdocs build --strict -d "$WORK/site") \
            > "$WORK/build.log" 2>&1; then
        echo "ok    build: $(find "$WORK/site" -name index.html | wc -l | tr -d ' ') pages, no warnings"
    else
        echo "FAIL  build: mkdocs build --strict"
        grep -E "WARNING -|ERROR|Aborted|Error" "$WORK/build.log" | sed 's/^/        /'
        FAILED=$((FAILED + 1))
    fi
fi

# A page or example that git ignores builds here and is missing from every commit (a `perf*` rule once hid
# docs/guides/performance.md): the strict build in CI then fails on the missing page
if [ "$BUILD" = 1 ] && git -C "$REPO" rev-parse --git-dir > /dev/null 2>&1; then
    ignored="$(git -C "$REPO" ls-files --others --ignored --exclude-standard -- docs examples mkdocs.yml \
        | grep -v '^examples/data/')"
    if [ -z "$ignored" ]; then
        echo "ok    git: no page or example is ignored"
    else
        echo "FAIL  git: these files exist here but git ignores them, so no commit carries them:"
        echo "$ignored" | sed 's/^/        /'
        FAILED=$((FAILED + 1))
    fi
fi

# The README shows examples/first_program.codon in full, and GitHub cannot include a file: check that the two agree
if [ "$BUILD" = 1 ]; then
    awk '/^```python$/ && !seen { seen = 1; inside = 1; next } inside && /^```$/ { exit } inside { print }' \
        "$REPO/README.md" > "$WORK/readme_program.codon"
    if diff -q "$WORK/readme_program.codon" "$REPO/examples/first_program.codon" > /dev/null; then
        echo "ok    README: its program is examples/first_program.codon"
    else
        echo "FAIL  README: its first program differs from examples/first_program.codon"
        diff "$WORK/readme_program.codon" "$REPO/examples/first_program.codon" | head -n 10 | sed 's/^/        /'
        FAILED=$((FAILED + 1))
    fi
fi

# The examples the pages include, each once
included_examples() {
    grep -rhoE -e '--8<-- "examples/[A-Za-z0-9_]+\.codon' "$REPO/docs" | sed 's/.*"examples\///' | sort -u
}

if [ "$EXAMPLES" = 1 ]; then
    if ! command -v sequre > /dev/null; then
        echo "FAIL  examples: sequre is not on PATH"
        FAILED=$((FAILED + 1))
    else
        for example in $(included_examples); do
            name="${example%.codon}"
            dir="$WORK/$name"
            mkdir -p "$dir/examples/data"
            # The examples that use secret shares only need no MHE keys
            case "$name" in
                first_program|addmul|fixed_point) flags="--local --skip-mhe-setup" ;;
                *) flags="--local" ;;
            esac
            start=$(date +%s)
            # shellcheck disable=SC2086
            (cd "$dir" && CODON_DEBUG=0 run_limited sequre run -release "$REPO/examples/$example" $flags) \
                > "$dir/out.log" 2>&1
            rc=$?
            took=$(( $(date +%s) - start ))
            done_lines=$(grep -cE '^CP[1-9][0-9]*:.*Done' "$dir/out.log")
            if [ "$rc" = 0 ] && [ "$done_lines" -ge 2 ] && ! grep -q "FAILED" "$dir/out.log"; then
                echo "ok    $example (${took}s)"
            else
                echo "FAIL  $example (${took}s, exit status $rc, $done_lines compute parties done)"
                tail -n 15 "$dir/out.log" | sed 's/^/        /'
                FAILED=$((FAILED + 1))
            fi
        done
    fi
fi

exit "$FAILED"
