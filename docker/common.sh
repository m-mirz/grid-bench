# What run_benchmark.sh and run_single.sh share: sourced by both, from the
# repository's root, after their own `set`. Not run on its own.
#
# What a tool runs and where its JSON goes, unless the caller says otherwise:
# - every problem it has a benchmark for, or those of `--problems pf,batch`;
# - the default case groups, and `large` too for the problems its
#   tool-configs/<tool>/large-problems names (the GPU tools, and the CPU tools
#   chosen to compare with them; a loop tool would take hours). A selection
#   (`--groups`, `--cases`) replaces that, for every problem;
# - results-docker/, or results-docker/gpu/ for a tool with a needs-gpu file.
#   GRID_BENCH_RESULTS=<dir> puts it in results-docker/<dir>/ instead.
export HOST_UID="$(id -u)" HOST_GID="$(id -g)"
export GIT_SHA="$(git rev-parse HEAD 2>/dev/null || echo unknown)$(git diff --quiet HEAD -- . ":!results-docker" ":!results" ":!docs" 2>/dev/null || echo -dirty)"
compose="docker compose -f docker/docker-compose.yml"
all_problems="pf se opf batch n1 dc dcn1 cim"
default_groups="smoke,scaling,feature"   # cases.registry.DEFAULT_GROUPS
mkdir -p results-docker data/.case-cache

# Splits the arguments into `problems` and `pytest_args` (everything but
# --problems), and takes the case selection of the latter into `selection`.
parse_args() {
    problems="$all_problems"; pytest_args=(); selection=""
    while [ $# -gt 0 ]; do
        case "$1" in
            --problems) problems="${2//,/ }"; shift;;
            --problems=*) problems="${1#*=}"; problems="${problems//,/ }";;
            --groups|--cases) selection="$1 ${2:-}"; pytest_args+=("$1" "${2:-}"); shift;;
            --groups=*|--cases=*) selection="${1%%=*} ${1#*=}"; pytest_args+=("$1");;
            *) pytest_args+=("$1");;
        esac
        shift
    done
    local p
    for p in $problems; do
        [[ " $all_problems " = *" $p "* ]] || { echo "unknown problem '$p' (one of: $all_problems)" >&2; exit 2; }
    done
    [ -n "$problems" ] || { echo "--problems names none" >&2; exit 2; }
}

# Every tool with a benchmark. Not the directories of tool-configs/:
# lightsim2grid_lodf runs in lightsim2grid's image and has none.
all_tools() {
    ls benchmarks/*_benchmark.py | sed -E 's|.*/||; s/_benchmark\.py$//; s/_('"${all_problems// /|}"')$//' | sort -u
}

suffix_of() { [ "$1" = pf ] || echo "_$1"; }
has_benchmark() { [ -f "benchmarks/$1$(suffix_of "$2")_benchmark.py" ]; }
runs_large() { [ -f "tool-configs/$1/large-problems" ] && grep -qx "$2" "tool-configs/$1/large-problems"; }
# Batch benchmarks measure a tool's own parallelism: BLAS stays on one thread.
blas_env() { [[ "$1" = batch || "$1" = n1 || "$1" = dcn1 ]] && echo "-e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1"; }

# Where a tool's JSON goes, below results-docker/, with a trailing slash if anywhere.
out_dir() {
    local dir="${GRID_BENCH_RESULTS:-}"
    [ -z "$dir" ] && [ -f "tool-configs/$1/needs-gpu" ] && dir=gpu
    echo "${dir:+$dir/}"
}

# Prepares the inputs of the selection, or of the default cases and, if one of
# the given tools runs them, the large ones. Without its inputs a run
# records only failures, so a failure here stops it.
prepare_inputs() {
    if ! docker image inspect grid-bench/harness:latest >/dev/null 2>&1; then
        echo "no grid-bench/harness image, which prepares the inputs: docker/build.sh harness" >&2; exit 1
    fi
    if [ -n "$selection" ]; then
        $compose run --rm prep python -m cases.prep $selection || { echo "input preparation failed" >&2; exit 1; }
        return
    fi
    $compose run --rm prep || { echo "input preparation failed" >&2; exit 1; }
    local t p
    for t in "$@"; do for p in $problems; do
        if has_benchmark "$t" "$p" && runs_large "$t" "$p"; then
            $compose run --rm prep python -m cases.prep --groups large || { echo "input preparation failed" >&2; exit 1; }
            return
        fi
    done; done
}

# Every chosen problem the tool has a benchmark for, in the same container, a
# JSON each: <tool>.json, <tool>-se.json, ... Names without a new JSON, which
# is a run that broke (a case that fails is in the JSON), go to `no_results`.
no_results=()
run_tool() {
    local tool="$1" out p suffix json groups
    out="$(out_dir "$tool")"
    mkdir -p "results-docker/$out"
    for p in $problems; do
        has_benchmark "$tool" "$p" || continue
        suffix="$(suffix_of "$p")"; json="$out$tool${suffix/_/-}.json"; groups=()
        [ -z "$selection" ] && runs_large "$tool" "$p" && groups=(--groups "$default_groups,large")
        local before; before="$(stat -c %y "results-docker/$json" 2>/dev/null)"
        $compose run --rm $(blas_env "$p") "$tool" pytest "benchmarks/${tool}${suffix}_benchmark.py" \
            "--benchmark-json=/output/$json" "${groups[@]}" "${pytest_args[@]}"
        [ -s "results-docker/$json" ] && [ "$(stat -c %y "results-docker/$json")" != "$before" ] || no_results+=("$json")
    done
}

# Stops the Fuseki sidecar that `run` starts for cgmes2pgm, and says what is missing.
finish() {
    $compose stop fuseki >/dev/null 2>&1
    $compose rm -f fuseki >/dev/null 2>&1
    local j
    for j in "${no_results[@]}"; do echo "WARNING: no new results in results-docker/$j" >&2; done
}
