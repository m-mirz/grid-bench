#!/usr/bin/env bash
# Full run: prepare inputs, test the oracle, benchmark every tool one at a
# time, then regenerate reports. A tool that fails does not stop the sweep.
# Usage: docker/run_benchmark.sh [tool ...] [-- --problems pf,batch, or pytest args, e.g. --groups smoke]
# Without a selection every tool runs what is published of it, into the
# directory it is published from: docker/common.sh.
#
# Publish only numbers from one sweep on one otherwise idle machine. For an
# A/B comparison, interleave the runs (A, B, A, B): two sweeps taken minutes
# apart also measure the machine's thermal state.
set -uo pipefail
cd "$(dirname "$0")/.."
. docker/common.sh

tools=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do tools+=("$1"); shift; done
[ $# -gt 0 ] && shift
parse_args "$@"
if [ ${#tools[@]} -eq 0 ]; then
    for t in $(all_tools); do
        # A tool that needs an NVIDIA GPU (tool-configs/<tool>/needs-gpu) only where there is one.
        if [ -f "tool-configs/$t/needs-gpu" ] && ! nvidia-smi -L >/dev/null 2>&1; then
            echo "no NVIDIA GPU: not running $t"; continue
        fi
        tools+=("$t")
    done
fi

prepare_inputs "${tools[@]}"
$compose run --rm prep-pypowsybl || { echo "pypowsybl conversion failed"; exit 1; }
$compose run --rm conversion-check || { echo "conversion check failed"; exit 1; }
$compose run --rm oracle-tests || { echo "oracle tests failed; refusing to benchmark"; exit 1; }

for t in "${tools[@]}"; do
    echo "=== $t"
    run_tool "$t"
done
$compose run --rm reports
finish
