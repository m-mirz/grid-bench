#!/usr/bin/env bash
# One tool, optionally restricted:
#   docker/run_single.sh pandapower --cases case14,case300 --problems pf,se
# Without a selection it runs what is published of the tool, into the
# directory it is published from; GRID_BENCH_RESULTS=<dir> writes to
# results-docker/<dir>/ instead (docker/common.sh). A CPU baseline on the GPU
# tools' machine: GRID_BENCH_RESULTS=gpu docker/run_single.sh lightsim2grid --problems pf,batch,n1
set -uo pipefail
cd "$(dirname "$0")/.."
. docker/common.sh
tool="$1"; shift
parse_args "$@"
# A selective run prepares only its cases (each with what it is built on), so
# CI's smoke run does not spend minutes on every default case.
prepare_inputs "$tool"
# pypowsybl's MATPOWER -> CGMES conversion needs its image; without it (CI
# builds only what the tool under test needs) the converted-pypowsybl cases
# are not prepared, rather than Compose trying to pull a local-only image.
if docker image inspect grid-bench/pypowsybl:latest >/dev/null 2>&1; then
    # Only its own family, converted from the selection if there is one:
    # everything else is prepared in `prep`, never in this image.
    $compose run --rm prep-pypowsybl ${selection:+python -m cases.prep --family converted-pypowsybl $selection}
else
    echo "no grid-bench/pypowsybl image: pypowsybl conversions not prepared"
fi
$compose run --rm conversion-check
run_tool "$tool"
finish
