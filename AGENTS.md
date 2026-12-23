# AGENTS.md

Contributor guide for grid-bench (people and coding agents alike).

## What this is

A benchmark of power system analysis software. v1 covers AC power flow for
pandapower, p3s (pandapower's parallel solver, C++/KLU), lightsim2grid, PyPSA,
power-grid-model, pypowsybl, VeraGrid, Sienna (PowerFlows.jl), ExaPF.jl (on
its CPU backend, and on its CUDA backend as `exapf_gpu`, which needs an
NVIDIA GPU), Sparlectra.jl (CPU, and its CUDA extension as `sparlectra_gpu`, which needs an
NVIDIA GPU) and JuliaGrid.jl (all Julia, through juliacall), MATPOWER (GNU Octave),
gpusim2grid (lightsim2grid's GPU companion, CUDA and cuDSS, which needs an
NVIDIA GPU), rustpower (Rust, KLU, reading pandapower nets), and power-grid-model on CGMES through cgmes2pgm, and
weighted least-squares state estimation for pandapower, power-grid-model,
VeraGrid, Sparlectra.jl and JuliaGrid.jl, and AC optimal power flow for MATPOWER,
pandapower, VeraGrid, JuliaGrid.jl and PowerModels.jl (both Ipopt; PowerModels' own image, OPF only)
and ExaModelsPower.jl (MadNLP, CPU backend; its own image, OPF only; on its
CUDA backend as `examodelspower_gpu`, which needs an NVIDIA GPU) on
PGLib-OPF cases, and batch power flow (a sweep of operating points per case)
for every tool that reads `.m`: through the tool's own batch API at 1..n
threads (power-grid-model, p3s, lightsim2grid, Sparlectra.jl) or on one thread (PyPSA,
VeraGrid, Sienna, ExaPF.jl), or on one GPU (ExaPF.jl's CUDA backend,
Sparlectra.jl's, gpusim2grid), or a loop of single solves (pandapower, pypowsybl,
JuliaGrid.jl, MATPOWER), and N-1 contingency analysis for the same tools
but PyPSA (200 branch outages per transmission case, through a native
contingency API where there is one; PyPSA has none, and a loop of its solves
is too slow), and DC power flow and DC N-1 on MATPOWER's DC model
for MATPOWER, lightsim2grid, pypowsybl and ToOp (Elia's topology
optimizer, its JAX DC solver on an NVIDIA GPU, PTDF and LODF, graded on
flows only since it computes no angles), and DC power flow for PyPSA
(angles and flows graded),
and CIM libraries reading, writing and validating CGMES
(import, export, validate on the Svedala and RealGrid conformity models) for
cimoxide, triplets, OpenCGMES, PowSyBl's Java CgmesModel (the last two
through JPype) and pypowsybl, timed only, as in cim-bench. The
infrastructure follows cim-bench (adapters, one container per tool, JSON as
the only contract between measuring and reporting). The methodology follows
gridoxide's `scripts/bench` (warm solves on persistent models, justified
settings, a tool-independent oracle).

## Rules that are not negotiable

1. **No speed number without a correctness number.** Every solve record
   carries the oracle's verdict. Never add a timing path that skips
   `oracle.evaluate`. The one exception is the CIM benchmark (problem
   `cim`, `adapters/cim_adapter.py`), timed only like cim-bench: the tools
   read CGMES into different models (triples, typed objects, a network
   model) and validate against different rules, so there is no one answer
   to grade. What each read and found is recorded and shown, never graded.
   No other problem gets this exception.
2. **The oracle imports no tool.** `oracle/` depends on numpy/scipy only.
   Anything that needs a tool object goes in `adapters/`. In `cases/`, only
   the converters (`matpower_to_cgmes.py`, `convert_pypowsybl.py`) import a
   library, lazily; the rest is numpy/scipy.
3. **Same problem for every tool** (see `adapters/solver_adapter.py`): flat
   start on every solve, single slack, no reactive limits, no outer-loop
   controls, generator voltage regulation as the case defines it, tolerance
   `TOLERANCE_PU`. State estimation (`adapters/estimator_adapter.py`): plain
   WLS over the case's measurement set as given, each measurement with its
   own sigma, flat start, the slack angle as the only reference, no
   pseudo-measurements or zero-injection constraints, no bad-data handling,
   tolerance `SE_TOLERANCE` on the state update. AC-OPF
   (`adapters/optimizer_adapter.py`): MATPOWER's formulation (polynomial
   cost; voltage, generator, branch MVA and angle-difference limits), flat
   start where settable, `OPF_TOLERANCE`. Batch power flow
   (`adapters/batch_adapter.py`): every scenario the power-flow problem,
   started from the tool's own solution of the base case (solved from flat
   start in the same timed call), never from another scenario's result, the
   sweep's values given to the tool from plain arrays in the same timed call
   (`set_inputs`: new on every sweep, so part of its cost; its share recorded
   as `input_ms`), joins and base values prepared in `load`, untimed, the
   tool's own thread setting with BLAS pinned to one thread, every scenario
   of every thread count graded. N-1 (`ContingencyAdapter`, same module):
   the same, every outage started from the base-case solution, as
   contingency analysis is done. These two are the exceptions to the flat
   start; a tool that cannot start from the base case says what it does
   instead. DC (`adapters/dc_adapter.py`): MATPOWER's DC model (`makeBdc`:
   b = 1/(x·tap), phase shifts as injections, Gs as load, the case's
   reference bus), angles and from-end flows of every branch row (a tool
   that computes no angles reports `bus_ids=None` and is graded on its
   flows alone, `oracle.dc`); DC N-1
   the N-1 cases' outages on it, solved anew or from the base case's
   sensitivities (both exact in DC). CIM
   (`adapters/cim_adapter.py`): every profile of the case as published,
   from the uncompressed XML; export warm, into an emptied directory;
   validate from files to report in one call, parsing included; cimoxide
   with its own rules, the validators without any (triplets, OpenCGMES) with
   the ENTSO-E CGMES 3.0 shapes `cases.registry.CIM_SHAPES`. Every setting in an adapter
   gets one sentence of justification in its docstring, including what it
   deliberately does not do.
4. **Report, don't fix.** When a tool's importer changes the problem (the
   oracle shows a residual), document it in the adapter docstring and leave it.
   Only change input data if the change provably leaves the power-flow
   equations untouched (`cases.matpower.normalize_for_tools`), and the oracle
   keeps using the raw case so that claim stays checked.
5. **Exact joins only.** Buses are matched to case identifiers by an explicit
   relationship (MATPOWER number, TP-profile terminal or connectivity node),
   never by nearest value, and never by array position without an assertion.
6. **Failures are data.** A tool raises; conftest.py records the real
   exception. Never catch-and-skip in an adapter.
7. **Generators never import adapters.** Reporting reads JSON only (the
   `adapters.REGISTRIES` name lists are the one exception; they load no tool).

## Layout

```
cases/       registry.py (every case: groups, family, grid, problem), matpower.py (.m reader), prep.py (tool inputs),
             truth.py (the power flow behind a state-estimation case), measurements.py (its measurement sets),
             pglib.py (PGLib's reference OPF objectives, read from its BASELINE.md),
             sweep.py (the operating points of a batch case), contingency.py (the outages of an N-1 case),
             gridoxide_matpower.py (vendored MATPOWER->PGM converter, gridoxide 0.0.2),
             matpower_to_cgmes.py (cimoxide converter), convert_pypowsybl.py (pypowsybl converter)
oracle/      ybus.py, residual.py (tier 1), cgmes_sv.py (tier 2), wls.py (state estimation), opf.py (AC-OPF),
             batch.py (batch power flow, tier 1 per scenario), dc.py (DC power flow and DC N-1),
             evaluate.py (entry point),
             cgmes_model.py (tool-free CGMES reader: TN->bus join, converter fidelity),
             check_conversion.py (writes conversion.json)
adapters/    solver_adapter.py (the ABCs), <tool>_adapter.py, estimator_adapter.py + <tool>_se_adapter.py
             (state estimation), optimizer_adapter.py + <tool>_opf_adapter.py (AC-OPF),
             batch_adapter.py + <tool>_batch_adapter.py (batch power flow) and <tool>_n1_adapter.py (N-1),
             dc_adapter.py + <tool>_dc_adapter.py (DC power flow and DC N-1),
             cim_adapter.py + <tool>_cim_adapter.py (CIM import/export/validate), jvm.py (JPype, Java tools),
             cgmes_ids.py, memory.py,
             octave_session.py + matpower_octave/ (MATPOWER's Octave side, timed inside Octave)
benchmarks/  benchmark_template.py (generates tests), conftest.py (selection, failures, metadata),
             <tool>_benchmark.py, <tool>_se_benchmark.py, <tool>_opf_benchmark.py,
             <tool>_batch_benchmark.py, <tool>_n1_benchmark.py, <tool>_dc_benchmark.py,
             <tool>_dcn1_benchmark.py, <tool>_cim_benchmark.py (3 lines each)
tools/       benchmark_data.py (loader, grids, scoreboard) + generate_{site,all}.py,
             palette.py, check_smoke.py (CI's smoke outcomes)
tool-configs/<tool>/pyproject.toml   dependencies of each image (tools pinned exactly)
tool-configs/matpower/Dockerfile      the official Octave image + uv Python + the MATPOWER release
tool-configs/sienna/Dockerfile, julia/   Julia on top of the base image; Project.toml, Manifest.toml,
             setup.jl (registry snapshot), GridBenchSienna (the adapter's Julia half, precompiled)
tool-configs/exapf/Dockerfile, julia/   the same for ExaPF.jl (GridBenchExaPF, CPU backend)
tool-configs/exapf_gpu/Dockerfile, julia/   ExaPF.jl on CUDA: exapf's GridBenchExaPF plus CUDA.jl and
             CUDSS.jl, the CUDA runtime fixed by LocalPreferences.toml (built without a GPU);
             needs-gpu: left out of a default run_benchmark.sh sweep where nvidia-smi fails
tool-configs/juliagrid/Dockerfile, julia/   the same for JuliaGrid.jl (GridBenchJuliaGrid: power flow,
             estimation, OPF with JuMP and Ipopt, batch and N-1 loops)
tool-configs/gpusim2grid/Dockerfile   compiles gpusim2grid (CUDA, cuDSS; not on PyPI) and the lightsim2grid
             it is seeded from (with its C++ headers) from pinned sources; needs-gpu, like exapf_gpu
tool-configs/toop/Dockerfile          ToOp's sources (four of its packages, pure Python) from a pinned commit on
             this lockfile's JAX with CUDA 12 wheels; needs-gpu, DC only, through its PowSyBl backend
             (adapters/toop_dc_adapter.py)
tool-configs/examodelspower/Dockerfile, julia/   the same for ExaModelsPower.jl and MadNLP (GridBenchExaModelsPower:
             AC-OPF only, CPU backend), like powermodels' image
tool-configs/examodelspower_gpu/Dockerfile, julia/   ExaModelsPower.jl on CUDA: examodelspower's
             GridBenchExaModelsPower plus MadNLPGPU, CUDA.jl and CUDSS.jl (MadNLP 0.9 holds them at
             CUDA.jl 5, CUDSS 0.6), the runtime fixed by LocalPreferences.toml; needs-gpu, like exapf_gpu
tool-configs/sparlectra/Dockerfile, julia/   the same for Sparlectra.jl (GridBenchSparlectra, se.jl: estimation)
tool-configs/sparlectra_gpu/Dockerfile, julia/   Sparlectra.jl's CUDA extension: sparlectra's GridBenchSparlectra
             plus CUDA.jl and CUDSS.jl, like exapf_gpu; power flow and batch; needs-gpu
tool-configs/p3s/Dockerfile           compiles p3s's C++/KLU extension (not on PyPI) from pinned sources,
             with OpenMP for its batch solver (libgomp from the same pinned gcc image)
tool-configs/lightsim2grid/Dockerfile   compiles lightsim2grid from its pinned sdist with p3s's compiler
             and flags, in place of the PyPI wheel, so the two C++/KLU solvers share a build
tool-configs/<tool>/pom.xml, jars.sha256   a Java library (opencgmes, powsybl): exact versions, and the
             SHA-256 of every jar they resolve to; built by docker/java-tool.dockerfile
docker/      base.dockerfile, tool.dockerfile, java-tool.dockerfile, docker-compose.yml, build.sh, run_*.sh,
             common.sh (what the run scripts share: problems, groups and result directory of a tool)
tests/       the oracle's own tests (test_wls.py: state estimation, test_opf.py: AC-OPF, test_batch.py and
             test_contingency.py: sweeps and outages, test_dc.py: DC), and the converter's
             (exactness + planted errors)
data/        submodules: benchmark-grids (MATPOWER, PGLib-OPF), CGMES-Test-Configurations,
             application-profiles-library (ENTSO-E's CGMES RDFS and SHACL)
results-docker/  published results: <tool>.json, <tool>-se.json, <tool>-opf.json, <tool>-batch.json, <tool>-n1.json,
             <tool>-dc.json, <tool>-dcn1.json, <tool>-cim.json; gpu/: GPU tools (published with the rest) and any CPU baseline run on their machine
             (conversion.json, the conversion check's record, is written there but not tracked)
docs/index.html  generated site
```

## Commands

```bash
docker/build.sh [tool ...]                     # images (base, harness, tools)
docker/lock.sh                                 # re-resolve every uv.lock and Julia Manifest.toml (review, then commit)
docker/run_benchmark.sh [tool ...] [-- --groups smoke]   # prep, oracle tests, tools, reports
docker/run_benchmark.sh                        # what is published of every tool: a GPU tool into results-docker/gpu/,
                                               # with `large` where tool-configs/<tool>/large-problems says so
docker/run_single.sh pandapower --cases case14,case300 --problems pf,se   # one tool, quick iteration
GRID_BENCH_RESULTS=gpu docker/run_single.sh lightsim2grid --problems pf,batch,n1   # a CPU baseline, into results-docker/gpu/
docker compose -f docker/docker-compose.yml run --rm reports   # regenerate reports only

./setup.sh                                     # native: oracle and case prep only (tools run in images)
uv run pytest tests                            # oracle tests
uv run python -m cases.prep [case ...]         # tool inputs into data/.case-cache/
```

Source is mounted into containers read-only, so editing an adapter needs no
rebuild; changing `tool-configs/` does. Tool containers have no network,
except cgmes2pgm, which reaches its Fuseki sidecar (`docker/fuseki/`) on an
internal compose network; the run scripts stop the sidecar afterwards.

## Adding a tool

1. `adapters/<tool>_adapter.py`: subclass `SolverAdapter`. Set `name`,
   `display_name`, `color` (its language's hue in `tools/palette.py`: Python
   blue, C++ yellow, Julia magenta, Java green, Rust brown; the next free step
   and line pattern of that language, dash-dot for a GPU tool, added to
   `STYLES` and checked with the dataviz validator against every chart the
   tool will share, see the palette's docstring; a reference implementation
   is neutral ink, MATPOWER dashed and PowerModels.jl dotted), `package`, `modules`
   (everything `load` and `solve` import, for the memory baseline), `language`,
   `families`, `settings`. Implement `load`, `solve`, `solution`. Docstring:
   input path, bus-id mapping, and every setting with its justification.
2. Register it in `adapters/__init__.py` (order: by language, as the palette colours them).
3. `benchmarks/<tool>_benchmark.py`: three lines, copy another.
4. `tool-configs/<tool>/pyproject.toml`: copy another, pin the tool exactly
   (a release at least 7 days old; `exclude-newer = "P7D"` enforces it).
   Then `docker/lock.sh` to write its `uv.lock`, and commit both: images
   install exactly the lockfile.
5. A service in `docker/docker-compose.yml`, copy another. A tool that
   needs more than Python packages brings `tool-configs/<tool>/Dockerfile`
   (built by `docker/build.sh` in place of `docker/tool.dockerfile`; see
   sienna's, which adds Julia). One that needs a GPU has an empty
   `needs-gpu` file there; one to be compared on the large batches or OPF
   cases a `large-problems` file, a problem per line.
6. `docker/build.sh <tool> && docker/run_single.sh <tool> --groups smoke`.
   Then check the oracle: on case14 a correct tool shows residuals around
   1e-9 MVA. If it does not, find out why before anything else.
7. `docker/run_single.sh <tool>` for all default cases, then regenerate reports.
8. If the tool has a state estimator: `adapters/<tool>_se_adapter.py`
   subclassing `EstimatorAdapter` (identity taken from the power-flow
   adapter), registered in `ESTIMATORS`, and `benchmarks/<tool>_se_benchmark.py`
   (`create_benchmarks("<tool>", "se")`). The run scripts pick it up and
   write `<tool>-se.json`. On `case14~exact` a correct estimator shows J
   around 1e-20 and a step around 1e-15: signs, units and branch ends first.
   An AC-OPF the same way: `adapters/<tool>_opf_adapter.py` on
   `OptimizerAdapter`, in `OPTIMIZERS`, `create_benchmarks("<tool>", "opf")`,
   `<tool>-opf.json`; the solution carries the dispatch of every online
   generator, keyed by gen row. On `pglib_opf_case14_ieee` a correct tool is
   feasible to about 1e-4 MVA and 9e-6 below PGLib's rounded reference.
   Batch power flow the same way: `adapters/<tool>_batch_adapter.py` on
   `BatchAdapter` (a native batch API, timed per thread count) or
   `LoopBatchAdapter` (the base case, then every scenario from its solution
   on the power-flow adapter's model, one thread), in `BATCHES`, `create_benchmarks("<tool>", "batch")`,
   `<tool>-batch.json`. Scenarios are joined by bus number and gen row, in
   `load`; `set_inputs`, timed, turns the sweep's arrays into what the API
   takes, in bulk. Give it another sweep (the scenarios reversed) and check
   that the result follows. On
   `case14#sweep` a correct tool shows residuals around 1e-9 MVA on all 100
   scenarios, at every thread count. N-1 likewise: `<tool>_n1_adapter.py`
   on `ContingencyAdapter` or `LoopContingencyAdapter`, in `CONTINGENCIES`,
   `create_benchmarks("<tool>", "n1")`, `<tool>-n1.json`; outages are joined
   by branch row (with from and to bus to assert). On `case14#n1` a correct
   tool passes all 19 outages. DC: `adapters/<tool>_dc_adapter.py` with
   a `DcAdapter` and a `DcContingencyAdapter` (`adapters/dc_adapter.py`,
   returning a `DcSolution`: angles per bus number, from-end flows per
   branch row), in `DC` and `DC_CONTINGENCIES`, `create_benchmarks("<tool>",
   "dc")` and `"dcn1"`, `<tool>-dc.json` and `<tool>-dcn1.json`. On
   `case14#dc` a correct tool balances to 1e-13 MW and its flows equal
   MATPOWER's `rundcpf` (branch 1-2: 147.84 MW). A CIM library (most have no power-flow
   adapter): `adapters/<tool>_cim_adapter.py` on `CimAdapter` (`load`,
   `export`, `counts`, and `validate` with `validates = True` if it has a
   validator), in `CIM`, `create_benchmarks("<tool>", "cim")`,
   `<tool>-cim.json`. Read from the published files, never a zip prepared
   for it; never write next to them (the checkout is read-only in the
   containers; natively, triplets once wrote over a fixture). A Java library
   is a `tool-configs/<tool>/pom.xml` (exact versions) on
   `docker/java-tool.dockerfile`, started through `adapters/jvm.py`; run
   `docker/lock.sh` for its `jars.sha256`. On `cgmes_svedala#cim` a library
   reads 90 lines, 39 generators, 73 loads and 56 substations.
9. Add the tool's smoke outcomes to `benchmarks/smoke_expectations.json`.
   The CI matrix (`.github/workflows/smoke.yml`) is held to ten tools that
   reach every problem and runtime; add the tool there only if it brings
   one they do not (and then drop the one it covers). CI checks each
   smoke case against its known outcome (`tools/check_smoke.py`), including
   expected oracle rejections, so a documented finding is not a CI failure
   but a change in any outcome is. Update an entry only when a behaviour
   change is understood.

## Case families

`matpower` (meshed transmission), `distribution` (radial feeders and
generated MV/LV grids, same `.m` format and grading), `cgmes` (conformity
fixtures, graded against their SV), `converted-<converter>` (MATPOWER
cases converted to CGMES, graded by the tier-1 residual against the original
`.m`), and `se-matpower`, `se-distribution` (state estimation: a case plus
a measurement scenario, `exact` or `noisy`, generated from the case's own
power flow and graded by `oracle.wls`), and `opf-pglib` (AC-OPF on
PGLib-OPF v23.07, keyed by PGLib's names, graded by `oracle.opf` against
the `.m` and PGLib's reference objective), and `sweep-matpower`,
`sweep-distribution` (batch power flow: a case plus 100 operating points,
keyed `<case>#sweep`, each scenario graded by tier 1 in `oracle.batch`),
and `n1-matpower` (N-1: a transmission case plus its outages, keyed
`<case>#n1`, each graded the same way against the case with that branch
out; radial grids have no outage that keeps them connected), both also
large for the GPU tools (`<case>#sweep-1k` and `-10k`, 1 000 and 10 000 operating points, and
`<case>#n1-full`, every outage that converges; group `large`, an opt-in
group, `OPT_IN_GROUPS`: prepared and run only when asked for, published
like the default groups), and
`dc-matpower`, `dcn1-matpower` (DC power flow on the default transmission
cases, keyed `<case>#dc`, and the N-1 cases' outages on the DC model,
`<case>#dcn1`, and every non-islanding outage of them, `<case>#dcn1-full`,
thousands per case; graded by `oracle.dc`: the nodal balance with the
tool's angles and the flows against the oracle's own solution, for N-1
from the base case's factorization and a rank-one update per outage), and
`cim-cgmes` (CIM import, export and validation: a CGMES fixture read whole,
SV included, keyed `<case>#cim`, timed and not graded). A tool declares the families it
reads in `SolverAdapter.families`. Converted cases are keyed
`<case>@<converter>`, state-estimation cases `<case>~<scenario>`; a case's
`problem` ("pf", "se", "opf", "batch", "n1", "dc", "dcn1" or "cim") says which adapter solves it. Branch on a case's input
format with `is_cgmes(case)` (the `format` field), never on its family.

Only exact conversions are solved: `SOLVED_CONVERTERS` in the registry.
pypowsybl's export is converted and graded (`oracle/check_conversion.py`),
but its cases are in no group, because it is not the problem in the `.m`
(no slack, Ybus and setpoints off) and tools on it would only grade the
converter again. They stay runnable by name.

`oracle/cgmes_model.py` must stay independent of both converters: it is
ElementTree only, and must not import cimoxide or pypowsybl. When a converter
and the checker disagree, check the reading of CGMES against a third party
(the pypowsybl export, a tool's importer) before changing either.

## Reports

`tools/generate_all.py` writes `docs/index.html` (whose charts and tables
are drawn in the browser from the data embedded in it) from the JSON in a
results directory; run it (or the `reports` compose service) after any
change to `tools/`, and commit what it writes. Conventions:

- The problem tabs are grouped by the model they solve on (AC, DC, CIM:
  `MODELS` in the template), and every section title names the problem in
  full (`PROBLEM_TITLE`), so a table read on its own says whether it is AC
  or DC. A new problem goes in both.
- A problem's method is a sentence and its facts (start, tolerance, grading:
  `<dl class="facts">`), with the whole paragraph under "Full method"; change
  the two together. A control that changes the view belongs in the URL
  (`readHash`, `writeHash`), so a link opens what its sender saw. What
  every problem shares, the GPU tools' note included, goes in "How every
  problem is measured", which keeps the chart near the top.
- A problem's results read speed first, then correctness: chart, timing table,
  thread scaling; then scoreboard, accuracy, failures. The chart marks every
  verdict (hollow: rejected), so no speed number is shown without one.
- Under the chart, `chartMissing` names the tools with no result on a plotted
  case: a failing tool has no point, and the scoreboard is further down. The
  last table lists each tool's version, commit and device; a tool built from
  an untagged commit records it (`settings` or `dependencies`, "commit").
- Only cases in the default and opt-in groups (`DEFAULT_GROUPS`,
  `OPT_IN_GROUPS`) are published (`benchmark_data.load`); a case run by
  name stays in its JSON.
- Tables are split by `grid` (transmission, distribution, fixtures), not by
  family: a converted case is a row under the case it came from, with an
  input column, so what the input route changes is one row apart.
- The chart shows one input at a time (one line per tool needs one
  input); for state estimation, the input is the measurement scenario, for
  OPF the operating condition (typical, congested, small angle difference).
- Batch power flow and N-1 are shown per scenario or outage (the call's
  median over its size), at one thread and at each tool's fastest thread
  count, with a thread-scaling plot (small multiples, one per case) for
  APIs that take a thread count.
  A sweep's time includes its input (`input_ms`, shown on hover); a tool
  whose results predate that is named under the chart until it is rerun.
  Scaling numbers depend on the machine: `grid_bench.cpus` in each JSON
  records the cores the run had. Large batches (group `large`) are timed
  at one thread and every core only, 10 000-point sweeps at every core only
  (`case_thread_counts`; the 1-thread view shows `·` there): the counts
  between would cost a CPU baseline hours, and the plot has them from the
  default cases.
- CIM has operations instead of a solve (Import, Export, Validate,
  Memory, the last with its own selector: import, import + export,
  validate, each measured in a fresh process by `adapters/memory.py`); its scoreboard is "done of all" per operation, and in place of
  the accuracy table it shows what each tool read and found, ungraded.
- A problem's method is shown with its results (a `data-kind` paragraph of
  the template's `methods`); "How every problem is measured" keeps only what
  all share.
- GPU and CPU tools share one view per problem: each solver runs on the
  hardware it would be run on, so a comparison is of solver and hardware
  together, and the page names both machines. `load` reads the top level and
  the GPU tools of `results-docker/gpu/` (a tool is a GPU tool when its JSON
  records a device, `dependencies.gpu`); a CPU baseline there compares the
  two machines and is not published. `machines` stops the report if one
  problem's CPU tools, or its GPU tools, ran on different CPUs or devices, so
  a move to other hardware reruns all of them. The run scripts put a GPU
  tool's (`needs-gpu`) results in `gpu/`, all of them: the same problem at
  the top level too would stop the report. They add the `large` cases for
  the problems named in `tool-configs/<tool>/large-problems`: the GPU tools',
  and those of the CPU tools chosen to compare with them. A run writes each
  tool's JSON whole, so `--groups large` alone would drop the other cases
  from it. A large case a tool was not asked to run shows
  `·` (`skipped`), never a failure. The default thread view is the fastest
  count, which is the comparison; GPU tools have no thread count and are
  left out of the 1-thread view.

## Adding a case

Add it to `CASES` in `cases/registry.py` with its groups. MATPOWER cases
come from the `data/benchmark-grids` submodule, and new data goes there
first (with its provenance), never directly into this repo. A `.m` file
must be plain data: MATPOWER's distribution files convert units in MATLAB
code that no importer runs, so the registry reads the submodule's
`matpower-plain/` copies (`tests/test_cases.py` guards this). CGMES cases
need an SV profile, which is used as the reference and never given to a tool.

## Pinning

Everything a build fetches is pinned; keep it that way. Base images and the
uv image by digest, CPython by exact version (`docker/base.dockerfile`),
Python packages by the committed `tool-configs/*/uv.lock` (and `uv.lock` for
the native path), Julia by the official image's digest and Julia packages by
`tool-configs/*/julia/Manifest.toml`, resolved against the General
registry at a commit at least 7 days old (`REGISTRY_COMMIT` in `setup.jl`;
move it forward deliberately, like `exclude-newer`; the one exception is
sparlectra, pinned to its newest release on purpose, see its `setup.jl`;
p3s likewise, through `exclude-newer-package` in its `pyproject.toml`,
and gpusim2grid, at the commit of its newest release, see its Dockerfile; ToOp, which has none either, at a commit of its
main branch at least 7 days old, its tarball by SHA-256),
the Fuseki jar by SHA-256 (`docker/fuseki/Dockerfile`), GNU Octave by the
official image's digest and the MATPOWER release zip by SHA-256
(`tool-configs/matpower/Dockerfile`), the gcc image by digest and the
SuiteSparse and p3s source tarballs by SHA-256 (`tool-configs/p3s/Dockerfile`),
the same gcc image and the lightsim2grid sdist by SHA-256
(`tool-configs/lightsim2grid/Dockerfile`),
NVIDIA's CUDA devel image by digest and the cuDSS, lightsim2grid sdist and
gpusim2grid tarballs by SHA-256 (`tool-configs/gpusim2grid/Dockerfile`),
the Maven and JRE images by digest and every jar of a Java library by
SHA-256 (`tool-configs/*/jars.sha256`, checked by
`docker/java-tool.dockerfile`; its pom pins versions at least 7 days old),
the ENTSO-E shapes and vocabularies by the `application-profiles-library`
submodule's commit, the CI checkout action by commit. Do not add `apt`/`apk` installs. To
update anything, change the pin deliberately and say why in the commit.

## Style

Flat over nested, functions over classes unless there is state, no
defensive try/except (tools raise, conftest records), no hardcoded tool
names outside adapters and the registry. Comments explain why, not what.
