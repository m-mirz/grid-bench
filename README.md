# grid-bench

A benchmark of power system analysis software. Inspired by
[cim-bench](https://github.com/Haigutus/cim-bench), which compares how fast
tools *read* CGMES grid models, grid-bench compares what the tools are for:
**solving** them. It does not stop at speed. Every solve is checked by an
oracle that none of the tools under test takes part in.

v1 covers AC power flow in sixteen tool setups:
[pandapower](https://github.com/e2nIEE/pandapower) and its
[parallel solver p3s](https://github.com/e2nIEE/parallel-pandapower-solver) (C++/KLU),
[lightsim2grid](https://github.com/Grid2op/lightsim2grid),
[PyPSA](https://github.com/PyPSA/PyPSA),
[power-grid-model](https://github.com/PowerGridModel/power-grid-model),
[pypowsybl](https://github.com/powsybl/pypowsybl) (OpenLoadFlow),
[VeraGrid](https://github.com/SanPen/VeraGrid),
[Sienna](https://github.com/Sienna-Platform) (PowerFlows.jl),
[ExaPF.jl](https://github.com/exanauts/ExaPF.jl) (GPU-oriented: on its CPU backend, and on
an NVIDIA GPU as `exapf_gpu`),
[gpusim2grid](https://github.com/Grid2op/gpusim2grid) (lightsim2grid's GPU companion, CUDA and cuDSS),
[Sparlectra.jl](https://github.com/Welthulk/Sparlectra.jl) (on the CPU, and on an NVIDIA GPU as
`sparlectra_gpu`),
[JuliaGrid.jl](https://github.com/mcosovic/JuliaGrid.jl),
[rustpower](https://github.com/chengts95/rustpower) (Rust, KLU),
[MATPOWER](https://matpower.org) on GNU Octave, and power-grid-model on CGMES
through [cgmes2pgm](https://github.com/SOPTIM/cgmes2pgm_suite).

Beside the solvers, five CIM libraries are timed on reading, writing and
validating CGMES, as cim-bench does:
[cimoxide](https://github.com/m-mirz/cimoxide),
[triplets](https://github.com/Haigutus/triplets),
[OpenCGMES](https://github.com/SOPTIM/OpenCGMES),
[PowSyBl](https://github.com/powsybl/powsybl-core)'s CGMES model, and pypowsybl
(see [CIM import, export and validation](#cim-import-export-and-validation)).

**Results:** [site](docs/index.html) (charts of time and memory against case size, sortable and filterable tables, hover detail)

## What it found

Numbers are on the [site](docs/index.html); each finding
is traced to its cause in the tool's adapter docstring (`adapters/`).

- **lightsim2grid is the fastest correct solver** on every MATPOWER case but
  one (17 ms for 9,241 buses), and that one is an importer difference, below.
- **Several importers solve a different problem than the case defines, and
  converge without complaint.** The oracle names each difference:
  - pypowsybl's MATPOWER importer puts a transformer's line charging on one
    side instead of splitting it; Sienna's keeps only one half.
  - PyPSA and VeraGrid let offline generators keep regulating voltage;
    lightsim2grid and VeraGrid make online generators on PQ-typed buses
    regulate.
  - pandapower's `from_mpc` rewrites branches into physical units and loses
    fidelity on 3 of 7 transmission cases.
  - VeraGrid solves a case whose `baseMVA` is not 100 wrongly; PyPSA imports
    open tie switches as closed.
  - Sienna builds Ybus in single precision (residuals of 1e-5 to 1e-3 MW
    where others reach 1e-9), and cannot parse pure phase shifters.
  - ExaPF.jl also makes online generators on PQ-typed buses regulate
    (found on case2848rte, now run by name only); its parser requires `gencost`, so it gets the `.m` with
    a zero cost appended where a case has none.
- **Read as CGMES, some of those problems disappear.** pypowsybl solves every
  cimoxide-converted case exactly, including the three its MATPOWER importer gets
  wrong. The CGMES importers have their own losses: pandapower dropped the
  sign of negative reactances in 3.3.3 (3.5.6 reads none of these files), VeraGrid drops phase shifts.
- **power-grid-model's** experimental voltage regulation either diverges or
  holds the slack off its setpoint, on every MATPOWER case.
- **Sparlectra.jl's model is exact** (every MATPOWER case it converges on passes).
- **cgmes2pgm is built for state estimation:** generators become fixed P/Q
  injections and the slack sits at nominal voltage, so its power flow misses
  the case by design.
- **CGMES fixtures:** only pypowsybl solves RealGrid (6,051 nodes).
- **Container isolation caught a mislabelled number:** with lightsim2grid
  installed, `pandapower.runpp` silently hands its solve to lightsim2grid,
  which made "pandapower" look 3x faster
  ([CONTAINERIZATION_VALIDATION.md](CONTAINERIZATION_VALIDATION.md)).

## Why an oracle

Comparing tools against each other cannot tell you which one is right. In
gridoxide's benchmark, five tools agreed on case14 to three decimals and all
five were wrong the same way, because their shared reference had a
conversion bug. A residual check against the case's own equations found
four real bugs the five-way comparison had missed.

So every result is graded in up to three tiers, strongest first:

1. **Residual (MATPOWER cases, and their CGMES conversions).** The benchmark
   builds its own Ybus from the `.m` file (`oracle/ybus.py`, following
   MATPOWER's `makeYbus.m`) and evaluates `ΔS = V·conj(Ybus·V) − S` with the
   tool's voltages: P and Q where the case specifies them, |V| against
   generator setpoints.
2. **Published solution (CGMES fixtures).** Deviation from the SV profile
   the fixture ships. Buses are joined through the case's own TP profile,
   never by nearest voltage.
3. **Agreement between tools.** Reported, and labelled the weakest evidence.

The oracle is tested before any tool (`tests/test_oracle.py`): Ybus against
a network written out by hand, and a planted reactance sign flip that must
be caught.

## Same problem for every tool

Every adapter configures its tool to solve the same problem, and its
docstring justifies each setting and what it deliberately does not do:

- the tool's *own* solver (pandapower would otherwise hand off to lightsim2grid)
- flat start on **every** solve, so repeated timings do not warm-start;
  in batch power flow and N-1 the base case starts flat and every scenario
  or outage from its solution, solved in the same timed call
- one slack bus, the case's own
- no reactive limits, no outer-loop controls (taps, phase shifters, switched shunts)
- generator voltage regulation as the case defines it, including a remote
  regulated terminal in CGMES
- convergence tolerance 1e-8 p.u. on the power mismatch where the tool
  exposes one

## How it is measured

- **Solve (the headline):** one persistent model per tool and case, one
  untimed warm-up solve (JIT, first symbolic factorization), then repeated
  solves until 2 s are filled; the median is reported.
- **Import:** file to model, median of 3 cold loads after one warm-up load
  (one load where that took over 5 s).
  Input conversion the benchmark does itself (`cases/prep.py`) is never
  timed.
- **Memory:** peak RSS of a freshly spawned process after loading and
  solving, minus the peak after merely importing the tool. For batch power
  flow and N-1 that solve is on every core where the tool takes a thread
  count, so it includes what each thread keeps.
- **Failures are results:** non-convergence, importer crashes and timeouts
  are recorded with the tool's real exception.
- **Isolation:** one container per tool, no network, run one at a time.
  Everything a build fetches is pinned (images by digest, packages by
  lockfile, downloads by SHA-256; see [AGENTS.md](AGENTS.md#pinning)), and
  tool releases are at least a week old (one documented exception).

## State estimation

Weighted least-squares state estimation for pandapower, power-grid-model,
VeraGrid, Sparlectra.jl and JuliaGrid.jl, on the same MATPOWER cases. Each case gets a
measurement set generated from its own power flow, which is solved tool-free
by `cases/truth.py` and checked by the tier-1 residual. There are two
scenarios. `~exact` measures |V| and P/Q injections at every bus without
noise, so its optimum is the true state. `~noisy` measures |V| at generator
buses, P/Q injections at every bus and P/Q flows at every branch's from end,
with seeded Gaussian noise and per-measurement sigmas.

The oracle (`oracle/wls.py`) does not solve the problem itself. It rebuilds
h(x) and the Jacobian from the `.m` and accepts an estimate when one
Gauss-Newton step from it moves it by at most 1e-6 and its J is no larger
than J at the true state. The error against the true state is recorded for
information only: with noise, the right answer is the WLS optimum, not the
truth. MATPOWER's own estimator (`extras/se`) cannot state this problem: it
takes one sigma per measurement class and injections only at generators.
`adapters/estimator_adapter.py` explains why.

## Optimal power flow

AC optimal power flow for MATPOWER (MIPS), pandapower (PIPS), VeraGrid
(its own interior-point solver), JuliaGrid.jl and PowerModels.jl (both Ipopt with MUMPS) and
ExaModelsPower.jl (MadNLP with MUMPS, on its CPU backend; on a GPU, with
MadNLPGPU and cuDSS), on
PGLib-OPF v23.07: typical conditions
from 14 to 2,869 buses (9,241, 19,402 and 78,484 in the `large` group), and the congested (`__api`) and small
angle-difference (`__sad`) variants of case14, case118 and case300. Every
tool solves MATPOWER's AC-OPF (polynomial cost; voltage, generator, branch
MVA and angle-difference limits) from a flat start. The oracle
(`oracle/opf.py`) solves nothing. It checks the solution's power balance
and every limit against the `.m`, recomputes its cost, and accepts it at
most 0.01 % above PGLib's published reference, which is a local optimum
given to five digits. It is checked against an independent solve in the
tests. PowerModels.jl with Ipopt is the solver behind PGLib's own
references; like MATPOWER, it is drawn as a reference line (dotted) and
graded like every other tool.

## Batch power flow

How fast a tool solves many operating points of one grid, the workload of a
time series or a Monte-Carlo study, and how that scales with threads. Each
`<case>#sweep` is a MATPOWER case with 100 operating points
(`cases/sweep.py`): every bus's demand along a daily curve between 60 % and
100 % of the case with 5 % noise per bus, generators redispatched in
proportion. Every tool solves the base case from a flat start and then
every scenario, the power-flow problem above, in one timed call. That call
starts from plain arrays of the sweep's demand and generation, because a
study's values are new on every sweep: turning them into what the tool's API
takes (its own element order and units, a table, a list of dicts) is timed
too, and recorded separately (`input_ms`). Reading the grid and matching the
arrays' columns to its elements, once per grid, is not. Each
scenario starts from the tool's own base-case solution, as a sweep from a
solved base case is run (and as N-1 starts its outages); never from another
scenario's result, so scenarios stay independent. Tools run:

- through its own batch API, at 1, 2, 4, … threads up to every core the
  run has: power-grid-model (`calculate_power_flow` with update data), p3s
  (`solve_batch`, OpenMP), lightsim2grid (`InjectionSweepCPP`), Sparlectra.jl
  (`runInjectionBatch`, worker processes from 1000 buses, also on a GPU as
  `sparlectra_gpu`);
- through its own batch API on one thread: PyPSA (snapshots), VeraGrid
  (time-series driver), Sienna (PowerFlows' time steps), ExaPF.jl
  (`BlockPolarForm`, one block-diagonal Newton system, CPU backend, and on
  a GPU as `exapf_gpu`, where the blocks run in parallel), and on a GPU
  gpusim2grid (`InjectionSweepGPU`, a fixed 4 Newton steps per scenario);
- as a loop of its single solve, where it has no batch power flow:
  pandapower, pypowsybl, JuliaGrid.jl, MATPOWER.

power-grid-model takes no start voltages, so its scenarios start flat.
The oracle (`oracle/batch.py`) grades every scenario of every thread count
with tier 1 against the case with that scenario's demand, so a race between
threads, or a batch API that reuses one scenario's result, cannot pass.
Times are reported per scenario. Speedups depend on the machine: each result
records the cores it ran on.

## N-1 contingency analysis

Each transmission case `<case>#n1` comes with 200 single-branch outages
(`cases/contingency.py`; case14 has only 19), chosen in a seeded order. Each
one keeps the grid connected, and its power flow converges from the base
case. Every tool solves the base case from a flat start and then every
outage, in one timed call. Each outage starts from the tool's own base-case
solution, as contingency analysis is done in practice, the same start as
the batch's scenarios. Tools run through their contingency API where
they have one:

- at 1, 2, 4, … threads: lightsim2grid (`ContingencyAnalysisCPP`), p3s
  (`solve_batch_contingency`, OpenMP), pypowsybl (OpenLoadFlow's security
  analysis, `threadCount`), and power-grid-model (a batch with branch status
  updates; it takes no start voltages, so its outages start flat);
- on one thread: VeraGrid (`ContingencyAnalysisDriver`), ExaPF.jl (its
  line-contingency block formulation, one Newton system for every outage;
  also on a GPU, `exapf_gpu`) and gpusim2grid (`ContingencyAnalysisGPU`,
  on a GPU, a fixed 4 Newton steps per outage);
- as a loop of single solves with the branch taken out: pandapower,
  Sienna (which rebuilds its power-flow data for each outage), Sparlectra.jl,
  JuliaGrid.jl and MATPOWER.

PyPSA is not run: it has no AC contingency analysis, and a loop of its
single solves took about 25 minutes per call on case9241pegase.

The oracle grades every outage of every thread count with tier 1 against the
case with that branch out of service.

## DC power flow and DC N-1

The linearised power flow that remedial-action and market tools run in
bulk, on MATPOWER's DC model (`makeBdc`): branch admittance 1/(x·tap),
resistance and charging left out, phase shifts as injections, shunt
conductance as load, the case's reference bus. `<case>#dc` covers every
default transmission case, `<case>#dcn1` the N-1 cases' 200 outages, and
`<case>#dcn1-full` every outage that keeps the grid connected: 1430 on
case1354pegase, 3804 on case2869pegase and 14384 on case9241pegase, as a
full security assessment runs it.
A tool reports bus angles and from-end branch flows. The oracle
(`oracle/dc.py`) checks two things to 1e-3 MW:

- the nodal balance |Bθ − P| with the tool's angles, whatever its
  reference angle;
- the flows, against the oracle's own solution of the model.

An outage may be solved anew or from the base case's sensitivities
(LODF, PTDF): both are exact in DC.

- MATPOWER: `rundcpf`, and a loop of it for N-1 (the reference).
- lightsim2grid: `dc_pf`, and `ContingencyAnalysisCPP` on its DC algorithm,
  threaded.
- lightsim2grid (LODF): its sensitivity path (`get_lodf`), the same method
  as ToOp, on one CPU core (it has no thread setting). Exact on every DC N-1
  case, full ones included; `get_lodf` builds the whole branch × branch
  matrix, 7.9 s on case9241pegase, whatever the number of outages.
- pypowsybl: OpenLoadFlow's `run_dc` and its DC security analysis,
  threaded.
- PyPSA: `lpf`, DC power flow only.
- ToOp (Elia Group's topology optimizer): its JAX DC solver on a GPU,
  reading the case through PowSyBl's MATPOWER importer. Flows come from PTDF in the base case and
  LODF per outage, all outages in one batched call. It computes no angles,
  so it is graded on its flows alone, marked "(flows)" on the site.

## CIM import, export and validation

The CIM libraries are timed on the Svedala and RealGrid CGMES 3.0
conformity models (`<case>#cim`), every profile (SV included) read from the
published XML files:

- **Import**: the files into the library's model: triples for triplets,
  OpenCGMES (Apache Jena) and PowSyBl's `CgmesModel` (RDF4J), typed objects
  for cimoxide, and a network model for pypowsybl, which converts CGMES.
- **Export**: that model written back as CGMES RDF/XML, warm, into an empty
  directory.
- **Validate**: the files to a violation report in one call, parsing
  included, because cimoxide's Python API validates files only. cimoxide
  runs its own rules; triplets (on polars and oxigraph) and OpenCGMES (with
  Jena SHACL), which have none, get the ENTSO-E CGMES 3.0 SHACL shapes from
  the `application-profiles-library` submodule. PowSyBl and pypowsybl have
  no validator.

These numbers are the one exception to the oracle: like cim-bench, they are
timed, not graded. The libraries read CGMES into different models and
validate against different rules, so there is no single right answer. The
site shows what each read and found, next to the times. Peak memory is
measured for each operation in a fresh process: import, import plus one
export, and one validate. OpenCGMES and PowSyBl run in-process through
JPype, the JVM's memory included.

## Cases

Chosen for what they exercise, not just their size (`cases/registry.py`):

| group | cases | purpose |
|---|---|---|
| smoke | case14, case33bw, CGMES PowerFlow | pipeline check; timing is call overhead |
| scaling | case118, case300, PEGASE 1354 / 2869 / 9241, GO Competition 19402 (power flow and DC), generated MV/LV grids mvlv1004 / 10616 / 29840, CGMES Svedala / RealGrid | the timing headline |
| feature | case300, case3120sp, feeders case4_dist / case18 / case33bw, CGMES MicroGrid-BE / MiniGrid | the accuracy headline: line charging, negative reactances, PV buses without generators, offline equipment; radial feeders with high R/X and heavy loading |

Each step of a timing series is at least twice the size of the one before.
A second case of about the same size stays only where it shows a modelling
difference of its own, and only for that problem: case3120sp, the size of
case2869pegase, is run for AC power flow alone.

case1888rte, case2848rte and case6495rte are in no group: no tool tested
solves them from a flat start (they diverge, or reach a low-voltage root
the oracle rejects). They stay runnable by name (`--cases case2848rte`).

Reports group the cases by grid: meshed **transmission** grids, radial
**distribution** grids (literature feeders, and power-grid-model's generated
MV/LV grids down to 0.67 p.u.), and the ENTSO-E **CGMES fixtures**. MATPOWER
files come from the [benchmark-grids](https://github.com/m-mirz/benchmark-grids)
submodule (feeders as plain-data copies, since their unit conversions are
MATLAB code no importer runs); CGMES from
[CGMES-Test-Configurations](https://github.com/m-mirz/CGMES-Test-Configurations).

**Transmission cases as CGMES.** The fixtures have a weak reference and no
size ladder, so the transmission cases are also converted to CGMES 3.0 and
graded against the original `.m`. Two converters are checked without any
tool (`oracle/check_conversion.py`): the one written for this benchmark on
[cimoxide](https://github.com/m-mirz/cimoxide) (`cases/matpower_to_cgmes.py`)
is exact, so tools solve its output; pypowsybl's MATPOWER import + CGMES
export is not (no slack, Ybus off by up to 3e-4, setpoints missing), so its
output is graded but not solved by default.

## How each tool is driven

| tool | MATPOWER input | CGMES input | solver |
|---|---|---|---|
| pandapower | `from_mpc` (.mat) | `from_cim` (3.5.6 fails on files with lines; fixed upstream, not released yet) | `runpp`, NR, numba |
| pandapower (p3s) | `from_mpc` (.mat) | `from_cim` (no slack for p3s: it reads only `ext_grid`) | `NewtonPowerflowCpp` (nr_klu, KLU), its own Ybus |
| lightsim2grid | `init_from_matpower` (.mat) | — | `NRSing_KLU` (single-slack NR, KLU), built from its sdist with p3s's flags |
| PyPSA | `import_from_pypower_ppc`, transformers as pi-model | — | `pf()` |
| power-grid-model | PGM JSON via `gridoxide.matpower` | — | NR with experimental voltage regulators |
| pypowsybl | `network.load` (.mat) | `network.load` (zip); slack from `referencePriority` | OpenLoadFlow |
| VeraGrid | `parse_matpower_file` (.m) | `open_cgmes` | NR |
| Sienna | `PowerSystems.System` (.m) via juliacall | — | PowerFlows.jl NR (KLU) |
| ExaPF.jl | `PowerFlowProblem` (.m) via juliacall, CPU backend | — | polar NR, AD Jacobian (KLU) |
| ExaPF.jl (GPU) | the same, CUDA backend | — | polar NR, AD Jacobian (cuDSS) |
| gpusim2grid | lightsim2grid's `init_from_matpower` (.mat) | — | NR on CUDA (cuDSS); batch and N-1 a fixed 4 steps |
| Sparlectra.jl | `createNetFromMatPowerFile` (.m) via juliacall | `importCGMES` (zip) | rectangular NR (KLU or UMFPACK) |
| Sparlectra.jl (GPU) | the same | the same | rectangular NR, only the linear systems on the GPU (cuDSS); the batch wholly |
| JuliaGrid.jl | `powerSystem` (.m, comments dropped) via juliacall | — | polar NR (KLU) |
| rustpower | `from_mpc` (.mat) via `PowerGrid.from_pandapower`, buses renumbered 0..n-1 | — | NR (KLU), its own Ybus; drops pandapower's `impedance` branches |
| MATPOWER | `loadcase` (.m), in GNU Octave | — | `runpf`, NR (UMFPACK) |
| PGM via cgmes2pgm | — | upload to a Fuseki sidecar, `CgmesToPgmConverter` | PGM 1.12 NR (generators as fixed P/Q) |

Every tool reads the case through its **own importer** wherever it has one.
The Julia tools run inside the benchmark process through
[juliacall](https://github.com/JuliaPy/PythonCall.jl), with their Julia half
precompiled into the image so no timing includes the JIT. MATPOWER, the
reference implementation (drawn dashed), is timed inside Octave with
tic/toc, so the bridge to it is in no number; it runs MATPOWER 8's default
MP-Core, which Octave executes slowly, so these are not MATLAB's numbers.

## Running it

```bash
git clone --recurse-submodules https://github.com/m-mirz/grid-bench && cd grid-bench
docker/build.sh                                  # base, harness and tool images
docker/run_benchmark.sh                          # everything: prep, oracle tests, tools, reports
docker/run_single.sh pypowsybl --cases case300   # one tool, some cases
docker/run_single.sh pgm --problems pf,batch     # one tool, some problems
```

Without containers, `./setup.sh` (needs [uv](https://docs.astral.sh/uv/)) sets up
the oracle and case preparation for development; the tools run only in their images.

`exapf_gpu` (ExaPF.jl on CUDA), `sparlectra_gpu` and `gpusim2grid` need an NVIDIA GPU and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)
to run, not to build; a default sweep leaves them out where `nvidia-smi` fails.
`GRID_BENCH_GPU=<n>` picks the device (default 0). Their results go to
`results-docker/gpu/`, and the site shows them with the CPU tools, each solver
on the hardware it would be run on, with both machines named. A CPU baseline
run there (`GRID_BENCH_RESULTS=gpu docker/run_single.sh lightsim2grid`) shows
what the machines change and is not published. The `large` group
adds batches sized for a GPU (1 000 and 10 000 operating points, every outage of the
N-1 cases) and larger OPF cases: 100 scenarios or 200 outages leave a GPU
mostly idle. Only the tools that name them in
`tool-configs/<tool>/large-problems` run them. With `--groups large`, pass the
default groups too, since each run rewrites the tool's JSON.

Published numbers in `results-docker/` come from otherwise idle machines, one
for the CPU tools and one for the GPU tools (the report stops if either set
mixes hardware within a problem), recorded with CPU, OS and git commit. CI only
checks that the harness works. For an A/B comparison, interleave the runs
(A, B, A, B).

## Adding a tool

See [AGENTS.md](AGENTS.md#adding-a-tool): one adapter, one three-line
benchmark file, one `tool-configs/<tool>/pyproject.toml`, one compose service.

## Credits

The adapter/container/report architecture follows
[cim-bench](https://github.com/Haigutus/cim-bench). The methodology (warm
timing, justified settings, the residual oracle, per-tool bus mappings)
comes from gridoxide's `scripts/bench`, from which `oracle/residual.py`,
`oracle/cgmes_sv.py` and `cases/matpower.py` are ported.

Licensed under Apache-2.0.
