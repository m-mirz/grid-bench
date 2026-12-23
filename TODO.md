# TODO

## Before the next full run

One run of every tool on one machine replaces all published results: they
predate gridoxide's `Model` API, the memory of batch and N-1 on every core,
and the two grids added on 2026-12-23, and the CIM ones are from another
machine.

- Update the tool pins. Most are from October 2026, and lightsim2grid,
  pandapower, pypowsybl, PyPSA, rustpower and VeraGrid (a major version) have
  since had releases; the Julia packages are not checked yet. One tool at a
  time, with its smoke cases.
- Try the new cases on every tool, by name: `pglib_case19402_goc` (power flow
  and `#dc`), and `pglib_opf_case78484_epigrids` on those that run the large
  OPF cases. A solve over 15 minutes passes the test's timeout: `too_slow`.

## Faster runs

- The memory measurement (`adapters/memory.py`) starts a process per case.
  For a Julia or GPU tool that is start-up and compilation each time: about 30
  of examodelspower_gpu's 47 minutes. One process measuring every case in
  turn would save it, if a case's peak does not carry over to the next.
- `SLOW_SOLVE_SECONDS` at 10 instead of 30 would save about a tenth of the
  solving time. The first round of a 10 to 31 s solve is within 1.7 % of the
  median of five for nine in ten, but up to 9 % off.
- A CPU-optimized machine for the CPU tools, all of them (the report stops on
  a mix), with a baseline's ratio between the two machines as a note.

## Checks

- gridoxide has no entry in `benchmarks/smoke_expectations.json`, so
  `tools/check_smoke.py gridoxide` fails and no change in an outcome is seen.
