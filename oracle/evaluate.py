"""One entry point: grade a tool's solution against its case. Tool-free.

Returns flat fields that go straight into a result record's `extra_info`:

- matpower: tier 1, the power-flow residual against the `.m` (see
  `oracle.residual`). `oracle_ok` holds when every checked bus meets
  `RESIDUAL_OK_MVA` and `SETPOINT_OK_PU`, and no energized bus is below
  `VM_FLOOR_PU`. For cases with phase shifters the
  residual against the zero-shift network is recorded too: a tool that
  cannot represent phase shift (power-grid-model via its converter) passes
  that one and fails the real one, which identifies the loss.
- cgmes: tier 2, deviation from the published SvVoltage (`oracle.cgmes_sv`).
- converted-*: MATPOWER cases converted to CGMES. The tool's TopologicalNode
  voltages are mapped back to MATPOWER buses (`oracle.cgmes_model`) and graded
  by tier 1 against the original `.m`: the converter's losses and the
  tool's importer losses both show up here, and `oracle.cgmes_model.fidelity`
  separates the converter's share.
- se-*: state estimation, graded against the weighted least-squares problem
  of the case's measurement set (`oracle.wls`).
- opf-*: AC optimal power flow, graded for feasibility against the `.m` and
  for cost against PGLib's reference (`oracle.opf`).
- sweep-*, n1-*: batch power flow and N-1 contingencies, tier 1 on every
  scenario (`oracle.batch`), through `evaluate_batch`: the solution is one
  voltage set per scenario.
- dc-*, dcn1-*: DC power flow and DC N-1, against MATPOWER's DC model
  (`oracle.dc`), through `evaluate_dc`: angles by nodal balance, branch flows
  against the model's own solution, per outage for DC N-1.
"""
import os
from functools import lru_cache, partial

import numpy as np

from cases import contingency, sweep
from cases.matpower import ANGLE, parse_m
from cases.pglib import reference_objective
from cases.registry import CASES, cgmes_files, cgmes_sv_file, contingency_path, measurements_path, sweep_path
from oracle import batch, cgmes_model, cgmes_sv, dc, opf, wls
from oracle.residual import residual

RESIDUAL_OK_MVA = 1e-3   # all tools are asked to converge to 1e-8 p.u. (1e-6 MVA on 100 MVA)
SETPOINT_OK_PU = 1e-6
# The residual accepts any root of the power-flow equations, including a
# low-voltage one: Sparlectra 0.17.3 solved case1888rte from the flat start
# to 1e-7 MW at a bus at 0.060 p.u. with 1397 MW of losses (981 MW at the
# case's own operating point). Such a root is not the operating state. The
# floor is below every bus voltage at the operating point of every registered
# case (lowest: case6495rte and case6515rte, 0.559 p.u.) and of every radial
# feeder's solution (about 0.9); a low-voltage root whose lowest bus stays
# above it still passes.
VM_FLOOR_PU = 0.5


@lru_cache(maxsize=None)
def _mpc(case: str) -> dict:
    return parse_m(CASES[case]["file"])


@lru_cache(maxsize=None)
def _sv(case: str) -> dict:
    return cgmes_sv.published_voltages(cgmes_sv_file(case))


@lru_cache(maxsize=None)
def _cgmes_objects(case: str) -> dict:
    return cgmes_model.read(cgmes_files(case))


def evaluate(case: str, vm: dict[str, float], va_deg: dict[str, float],
             pg_mw: dict[str, float] | None = None, qg_mvar: dict[str, float] | None = None) -> dict:
    if CASES[case]["problem"] == "opf":
        return opf.check(_mpc(case), reference_objective(case), vm, va_deg, pg_mw or {}, qg_mvar or {})
    if CASES[case]["problem"] == "se":
        return wls.check(CASES[case]["file"], measurements_path(case), vm, va_deg)
    if CASES[case]["family"] == "cgmes":
        return cgmes_sv.deviation(_sv(case), vm, va_deg)
    if "source_case" in CASES[case]:
        vm, va_deg = cgmes_model.to_matpower_ids(_cgmes_objects(case), vm, va_deg)
        case = CASES[case]["source_case"]
    mpc = _mpc(case)
    r = residual(mpc, vm, va_deg, tol_mva=RESIDUAL_OK_MVA, tol_pu=SETPOINT_OK_PU)
    out = {f"residual_{k}": v for k, v in r.asdict().items()}
    out["oracle_ok"] = bool(max(r.max_dp_mw, r.max_dq_mvar) <= RESIDUAL_OK_MVA and r.max_dvm_pu <= SETPOINT_OK_PU
                            and r.n_checked == r.n_buses and r.min_vm_pu >= VM_FLOOR_PU)
    if (mpc["branch"][:, ANGLE] != 0).any():
        z = residual(mpc, vm, va_deg, zero_phase_shifts=True)
        out["residual_zero_shift_max_dp_mw"] = z.max_dp_mw
        out["residual_zero_shift_max_dq_mvar"] = z.max_dq_mvar
    return out


# Batches of at least this many bus voltages (scenarios x buses) are graded
# in a process per core (`oracle.batch`): case9241pegase#sweep-10k takes
# about 5 min on one, and the large batches are graded once per thread count.
# Below it, starting the processes costs more than they save.
PARALLEL_MIN_VOLTAGES = 1_000_000
# The same for DC N-1, in branch flows (outages x branches), of which one
# core grades about 5.5 million a second: only case9241pegase#dcn1-full (231
# million, 41 s on one core, once per thread count) and case2869pegase's (17
# million, 3 s) are worth it.
PARALLEL_MIN_FLOWS = 10_000_000


@lru_cache(maxsize=1)
def _batch_data(case: str) -> dict:
    return (contingency.read(contingency_path(case)) if CASES[case]["problem"] == "n1"
            else sweep.read(sweep_path(case)))


def _scenario(case: str, k: int) -> dict:
    """Scenario k of a batch case; module-level, so a worker process can
    load the case itself (`partial(_scenario, case)` pickles only the key)."""
    if CASES[case]["problem"] == "n1":
        return contingency.outage(_mpc(case), _batch_data(case), k)
    return sweep.scenario(_mpc(case), _batch_data(case), k)


def evaluate_batch(case: str, bus_ids: list[str], vm: np.ndarray, va_deg: np.ndarray) -> dict:
    """A sweep's or a contingency case's solution: scenarios x `bus_ids`,
    graded scenario by scenario."""
    data = _batch_data(case)
    n = len(data["branch_row"]) if CASES[case]["problem"] == "n1" else len(data["scale"])
    workers = os.process_cpu_count() if n * len(bus_ids) >= PARALLEL_MIN_VOLTAGES else 1
    return batch.check(partial(_scenario, case), n, bus_ids, vm, va_deg, tol_mva=RESIDUAL_OK_MVA,
                       tol_pu=SETPOINT_OK_PU, vm_floor=VM_FLOOR_PU, workers=workers)


def evaluate_dc(case: str, bus_ids: list[str], va_deg: np.ndarray, branch_rows: list[int], pf_mw: np.ndarray) -> dict:
    """A DC power flow (`va_deg` per bus, `pf_mw` per branch row) or a DC
    N-1 (both outages x ...), against MATPOWER's DC model."""
    mpc = _mpc(case)
    if CASES[case]["problem"] == "dcn1":
        rows = contingency.read(contingency_path(case))["branch_row"]
        workers = os.process_cpu_count() if len(rows) * len(branch_rows) >= PARALLEL_MIN_FLOWS else 1
        return dc.check_outages(mpc, rows, bus_ids, va_deg, branch_rows, pf_mw, tol_mw=RESIDUAL_OK_MVA, workers=workers)
    return dc.check(mpc, bus_ids, va_deg, branch_rows, pf_mw, tol_mw=RESIDUAL_OK_MVA)
