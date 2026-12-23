"""Sparlectra (GPU): batch power flow as `runInjectionBatch` with
`backend=:gpu` (`native`): adapters/sparlectra_batch_adapter.py's scenarios on
adapters/sparlectra_gpu_adapter.py's backend.

The base case is solved on the CPU (Sparlectra's design, for either
backend), then all scenarios iterate side by side in device memory: mismatch,
Jacobian and update in GPU kernels over every active scenario, the linear
systems on one cuDSS analysis. The voltages are back in host memory when the
call returns. The thread count is not a setting (one GPU).

`gpu_strategy=:sequential`, Sparlectra's default: the linear systems are
factorized and solved one scenario after the other. Its cuDSS batch in
deterministic mode, `:nonuniform`, is slower (A100, 100 scenarios:
case1354pegase 0.96 s against 0.39, case9241pegase 9.5 s against 1.7 to
2.4); `:uniform` needs the fast mode, whose results are not reproducible.

Not run on the `large` sweeps (no `large-problems` file in
tool-configs/sparlectra_gpu): with a factorization per scenario in turn the
time per scenario hardly falls with their number (case1354pegase, 1 000
scenarios: 3 ms each, against 4 for 100), so they would add minutes per call
and no new answer.
"""
from adapters.sparlectra_adapter import SparlectraAdapter, _gb
from adapters.sparlectra_batch_adapter import SparlectraBatch
from adapters.sparlectra_gpu_adapter import GPU_SETTINGS, SparlectraGpuAdapter


class SparlectraGpuBatch(SparlectraBatch):
    name = SparlectraGpuAdapter.name
    display_name = SparlectraGpuAdapter.display_name
    color = SparlectraGpuAdapter.color
    single = SparlectraGpuAdapter()
    julia = single.julia
    modules = (julia,)
    threaded = False
    settings = SparlectraBatch.settings | GPU_SETTINGS | {"gpu_strategy": SparlectraBatch.gpu_strategy}
    del settings["executor"]

    def worker_pids(self):
        return []   # the scenarios are solved on the device
