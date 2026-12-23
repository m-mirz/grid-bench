"""Sparlectra (GPU): Sparlectra.jl with its CUDA extension
(`power_flow.compute_backend.mode = gpu`). The same model, input and Julia
code as adapters/sparlectra_adapter.py, which this subclasses. A separate
tool (own image, own JSON) because the image carries CUDA.jl and cuDSS.

What runs where: in a single solve only the linear system of each Newton
step is solved on the GPU (cuDSS: one analysis per solve, then a
refactorization per step); the Ybus, the mismatch and the Jacobian are
computed on the CPU and the Jacobian's values are copied over in every step.
Sparlectra's Newton loop that runs wholly on the device is an internal study
switch for single solves (`_with_device_newton`), not a setting, so it is
not used; its batch runs on the device (adapters/sparlectra_gpu_batch_adapter.py).

Settings, where they differ from the CPU adapter's:
- `gpu_fallback_to_cpu=false` (on by default): a solve the GPU cannot take
  raises instead of running on the CPU unnoticed; `solution` also asserts the
  backend the solver reports.
- `gpu_precision=:float64` (the default): not the mixed mode, whose
  factorization is Float32.
- `gpu_fast_mode=false` (the default): cuDSS's deterministic mode, the same
  bits on every run.
- `power_mode=false`: power mode keeps a CPU factorization (KLU or UMFPACK)
  and would leave the GPU unused. So nothing is kept between solves here: each
  builds its Ybus and its cuDSS analysis anew.
- CUDA runtime fixed at build time, as for exapf_gpu
  (tool-configs/sparlectra_gpu/julia/LocalPreferences.toml).

Only the `.m` cases (`families`): a CGMES model is read by the same code as
the CPU tool's, which its results already grade, and every case costs a
minute of GPU code compilation in the memory measurement's fresh process.

No N-1: Sparlectra's contingency batch runs on the CPU only.
"""
from adapters.sparlectra_adapter import SparlectraAdapter

GPU_SETTINGS = {"backend": "cuda", "linear_solver": "cudss (deterministic mode)", "gpu_precision": "float64",
                "gpu_fallback_to_cpu": False}


class SparlectraGpuAdapter(SparlectraAdapter):
    name = "sparlectra_gpu"
    display_name = "Sparlectra.jl (GPU)"
    color = "#ca608b"   # tools/palette.py: Julia magenta, 1, dash-dotted (GPU)
    julia = "adapters.sparlectra_gpu_julia"
    modules = (julia,)
    gpu = True
    families = ("matpower", "distribution")
    settings = SparlectraAdapter.settings | GPU_SETTINGS | {"power_mode": False}
