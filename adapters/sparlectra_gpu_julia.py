"""Starts Julia in this process and loads GridBenchSparlectra next to CUDA and
CUDSS, which activates Sparlectra's CUDA extension (see
adapters/sparlectra_gpu_adapter.py): the counterpart of
adapters/sparlectra_julia.py, with the same names. Without a usable GPU
importing this raises CUDA.jl's reason, so every case records it instead of
running on the CPU."""
from juliacall import Main as _jl

_jl.seval("using CUDA, CUDSS, GridBenchSparlectra")
_jl.seval("CUDA.functional(true)")   # raises CUDA.jl's reason when there is no usable GPU
_jl.seval("CUDA.allowscalar(false)")
GB = _jl.GridBenchSparlectra
GB.quiet()
JULIA_VERSION = str(_jl.VERSION)


def versions() -> dict[str, str]:
    """The Julia packages, plus the CUDA stack the numbers were measured on:
    the runtime the image carries, the host's driver and the device."""
    cuda = _jl.seval("""Dict(
        "CUDA.jl" => string(pkgversion(CUDA)), "CUDSS.jl" => string(pkgversion(CUDSS)),
        "cudss" => string(CUDSS.version()),
        "cuda_runtime" => string(CUDA.CUDACore.runtime_version()),
        "cuda_driver" => string(CUDA.CUDACore.driver_version()),
        "gpu" => CUDA.name(CUDA.device()))""")
    return ({k: str(v) for k, v in GB.versions().items()} | {k: str(v) for k, v in cuda.items()}
            | {"julia": JULIA_VERSION})
