"""Starts Julia in this process and loads GridBenchSparlectra (see
adapters/sparlectra_adapter.py). A module of its own so that the memory
baseline (`SolverAdapter.modules`) includes the Julia runtime and the loaded
packages, as it includes an imported Python tool."""
from juliacall import Main as _jl

_jl.seval("using GridBenchSparlectra")
GB = _jl.GridBenchSparlectra
GB.quiet()
JULIA_VERSION = str(_jl.VERSION)


def versions() -> dict[str, str]:
    return {k: str(v) for k, v in GB.versions().items()} | {"julia": JULIA_VERSION}
