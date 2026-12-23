"""adapters/sparlectra_julia.py for the batch: Julia with a thread per
available core, where every other problem runs on one (the image's
PYTHON_JULIACALL_THREADS), and Sparlectra's pool of worker processes, one per
core, started. Julia fixes its thread count when it starts, so the adapter's
thread setting only chooses how many threads or workers a sweep uses. The
pool belongs here, with starting Julia: it takes most of a minute (each
worker is a Julia that loads Sparlectra) and serves every batch of the process."""
import os
import sys

from adapters.batch_adapter import available_threads

assert "juliacall" not in sys.modules, "Julia already runs, with its thread count fixed"
os.environ["PYTHON_JULIACALL_THREADS"] = str(available_threads())

from adapters.sparlectra_julia import GB, JULIA_VERSION, _jl, versions  # noqa: E402, F401

_jl.seval("import Sparlectra, Distributed")
# In groups: Julia gives a worker 60 s to connect, which 30 starting together
# exceed. Each call grows the pool to `n` workers and returns all of them.
_start = _jl.seval("n -> [Distributed.remotecall_fetch(getpid, p) for p in Sparlectra.Batch.start_batch_processes!(n)]")
_GROUP = 5
for _n in [*range(_GROUP, available_threads(), _GROUP), available_threads()]:
    _pids = _start(_n)
# The workers' system process ids: their memory counts (adapters/memory.py).
WORKER_PIDS = [int(p) for p in _pids]
