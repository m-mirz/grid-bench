"""Sparlectra (GPU) batch power flow (runInjectionBatch): see adapters/sparlectra_gpu_batch_adapter.py."""
from benchmarks.benchmark_template import create_benchmarks

create_benchmarks("sparlectra_gpu", "batch")
