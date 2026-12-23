# The gpusim2grid image: the shared base plus gpusim2grid (batched AC power
# flow on CUDA with cuDSS) and the lightsim2grid it is seeded from, both
# compiled here. Built by docker/build.sh in place of docker/tool.dockerfile.
#
# gpusim2grid is built from the commit of its v0.4.0 release (2026-12-04).
# It compiles against lightsim2grid's C++ headers and CMake package
# (lightsim2grid_core) and needs 1.3.1 or newer; lightsim2grid is built from its 1.3.2
# sdist, the release the lightsim2grid image compiles too, with the sdist's
# own flags (no -march=native; the lightsim2grid image adds p3s's flags,
# for the CPU comparison with p3s, which does not concern this seed).
#
# Pinned like everything else, no apt packages: NVIDIA's CUDA 12.9 devel
# image by digest (nvcc, cuSPARSE, cuBLAS; Ubuntu 22.04, whose glibc 2.35 is
# older than the base image's, so the extensions run there), cuDSS 1.0.0
# (gpusim2grid's own requirement is 1.0.0.35 or newer) and both source tarballs by SHA-256,
# the build tools by uv.lock's `build` group. CUDA 12 runs on any driver
# from R525 on.
FROM nvidia/cuda:12.9.1-devel-ubuntu22.04@sha256:bd4e2680a261c212f1e2fea241606f71497dc67a417f73175d794ec8212b5ba8 AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.33@sha256:77280f2f771df71f90786c314fe1bbc1e023feac652969bbf139c280babf2eb7 /uv /uvx /bin/
ENV UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=/opt/python
RUN uv python install 3.13.14
WORKDIR /env
COPY tool-configs/gpusim2grid/pyproject.toml tool-configs/gpusim2grid/uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --only-group build --python 3.13.14
ENV PATH="/env/.venv/bin:${PATH}"

# cuDSS from NVIDIA's redistributable archive (headers, libraries, CMake
# package), the version in its redistrib_1.0.0.json.
ADD --checksum=sha256:b8c882c3ebc8b319886f5a06e74311c5eea09846925ba5a19892de4921201746 \
    https://developer.download.nvidia.com/compute/cudss/redist/libcudss/linux-x86_64/libcudss-linux-x86_64-1.0.0.35_cuda12-archive.tar.xz /src/cudss.tar.xz
RUN mkdir /opt/cudss && tar -xJf /src/cudss.tar.xz -C /opt/cudss --strip-components=1

# lightsim2grid 1.3.2 from its sdist (SuiteSparse and Eigen included), with
# KLU, installed into the build environment for gpusim2grid to compile against.
ADD --checksum=sha256:46c1317460689c4a254f768d644ccd3fa8b9270d882a6cc532c72717c258dea0 \
    https://files.pythonhosted.org/packages/99/d1/462096db33ec3dd0f8511f236a845555e74fbdc4f1caaf90816be1f4b499/lightsim2grid-1.3.2.tar.gz /src/lightsim2grid.tar.gz
RUN mkdir /src/lightsim2grid && tar -xzf /src/lightsim2grid.tar.gz -C /src/lightsim2grid --strip-components=1 \
    && uv build --wheel --no-build-isolation --python /env/.venv/bin/python -o /wheels /src/lightsim2grid \
    && uv pip install --python /env/.venv/bin/python --no-deps /wheels/lightsim2grid-*.whl

# gpusim2grid at v0.4.0 (commit dcf5390, 2026-12-04), FP64 (its default).
# - CUDA architectures: Turing to Hopper and consumer Blackwell (sm_75 ... sm_120),
#   the GPUs a cloud machine has; its CMake would
#   take the build machine's.
# - CUDACXX, cudss_DIR's prefix: this image's CUDA 12 toolkit and the cuDSS above, not PyPI's.
# - GPUSIM2GRID_SUITESPARSE_DIR: the KLU headers its lightsim2grid bridge
#   includes, from the same sdist lightsim2grid was built from.
ADD --checksum=sha256:0e5749cc8adc3e2f6ddf17dfc038157d1fa3a50d924a832e0404d08f90248154 \
    https://github.com/Grid2op/gpusim2grid/archive/dcf5390bde3f3cd8f1572ea93fa0abbd26bb36fb.tar.gz /src/gpusim2grid.tar.gz
RUN mkdir /src/gpusim2grid && tar -xzf /src/gpusim2grid.tar.gz -C /src/gpusim2grid --strip-components=1 \
    && CUDACXX=/usr/local/cuda/bin/nvcc GPUSIM2GRID_CUDSS_FROM_PYPI=0 cudss_ROOT=/opt/cudss CMAKE_PREFIX_PATH=/opt/cudss uv build --wheel --no-build-isolation --python /env/.venv/bin/python -o /wheels /src/gpusim2grid \
       "--config-setting=cmake.define.CMAKE_CUDA_ARCHITECTURES=75;80;86;89;90;120" \
       --config-setting=cmake.define.GPUSIM2GRID_SUITESPARSE_DIR=/src/lightsim2grid/SuiteSparse

# The CUDA and cuDSS libraries the extension loads (cuDSS opens some of its
# own at run time, so all of its archive's libraries), collected for the
# runtime image; the driver (libcuda) comes from the host at run time. The
# extension links the CUDA runtime statically; libcudart is copied from the
# same toolkit only for the adapter to report its version.
RUN mkdir -p /opt/cuda-rt \
    && cp -a /opt/cudss/lib/libcudss*.so* /opt/cuda-rt/ \
    && cp -L /usr/local/cuda/lib64/libcudart.so.12 /opt/cuda-rt/ \
    && python -m zipfile -e /wheels/gpusim2grid-*.whl /tmp/g2g \
    && LD_LIBRARY_PATH=/opt/cudss/lib:/usr/local/cuda/lib64 ldd /tmp/g2g/gpusim2grid/*.so /opt/cudss/lib/libcudss.so.0 \
       | awk '$3 ~ "^/usr/local/cuda" {print $3}' | sort -u | xargs -r cp -L -t /opt/cuda-rt/

FROM grid-bench/base:latest
WORKDIR /env
COPY tool-configs/gpusim2grid/pyproject.toml tool-configs/gpusim2grid/uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --python 3.13.14
COPY --from=build /opt/cuda-rt /opt/cuda-rt
RUN echo /opt/cuda-rt > /etc/ld.so.conf.d/cuda-rt.conf && ldconfig
RUN --mount=type=bind,from=build,source=/wheels,target=/wheels \
    uv pip install --python /env/.venv/bin/python --no-deps /wheels/*.whl
ENV PATH="/env/.venv/bin:${PATH}" \
    GRID_BENCH_IMAGE=grid-bench/gpusim2grid
WORKDIR /bench
