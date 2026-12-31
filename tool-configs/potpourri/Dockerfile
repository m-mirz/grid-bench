# The potpourri image: the shared base plus potpourri's Python package and the
# IPOPT executable Pyomo calls (IPOPT with MUMPS, linked against a single-
# threaded OpenBLAS). Built by docker/build.sh in place of docker/tool.dockerfile.
#
# The Python side comes from uv.lock like every other tool. IPOPT is not on
# PyPI (potpourri's own environment takes it from conda-forge), so a builder
# stage compiles it, following https://coin-or.github.io/Ipopt/INSTALL.html:
# OpenBLAS, then the ASL and MUMPS build helpers, then IPOPT. Pinned like
# everything else: the gcc image by digest (gcc 12 on bookworm, the base
# image's Debian, so the binaries need no newer glibc), every source tarball
# by SHA-256. No apt packages.
#
# - OpenBLAS single-threaded (USE_THREAD=0, DYNAMIC_ARCH=1): IPOPT's linear
#   solver is serial, and a threaded BLAS would make a solve's time depend on
#   how many cores the machine happens to have. DYNAMIC_ARCH picks the kernel
#   at run time, so the image is portable across CPUs.
# - The ThirdParty `get.ASL` / `get.Mumps` scripts download their sources with
#   wget. A stand-in `wget` copies the SHA-256-checked tarballs ADDed below
#   instead, so the scripts run unchanged (and apply MUMPS's patches).
# - MUMPS orders with its own AMD/AMF/PORD, no METIS: METIS is a further
#   download and is left out until a measurement shows it matters.
# - IPOPT 3.14.20 is the version potpourri's environment.yaml pins.
FROM gcc:12-bookworm@sha256:c18df6babaae3d61789651ba987f767d05bcba481160301963673729d62666fa AS ipopt

ADD --checksum=sha256:cd7e129868320cc2d033afa920e31202dfe0b8066a5b66661900ccc0f197dfed \
    https://github.com/OpenMathLib/OpenBLAS/releases/download/v0.3.34/OpenBLAS-0.3.34.tar.gz /src/openblas.tar.gz
ADD --checksum=sha256:633e9d42b015a5a6a9ae324cac5736af1605fb74eb18299a54912b67d1a69be7 \
    https://github.com/coin-or-tools/ThirdParty-ASL/archive/refs/tags/releases/2.1.0.tar.gz /src/thirdparty-asl.tar.gz
ADD --checksum=sha256:7ffe7541a5b1a347124f909a0e260c1784f698b78ff24b145d0b11be635292e5 \
    https://coin-or-tools.github.io/ThirdParty-ASL/solvers-20241108.tgz /dl/solvers-20241108.tgz
ADD --checksum=sha256:49c2773de7b34dea0152b1894da7634cb8319605a9e05b0d9bbc29746acb247c \
    https://github.com/coin-or-tools/ThirdParty-Mumps/archive/refs/tags/releases/3.0.14.tar.gz /src/thirdparty-mumps.tar.gz
ADD --checksum=sha256:659c9b57646b5a003ac618baa1faf9dd2044e46c732b3daaccbc7158003e1b46 \
    http://coin-or-tools.github.io/ThirdParty-Mumps/MUMPS_5.9.1.tar.gz /dl/MUMPS_5.9.1.tar.gz
ADD --checksum=sha256:43bddd6fa793b1694aa94d6129fe3e4a8d452d97a84ef5f2ff721c8047c75605 \
    https://github.com/coin-or/Ipopt/archive/refs/tags/releases/3.14.20.tar.gz /src/ipopt.tar.gz

RUN mkdir /src/openblas && tar -xzf /src/openblas.tar.gz -C /src/openblas --strip-components=1 \
    && make -C /src/openblas -j"$(nproc)" DYNAMIC_ARCH=1 USE_THREAD=0 USE_OPENMP=0 NO_STATIC=1 \
    && make -C /src/openblas PREFIX=/opt/openblas NO_STATIC=1 install

# Stand-in for wget: the helper scripts only call `wget <url>`.
RUN printf '#!/bin/sh\ncp "/dl/$(basename "$1")" .\n' > /usr/local/bin/wget && chmod +x /usr/local/bin/wget

ENV PKG_CONFIG_PATH=/opt/ipopt/lib/pkgconfig
ENV BLAS_FLAGS="-L/opt/openblas/lib -lopenblas"
RUN mkdir /src/asl && tar -xzf /src/thirdparty-asl.tar.gz -C /src/asl --strip-components=1 \
    && cd /src/asl && ./get.ASL && ./configure --prefix=/opt/ipopt && make -j"$(nproc)" && make install
RUN mkdir /src/mumps && tar -xzf /src/thirdparty-mumps.tar.gz -C /src/mumps --strip-components=1 \
    && cd /src/mumps && ./get.Mumps \
    && ./configure --prefix=/opt/ipopt --with-lapack-lflags="$BLAS_FLAGS" \
    && make -j"$(nproc)" && make install
RUN mkdir /src/ipopt && tar -xzf /src/ipopt.tar.gz -C /src/ipopt --strip-components=1 \
    && cd /src/ipopt && ./configure --prefix=/opt/ipopt --with-lapack-lflags="$BLAS_FLAGS" \
    && make -j"$(nproc)" && make install
# What the executable needs at run time must be in this stage's output: nothing
# may be missing once the libraries are copied to the runtime image below.
RUN LD_LIBRARY_PATH=/opt/ipopt/lib:/opt/openblas/lib ldd /opt/ipopt/bin/ipopt | grep -v "not found" >/dev/null \
    && ! LD_LIBRARY_PATH=/opt/ipopt/lib:/opt/openblas/lib ldd /opt/ipopt/bin/ipopt | grep "not found"

FROM grid-bench/base:latest
WORKDIR /env
COPY tool-configs/potpourri/pyproject.toml tool-configs/potpourri/uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --python 3.13.14

# IPOPT, MUMPS, ASL and OpenBLAS, with the Fortran runtime they were built
# against, from the gcc that compiled them (the base image has none and takes
# no apt packages).
COPY --from=ipopt /opt/ipopt /opt/ipopt
COPY --from=ipopt /opt/openblas/lib /opt/openblas/lib
COPY --from=ipopt /usr/local/lib64/libgfortran.so.5.0.0 /usr/local/lib/libgfortran.so.5
COPY --from=ipopt /usr/local/lib64/libquadmath.so.0.0.0 /usr/local/lib/libquadmath.so.0
RUN printf '/opt/ipopt/lib\n/opt/openblas/lib\n' > /etc/ld.so.conf.d/potpourri.conf && ldconfig \
    && ! ldd /opt/ipopt/bin/ipopt | grep "not found" \
    && /opt/ipopt/bin/ipopt -v | head -1

ENV PATH="/env/.venv/bin:/opt/ipopt/bin:${PATH}" \
    GRID_BENCH_IMAGE=grid-bench/potpourri \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /bench
