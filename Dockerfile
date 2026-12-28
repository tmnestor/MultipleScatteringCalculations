# syntax=docker/dockerfile:1
# The Multiple Scattering project's environment: Python 3.14, the pinned packages of envs/requirements-cloud.txt
# (the cloud sessions' set, kept in step with envs/seismic.yml), gfortran, the compiled Fortran kernels, and
# torch (CPU build unless told otherwise).
#
#   envs/docker-run.sh                       a shell on this checkout (rebuilds the image first if anything changed)
#   envs/docker-run.sh python -m pytest cubic_scattering/tests/test_interface_solver.py
#   envs/docker-run.sh python scripts/gate_interface_gmres.py
#
# Each layer is rebuilt only when its inputs change: the system packages with this file, the Python packages with
# envs/requirements-cloud.txt or envs/constraints-cloud.txt, the kernels with their Fortran sources.  A mounted
# checkout's kernels are checked again at start (envs/build_kernels_if_stale.sh), so editing a .f90 needs no image
# rebuild.
#
# Without the PyTorch solvers (smaller):  MSC_BUILD_ARGS="--build-arg WITH_TORCH=0" envs/docker-run.sh
#
# For AWS (aws/README.md; aws/msc_aws.py push-image builds these):
#   CPU, arm64 (Graviton):   --platform linux/arm64 --build-arg WITH_TORCH=1
#   GPU, amd64 (CUDA 13.2):  --platform linux/amd64 --build-arg WITH_TORCH=1 \
#                            --build-arg TORCH_INDEX_URL=https://pypi.org/simple
# PyPI's x86-64 wheel of torch 2.16.0 is the CUDA 13.2 build (its nvidia-* dependencies bring the CUDA libraries;
# the host supplies only the driver, through the NVIDIA container toolkit); its aarch64 wheel is the CPU build.
#
# Behind a TLS-intercepting proxy, pass its CA bundle as a build secret (and the proxy as build args):
#   docker build --secret id=ca,src=/path/to/ca-bundle.crt --build-arg https_proxy=... -t msc .
#
# The base is fixed by digest (the multi-platform index, so amd64 and arm64 alike), as of 2026-12-28.  To move to a
# newer one:  docker buildx imagetools inspect ubuntu:26.04   and put its Digest here.  The apt packages below are
# not pinned: they are whatever Ubuntu 26.04 offers when their layer is built.
FROM ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd

# Only the GPU solvers use torch (imported lazily; their tests are skipped without it); WITH_TORCH=0 leaves it out.
# It comes from the CPU-only index: the PyPI wheel for x86-64 pulls ~4 GB of CUDA libraries, and a
# container on a Mac has no MPS.  Newer than envs/seismic.yml's: conda-forge has no 2.16 for the Mac yet.
ARG WITH_TORCH=1
ARG TORCH_VERSION=2.16.0
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
# Set by BuildKit from --platform (amd64, arm64).  PyPI has no Linux arm64 wheel of finufft, so on arm64 pip builds it
# from source, with g++ and Ubuntu's FFTW (double, single and OpenMP variants; finufft would otherwise download and
# build FFTW itself), and for a portable target: finufft's default, -march=native, would tune it to the build machine
# (an Apple chip, building on a Mac), and the image could then fail with illegal instructions on Graviton.
# armv8.2-a runs on every Graviton generation and on Apple silicon.
ARG TARGETARCH

ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/work \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN --mount=type=secret,id=ca,mode=0444 \
    if [ -f /run/secrets/ca ]; then \
        # a proxy that tunnels HTTPS only: apt over https, verified against the given CA
        echo 'Acquire::https::CAInfo "/run/secrets/ca";' > /etc/apt/apt.conf.d/99ca \
        && sed -i 's|http://|https://|g' /etc/apt/sources.list.d/ubuntu.sources; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        python3.14 python3.14-venv python3.14-dev gfortran g++ libfftw3-dev ninja-build git ca-certificates \
    && rm -rf /var/lib/apt/lists/* /etc/apt/apt.conf.d/99ca \
    && python3.14 -m venv "$VIRTUAL_ENV"

COPY envs/requirements-cloud.txt /tmp/requirements.txt
COPY envs/constraints-cloud.txt /tmp/constraints.txt
RUN --mount=type=cache,target=/root/.cache/pip --mount=type=secret,id=ca,mode=0444 \
    if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi \
    && if [ "$TARGETARCH" = arm64 ]; then export CMAKE_ARGS="-DFINUFFT_ARCH_FLAGS=-march=armv8.2-a"; fi \
    && pip install -r /tmp/requirements.txt -c /tmp/constraints.txt \
    && if [ "$WITH_TORCH" = 1 ]; then pip install "torch==$TORCH_VERSION" -c /tmp/constraints.txt --index-url "$TORCH_INDEX_URL"; fi

# arm64: torch's wheel carries its own libgfortran.so.5 (torch/lib, versions to GFORTRAN_8), and once torch is
# imported it is the libgfortran.so.5 in the process, so the kernels below, which need GFORTRAN_10, fail to load.
# Ubuntu's (to GFORTRAN_13) serves both, so it is preloaded into every process.  (torch's libgomp.so.1 has the
# OpenMP versions the kernels need, and only one copy loads, so it needs nothing.)
RUN if [ "$TARGETARCH" = arm64 ]; then \
        test -f /usr/lib/aarch64-linux-gnu/libgfortran.so.5 \
        && echo /usr/lib/aarch64-linux-gnu/libgfortran.so.5 > /etc/ld.so.preload; \
    fi

WORKDIR /work
COPY . .
RUN PYTHON=python envs/build_kernels_if_stale.sh \
    && python envs/check_kernels_load.py \
    && if [ "$WITH_TORCH" = 1 ]; then python envs/check_kernels_load.py --after-torch; fi

ENTRYPOINT ["/work/envs/docker-entrypoint.sh"]
CMD ["bash"]
