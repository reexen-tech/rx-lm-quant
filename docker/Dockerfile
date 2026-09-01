# syntax=docker/dockerfile:1.7

ARG CUDA_VERSION=12.8.0
ARG UBUNTU_VERSION=22.04

# ---------------------------------------------------------------------------
# Builder: CUDA Toolkit and llama.cpp source exist only in this stage.
# ---------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu${UBUNTU_VERSION} AS builder

ARG DEBIAN_FRONTEND=noninteractive
ARG RX_LM_QUANT_VERSION
ARG CUDA_ARCHITECTURES=80;86;89;90;120
ARG TORCH_CUDA_ARCH_LIST=8.0;8.6;8.9;9.0;12.0

RUN test -n "${RX_LM_QUANT_VERSION}"

RUN sed -i \
        -e 's|http://archive.ubuntu.com|https://archive.ubuntu.com|g' \
        -e 's|http://security.ubuntu.com|https://security.ubuntu.com|g' \
        /etc/apt/sources.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        ninja-build \
        python3 \
        python3-dev \
        python3-pip \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# The devel image ships libcuda.so but no SONAME symlink because the real
# libcuda.so.1 is normally injected by the host driver at runtime.
RUN ln -sf libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1

RUN --mount=type=cache,id=rx-lm-quant-pip-cu128,target=/root/.cache/pip,sharing=locked \
    python3 -m pip install \
        pip==25.2 \
        setuptools==70.2.0 \
        wheel==0.45.1

WORKDIR /src
COPY . .

ENV RX_LM_QUANT_VERSION=${RX_LM_QUANT_VERSION}
ENV RX_LM_QUANT_ENABLE_CUDA=1
ENV RX_LM_QUANT_CUDA_VERSION=12.8
ENV RX_LM_QUANT_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES}
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
ENV RX_LM_QUANT_NATIVE_OUT=/artifacts/native
ENV RX_LM_QUANT_WHEEL_OUT=/artifacts/wheels
ENV RX_LM_QUANT_LLAMA_BUILD_DIR=/build/llama
ENV RX_LM_QUANT_PYTHON=python3
RUN printf '%s\n' "${RX_LM_QUANT_VERSION}" > /src/VERSION
# GPU-less image builds link CUDA driver symbols against NVIDIA's stub library.
# The stub is never copied into the runtime image; the host driver supplies libcuda.
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs:${LD_LIBRARY_PATH}

RUN --mount=type=cache,id=rx-lm-quant-pip-cu128,target=/root/.cache/pip,sharing=locked \
    ./scripts/package_native.sh
RUN --mount=type=cache,id=rx-lm-quant-pip-cu128,target=/root/.cache/pip,sharing=locked \
    ./scripts/build_wheel.sh

# ---------------------------------------------------------------------------
# Runtime: no nvcc, compiler, CMake, source tree or build intermediates.
# ---------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS runtime

ARG DEBIAN_FRONTEND=noninteractive
ARG RX_LM_QUANT_VERSION
ARG RX_LM_QUANT_DATE_TAG=""
ARG RX_LM_QUANT_REVISION=unknown

RUN test -n "${RX_LM_QUANT_VERSION}"

LABEL org.opencontainers.image.title="rx-lm-quant" \
      org.opencontainers.image.version="${RX_LM_QUANT_DATE_TAG:-${RX_LM_QUANT_VERSION}}" \
      org.opencontainers.image.revision="${RX_LM_QUANT_REVISION}"

RUN sed -i \
        -e 's|http://archive.ubuntu.com|https://archive.ubuntu.com|g' \
        -e 's|http://security.ubuntu.com|https://security.ubuntu.com|g' \
        /etc/apt/sources.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN --mount=type=cache,id=rx-lm-quant-pip-cu128,target=/root/.cache/pip,sharing=locked \
    python3 -m pip install \
        torch==2.9.1 \
        --index-url https://download.pytorch.org/whl/cu128

COPY requirements-release.txt /tmp/requirements-release.txt
COPY --from=builder /artifacts/wheels/ /tmp/wheels/
RUN --mount=type=cache,id=rx-lm-quant-pip-cu128,target=/root/.cache/pip,sharing=locked \
    python3 -m pip install -r /tmp/requirements-release.txt \
    && python3 -m pip install /tmp/wheels/*.whl \
    && rm -rf /tmp/wheels /tmp/requirements-release.txt

COPY --from=builder /artifacts/native/rx-lm-quant-native-*.tar.gz /tmp/
RUN mkdir -p /opt/rx-lm-quant \
    && tar xf /tmp/rx-lm-quant-native-*.tar.gz -C /opt/rx-lm-quant \
    && rm /tmp/rx-lm-quant-native-*.tar.gz

ENV RX_LM_QUANT_HOME=/opt/rx-lm-quant
ENV PATH="${RX_LM_QUANT_HOME}/bin:${PATH}"
ENV LD_LIBRARY_PATH="${RX_LM_QUANT_HOME}/lib:${LD_LIBRARY_PATH}"

RUN groupadd --gid 10001 rxlm \
    && useradd --uid 10001 --gid rxlm --create-home rxlm \
    && mkdir -p /work \
    && chown rxlm:rxlm /work

USER 10001:10001
WORKDIR /work
