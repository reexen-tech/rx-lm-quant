ARG BUILD_ENV_IMAGE=scratch
ARG RUNTIME_ENV_IMAGE=scratch

FROM ${BUILD_ENV_IMAGE} AS project-builder

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG CUDA_VARIANT
ARG RX_LM_QUANT_CUDA_VERSION
ARG RX_LM_QUANT_CUDA_ARCHITECTURES
ARG RX_LM_QUANT_VERSION
ARG ENV_VERSION
ARG JOBS=8
ENV JOBS=${JOBS}

WORKDIR /opt/rx-lm-quant-src

RUN grep -Fx "environment_role=build" /opt/rx-quant-env/environment.env \
    && grep -Fx "environment_version=${ENV_VERSION}" /opt/rx-quant-env/environment.env \
    && grep -Fx "cuda_variant=${CUDA_VARIANT}" /opt/rx-quant-env/environment.env \
    && grep -Fx "cuda_version=${RX_LM_QUANT_CUDA_VERSION}" /opt/rx-quant-env/environment.env \
    && [[ "${RX_LM_QUANT_VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]

ENV RX_LM_QUANT_VERSION=${RX_LM_QUANT_VERSION} \
    RX_LM_QUANT_ENABLE_CUDA=1 \
    RX_LM_QUANT_CUDA_VERSION=${RX_LM_QUANT_CUDA_VERSION} \
    RX_LM_QUANT_CUDA_ARCHITECTURES=${RX_LM_QUANT_CUDA_ARCHITECTURES} \
    RX_LM_QUANT_NATIVE_OUT=/opt/project-artifacts/native \
    RX_LM_QUANT_WHEEL_OUT=/opt/project-artifacts/wheels \
    RX_LM_QUANT_LLAMA_BUILD_DIR=/tmp/rx-lm-quant-build/llama \
    RX_LM_QUANT_PYTHON=python3 \
    RX_LM_QUANT_VERIFY_CONVERTER=1 \
    LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs:${LD_LIBRARY_PATH}

COPY llama.cpp /opt/rx-lm-quant-src/llama.cpp
COPY scripts/package_native.sh /opt/rx-lm-quant-src/scripts/package_native.sh

RUN printf '%s\n' "${RX_LM_QUANT_VERSION}" > VERSION \
    && ./scripts/package_native.sh

COPY README.md pyproject.toml /opt/rx-lm-quant-src/
COPY quant_pipeline /opt/rx-lm-quant-src/quant_pipeline
COPY scripts/build_wheel.sh /opt/rx-lm-quant-src/scripts/build_wheel.sh

RUN printf '%s\n' "${RX_LM_QUANT_VERSION}" > VERSION \
    && ./scripts/build_wheel.sh \
    && cd /opt/project-artifacts \
    && find native wheels -maxdepth 2 -type f -print0 \
        | sort -z \
        | xargs -0 sha256sum > SHA256SUMS


FROM scratch AS artifacts
COPY --from=project-builder /opt/project-artifacts /
