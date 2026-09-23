ARG BUILD_ENV_IMAGE=scratch
ARG RUNTIME_ENV_IMAGE=scratch

FROM ${BUILD_ENV_IMAGE} AS project-builder

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG CUDA_VARIANT
ARG RX_LM_QUANT_CUDA_VERSION
ARG RX_LM_QUANT_CUDA_ARCHITECTURES
ARG RX_LM_QUANT_VERSION
ARG ENV_VERSION

WORKDIR /opt/rx-lm-quant-src

RUN grep -Fx "environment_role=build" /opt/rx-lm-quant-env/environment.env \
    && grep -Fx "environment_version=${ENV_VERSION}" /opt/rx-lm-quant-env/environment.env \
    && grep -Fx "cuda_variant=${CUDA_VARIANT}" /opt/rx-lm-quant-env/environment.env \
    && grep -Fx "cuda_version=${RX_LM_QUANT_CUDA_VERSION}" /opt/rx-lm-quant-env/environment.env \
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


FROM ${RUNTIME_ENV_IMAGE} AS runtime

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG CUDA_VARIANT
ARG RX_LM_QUANT_CUDA_VERSION
ARG RX_LM_QUANT_VERSION
ARG RX_LM_QUANT_DATE_TAG
ARG ENV_VERSION
ARG TORCH_VERSION
ARG PYTHON_VERSION
ARG MIN_DRIVER_VERSION
ARG SOURCE_REVISION=unknown

ENV CUDA_VARIANT=${CUDA_VARIANT} \
    RX_LM_QUANT_CUDA_VERSION=${RX_LM_QUANT_CUDA_VERSION} \
    RX_LM_QUANT_HOME=/opt/rx-lm-quant \
    RX_LM_QUANT_VERSION=${RX_LM_QUANT_VERSION} \
    LLAMA_REEX_SAGE_A8W8=1 \
    LLAMA_REEX_SAGE_GROUP=64 \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /workspace

RUN grep -Fx "environment_role=runtime" /opt/rx-lm-quant-env/environment.env \
    && grep -Fx "environment_version=${ENV_VERSION}" /opt/rx-lm-quant-env/environment.env \
    && grep -Fx "cuda_variant=${CUDA_VARIANT}" /opt/rx-lm-quant-env/environment.env \
    && grep -Fx "cuda_version=${RX_LM_QUANT_CUDA_VERSION}" /opt/rx-lm-quant-env/environment.env \
    && [[ "${RX_LM_QUANT_DATE_TAG}" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$|^dev$ ]]

COPY --from=project-builder /opt/project-artifacts /tmp/project-artifacts
COPY examples /opt/rx-lm-quant/examples

RUN cd /tmp/project-artifacts \
    && sha256sum --check --strict SHA256SUMS \
    && python3 -m pip install \
        --no-index \
        --no-deps \
        /tmp/project-artifacts/wheels/*.whl \
    && mkdir -p /opt/rx-lm-quant/metadata \
    && tar xf /tmp/project-artifacts/native/rx-lm-quant-native-*.tar.gz \
        -C /opt/rx-lm-quant \
    && cp SHA256SUMS /opt/rx-lm-quant/metadata/project-SHA256SUMS \
    && cd / \
    && rm -rf /tmp/project-artifacts \
    && python3 -m pip check

ENV PATH="${RX_LM_QUANT_HOME}/bin:${PATH}" \
    LD_LIBRARY_PATH="${RX_LM_QUANT_HOME}/lib:${LD_LIBRARY_PATH}"

RUN EXPECTED_VERSION="${RX_LM_QUANT_VERSION}" \
    EXPECTED_TORCH="${TORCH_VERSION}" \
    EXPECTED_CUDA="${RX_LM_QUANT_CUDA_VERSION}" \
    EXPECTED_PYTHON="${PYTHON_VERSION}" \
    python3 - <<'PY'
import importlib.metadata
import os
import subprocess
import sys

import gguf
import quant_pipeline
import torch
import transformers
import accelerate
import datasets

assert quant_pipeline.__version__ == os.environ["EXPECTED_VERSION"]
assert importlib.metadata.version("torch").split("+", 1)[0] == os.environ["EXPECTED_TORCH"]
assert torch.version.cuda == os.environ["EXPECTED_CUDA"]
assert f"{sys.version_info.major}.{sys.version_info.minor}" == os.environ["EXPECTED_PYTHON"]
assert os.environ["LLAMA_REEX_SAGE_A8W8"] == "1"
assert os.environ["LLAMA_REEX_SAGE_GROUP"] == "64"
subprocess.run(["rx-lm-quant", "--help"], check=True, stdout=subprocess.DEVNULL)
for tool in (
    "convert_hf_to_gguf.py",
    "export_awq_hf.py",
    "export_gptq_hf.py",
    "export_smoothquant_hf.py",
    "export_spinquant_hf.py",
    "validate_gptq_gguf.py",
):
    subprocess.run(
        [f"/opt/rx-lm-quant/bin/{tool}", "--help"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
print("rx-lm-quant runtime import check passed", torch.__version__, torch.version.cuda)
PY

RUN printf '%s\n' \
        "rx_lm_quant_version=${RX_LM_QUANT_VERSION}" \
        "release_tag=${RX_LM_QUANT_DATE_TAG}" \
        "environment_version=${ENV_VERSION}" \
        "cuda_variant=${CUDA_VARIANT}" \
        "cuda_version=${RX_LM_QUANT_CUDA_VERSION}" \
        "torch_version=${TORCH_VERSION}" \
        "python_version=${PYTHON_VERSION}" \
        "minimum_driver_version=${MIN_DRIVER_VERSION}" \
        "sage_a8w8_runtime=${LLAMA_REEX_SAGE_A8W8}" \
        "sage_a8w8_group=${LLAMA_REEX_SAGE_GROUP}" \
        "source_revision=${SOURCE_REVISION}" \
        > /opt/rx-lm-quant/metadata/image.env \
    && python3 -m pip freeze --all > /opt/rx-lm-quant/metadata/pip-freeze.txt \
    && dpkg-query --show > /opt/rx-lm-quant/metadata/dpkg-packages.txt

RUN groupadd --gid 10001 rxlm \
    && useradd --uid 10001 --gid rxlm --create-home rxlm \
    && chown -R rxlm:rxlm /workspace

LABEL org.opencontainers.image.title="rx-lm-quant" \
      org.opencontainers.image.description="Offline LLM quantization and GGUF export" \
      org.opencontainers.image.vendor="Reexen" \
      org.opencontainers.image.licenses="BSD-3-Clause" \
      org.opencontainers.image.version="${RX_LM_QUANT_DATE_TAG}" \
      org.opencontainers.image.revision="${SOURCE_REVISION}" \
      com.reexen.rx-lm-quant.environment.version="${ENV_VERSION}" \
      com.reexen.rx-lm-quant.cuda.variant="${CUDA_VARIANT}" \
      com.reexen.rx-lm-quant.cuda.version="${RX_LM_QUANT_CUDA_VERSION}" \
      com.reexen.rx-lm-quant.driver.minimum="${MIN_DRIVER_VERSION}" \
      com.reexen.rx-lm-quant.sage-a8w8.runtime="enabled" \
      com.reexen.rx-lm-quant.sage-a8w8.group="64" \
      com.reexen.rx-lm-quant.torch.version="${TORCH_VERSION}" \
      com.reexen.rx-lm-quant.python.version="${PYTHON_VERSION}"

USER 10001:10001
CMD ["bash"]
