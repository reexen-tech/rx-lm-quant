# rx-lm-quant

大模型离线量化工具：JSON 驱动的 `quant_pipeline` 流水线，以及内嵌 REEX
定制 `llama.cpp` 的转换、量化和 PPL 工具。

## 能力

- Hugging Face 权重转换为 GGUF
- REEX block-64 和混合精度量化
- RTN、GPTQ、AWQ、SmoothQuant 和安全 SpinQuant 流程
- imatrix 校准与 PPL 评估
- Linux x86_64 多 CUDA Docker 交付

## Runtime 镜像

| 变体 | Python | CUDA | 编译架构 | 最低 NVIDIA Driver |
| --- | --- | --- | --- | --- |
| `cpu`（可选） | 3.10 | - | x86_64 | - |
| `cu118` | 3.10 | 11.8 | 80、86、89、90 | 520.61.05 |
| `cu126` | 3.10 | 12.6 | 80、86、89、90 | 560.35.05 |
| `cu130` | 3.12 | 13.0 | 80、86、89、90、120 | 580.126.20 |

镜像标签为 `rx-lm-quant:v1.0.0-cpu`、`-cu118`、`-cu126`、`-cu130`。三个
GPU 镜像分别包含一套 CUDA 用户态环境，不在单个镜像中混装多套 CUDA。

## 使用

```bash
docker run --rm --gpus all \
  -v /data/models:/models:ro \
  -v "$PWD/workspace:/workspace" \
  rx-lm-quant:v1.0.0-cu126 \
  rx-lm-quant --dry-run /opt/rx-lm-quant/examples/config/llm_quant.json
```

相同版本、模型、校准输入和量化配置会复用已有转换、imatrix 和量化产物；更换
评估数据集只重新执行 PPL。使用 `rx-lm-quant --force <config.json>` 强制重新生成。

配置说明见 [examples/config/README.md](examples/config/README.md)。

## 开发

仅安装 Python 编排层：

```bash
pip install -e .
```

本机编译 native 工具：

```bash
RX_LM_QUANT_ENABLE_CUDA=1 \
RX_LM_QUANT_CUDA_VERSION=12.6 \
RX_LM_QUANT_CUDA_ARCHITECTURES='80;86;89;90' \
./scripts/package_native.sh
```

## 构建与发布

首次准备可跨产品版本复用的 build/runtime 环境：

```bash
./scripts/environment/build.sh --no-export
```

默认构建并导出三个 GPU runtime 镜像：

```bash
./scripts/release/build.sh
```

CPU 镜像是可选 target，需显式构建：

```bash
./scripts/release/build.sh cpu
```

依赖矩阵唯一维护入口是 `docker/variants.json`。修改后执行：

```bash
python3 scripts/dependencies.py lock
python3 scripts/dependencies.py check
```

完整流程见 [docs/Release_packaging.md](docs/Release_packaging.md)。

## 许可证

[BSD-3-Clause](LICENSE)
