# rx-lm-quant

大模型量化仓库：JSON 驱动的 `quant_pipeline` 流水线 + 内嵌 REEX 定制 `llama.cpp`。

## 核心能力

- Hugging Face 权重转 GGUF，并执行 REEX block-64、混合精度量化
- PPL 评估与硬件 tiled GGUF 导出
- `rx-lm-quant` CLI 读取一份 JSON 跑完整流水线
- CUDA 12.8 或纯 CPU Docker 镜像交付

## 使用入口

- 客户离线使用（GPU）：[release/README.md](release/README.md)
- 客户离线使用（CPU）：[release/README.cpu.md](release/README.cpu.md)
- LLM 配置说明：[examples/config/README.md](examples/config/README.md)
- REEX 变更说明：[llama.cpp/docs/reex/OUR_CHANGES.md](llama.cpp/docs/reex/OUR_CHANGES.md)
- REEX Q64 用法：[llama.cpp/docs/reex/REEX_Q64_USAGE.md](llama.cpp/docs/reex/REEX_Q64_USAGE.md)

## 主要目录

- `quant_pipeline/`：JSON 驱动的大模型量化流水线和 CLI
- `llama.cpp/`：GGUF 转换、量化和硬件导出工具
- `examples/`：客户示例与配置
- `docker/`：CUDA 12.8 与 CPU 多阶段镜像
- `scripts/`：native、wheel、镜像验证和 Release 构建
- `release/`：客户离线包文档与启动脚本

## 开发构建

本机编译 llama.cpp（REEX Q64 + CUDA）：

```bash
RX_LM_QUANT_ENABLE_CUDA=1 RX_LM_QUANT_CUDA_VERSION=12.8 ./scripts/package_native.sh
```

开发态二进制默认落在 `llama.cpp/build_release/`，也可自行 cmake 到 `llama.cpp/build_cuda/`。
`quant_pipeline` 会按 `$RX_LM_QUANT_HOME` → `/opt/rx-lm-quant` → `llama.cpp/build_cuda|build_cpu` 查找工具。

仅构建 Python 包：

```bash
pip install -e .
```

跑示例（需先装好二进制）：

```bash
rx-lm-quant --dry-run examples/config/llm_quant.json
python -m quant_pipeline --dry-run examples/config/llm_quant.json
python examples/llm_quick_start.py examples/config/llm_quant.json --dry-run
```

## 构建离线 Release

版本号在打包装时生成，不写死在仓库里：

- 对外标签：`vYYMMDD`（可用 `RX_LM_QUANT_RELEASE_DATE=260831` 覆盖）
- wheel / native 内部版本：`YY.M.D`（例如 `260831` → `26.8.31`，满足 PEP 440）

构建机需要 Docker。GPU 包还需要 NVIDIA Driver：

```bash
./scripts/release_build.sh
./scripts/release_build_cpu.sh
```

默认制品位于 `.release/export/`：

```text
rx-lm-quant-vYYMMDD-release.tar.gz
rx-lm-quant-vYYMMDD-cpu-release.tar.gz
```

## 许可证

BSD-3-Clause

Copyright (c) 2024, Qualcomm Innovation Center, Inc. All rights reserved.
