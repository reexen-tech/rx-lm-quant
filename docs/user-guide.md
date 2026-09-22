# 用户指南

本文档说明如何选择 runtime 镜像、准备输入、执行量化、确认结果和处理常见错误。
配置字段的权威说明位于[配置参考](../examples/config/README.md)。

## 运行要求

CPU 工作流要求 Linux x86_64 和 Docker。GPU 工作流还要求 NVIDIA GPU、NVIDIA
Container Toolkit 和与镜像匹配的驱动。镜像选择同时取决于驱动版本和 GPU 计算
能力。

| 变体 | CUDA | 编译架构 | 最低驱动 |
| --- | --- | --- | --- |
| `cu118` | 11.8 | 80、86、89、90 | 520.61.05 |
| `cu126` | 12.6 | 80、86、89、90 | 560.35.05 |
| `cu130` | 13.0 | 80、86、89、90、120 | 580.126.20 |

完整矩阵由 [`docker/variants.json`](../docker/variants.json) 维护。本地 `nvcc`
版本不决定容器选择；容器使用镜像内的 CUDA 用户态环境。

## 准备输入

量化任务需要以下输入：

1. HuggingFace 模型目录，目录中包含 `config.json`；或者一个浮点 GGUF。
2. GPTQ、AWQ、SmoothQuant 和 SpinQuant 使用的本地 JSONL 校准数据。
3. 可选的 PPL 文本数据。
4. 可写输出目录。

校准数据应代表实际输入分布。少量数据适用于接口冒烟，不作为正式精度结论的
依据。

## 编写配置

默认 block-64 量化只需要模型和目标格式：

```json
{
  "model": "/models/Qwen3.5-9B",
  "quant": "Q4_0_64",
  "output": "/workspace/runs/Qwen3.5-9B-Q4_0_64"
}
```

GPTQ 等校准方法使用对象形式：

```json
{
  "model": "/models/Qwen3.5-9B",
  "quant": {
    "method": "gptq",
    "format": "Q4_0_64",
    "calibration": "/datasets/calibration.jsonl"
  },
  "eval": "/datasets/test.txt",
  "output": "/workspace/runs/Qwen3.5-9B-GPTQ-Q4_0_64"
}
```

pipeline 固定使用硬件要求的 BF16 scale，并自动管理 device、resume、默认转换精度和
工具路径。用户配置不接受底层 llama.cpp 参数透传。

## 预检

先运行 dry-run。以下命令可在任意宿主机目录执行：

```bash
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -v /path/to/models:/models:ro \
  -v /path/to/datasets:/datasets:ro \
  -v /path/to/workspace:/workspace \
  rx-lm-quant:v1.0.0-cu126 \
  rx-lm-quant --dry-run /workspace/config.json
```

成功预检满足以下条件：

- 进程退出码为 `0`；
- 输出显示正确的模型、量化方法和格式；
- 输出 GGUF 位于挂载的可写目录；
- `stages` 包含预期的转换、校准、量化和评测阶段。

增加 `--verbose` 可以查看将执行的完整底层命令：

```bash
rx-lm-quant --dry-run --verbose /workspace/config.json
```

## 执行量化

使用与预检相同的挂载，去掉 `--dry-run`：

```bash
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -v /path/to/models:/models:ro \
  -v /path/to/datasets:/datasets:ro \
  -v /path/to/workspace:/workspace \
  rx-lm-quant:v1.0.0-cu126 \
  rx-lm-quant /workspace/config.json
```

每个阶段将标准输出和错误输出写入 `output` 下的独立日志。终端显示阶段名称、日志
位置和最终 GGUF 路径。执行成功时退出码为 `0`，目标 GGUF 和 `manifest.json` 均
存在。

## 缓存与重新评测

pipeline 为转换、imatrix、预处理和量化产物生成 `.rx-cache.json`。缓存签名包含
产品版本、源码身份、模型、校准数据、配置和工具身份。

- 修改评测数据、context 或 chunks 只重新执行 PPL。
- 修改模型、量化格式、方法或校准数据会使相关缓存失效。
- 产物缺少 sidecar 或已被修改时不会复用。

明确需要重建全部阶段时执行：

```bash
rx-lm-quant --force /workspace/config.json
```

## 输出说明

| 文件 | 内容 |
| --- | --- |
| `<model>-<format>.gguf` | 最终 block-64 GGUF |
| `resolved_config.json` | pipeline 使用的完整解析配置 |
| `manifest.json` | 输入、工具、产物哈希和阶段信息 |
| `experiment_report.md` | 面向阅读的运行报告 |
| `<stage>.log` | 阶段命令、时间和工具输出 |
| `*.rx-cache.json` | 可复用产物的缓存签名 |

`resolved_config.json` 用于审计，不是用户配置模板。后续任务继续使用原始 v1 配置。

## 常见问题

### 配置字段未生效

v1 schema 会拒绝未知字段，并返回字段名称。根据错误信息修改配置；不要把
`resolved_config.json` 作为输入。

### 校准方法提示缺少数据

GPTQ、AWQ、SmoothQuant 和 SpinQuant 要求 `quant.calibration` 指向本地 `.jsonl`
文件。RTN 的可选校准可以使用普通文本生成 imatrix。

### 运行时找不到模型或数据

配置路径必须是容器内路径。检查 `-v` 挂载目标与 JSON 中的 `/models`、`/datasets`
和 `/workspace` 是否一致。

### 量化阶段重新执行

查看终端中的 cache miss 原因和对应 `.rx-cache.json`。版本、工具、输入或量化配置
变化都会触发重建。

### 需要使用 FP16 或 FP32 中间 GGUF

在 `advanced.intermediate_gguf_type` 中选择 `f16` 或 `f32`。该设置会使转换和后续
量化缓存失效；最终输出格式仍必须是支持的 block-64 类型。

## 限制

- 输出格式仅限 REEX block-64 类型。
- SpinQuant 固定使用 R1；R2/R4 尚未纳入推理运行时合同。
- 用户接口不提供任意 llama.cpp 参数透传。
- 最低驱动兼容性需要在对应最低驱动机器上验收。
