# 用户指南

本文档说明如何选择并加载 runtime 镜像、准备输入、执行量化、确认结果和处理常见
错误。配置字段说明见[配置说明](../examples/config/README.md)。

## 选择镜像

所有 runtime 镜像要求 Linux x86_64、Docker、NVIDIA GPU、NVIDIA Container
Toolkit，以及与镜像匹配的驱动和计算能力。

| 变体 | CUDA | Python | 编译架构 | 最低驱动 |
| --- | --- | --- | --- | --- |
| `cu118` | 11.8 | 3.10 | 80、86、89、90 | 520.61.05 |
| `cu126` | 12.6 | 3.10 | 80、86、89、90 | 560.35.05 |
| `cu130` | 13.0 | 3.12 | 80、86、89、90、120 | 580.126.20 |

GPU 镜像由宿主机驱动版本和 GPU 计算能力共同确定。本地 `nvcc` 版本不参与容器
选择，因为容器使用镜像内的 CUDA 用户态环境。完整矩阵由
[`docker/variants.json`](../docker/variants.json) 维护。

## 加载发布镜像

发布包以 `tar.zst` 提供 runtime 镜像。以下示例假设发布包包含 `cu126`，并从发布
包目录执行；宿主机需要 Docker、`zstd` 和可用的 Docker daemon。

```bash
sha256sum --check --strict SHA256SUMS
zstd -dc rx-lm-quant-v1.0.0-cu126-linux-amd64.tar.zst | docker load
docker image inspect rx-lm-quant:v1.0.0-cu126 >/dev/null
```

校验文件全部显示 `OK`、`docker load` 输出镜像名称且最终命令退出码为 `0` 时，镜像
加载成功。

需要从源码生成镜像时，按照[构建与发布](Release_packaging.md)执行产品构建流程。

## 准备输入

量化任务使用以下输入：

1. HuggingFace 模型目录，目录中包含 `config.json`；或者一个浮点 GGUF。
2. GPTQ、AWQ、SmoothQuant 和 SpinQuant 使用的本地 JSONL 校准数据。
3. 可选的 PPL 文本数据。
4. 保存配置和结果的可写工作目录。

校准数据应代表实际输入分布。少量数据适用于接口冒烟，不作为正式精度结论的
依据。下文假设宿主机使用以下目录：

```text
/path/to/models/       模型
/path/to/datasets/     校准与评测数据
/path/to/workspace/    配置、结果和日志
```

### 支持的模型

直接 block-64 量化适用于内嵌 HuggingFace-to-GGUF converter 能够转换的模型。
校准方法通过结构适配器支持以下模型族：

| 模型族 | GPTQ | AWQ | SmoothQuant | SpinQuant |
| --- | --- | --- | --- | --- |
| Qwen2 | 支持 | 支持 | 支持 | 支持 |
| Qwen3 | 支持 | 支持 | 支持 | 支持 |
| Qwen3.5 dense | 支持 | 支持 | 支持 | 支持 |
| Qwen3.5 MoE | 支持 | 支持 | 支持 | 支持 |

该矩阵表示源码包含对应结构适配和导出路径。具体模型尺寸、Transformers 版本、设备
内存和校准覆盖仍需在目标环境验证；结构不匹配时 exporter 返回非零退出码。

## 编写配置

在 `/path/to/workspace/config.json` 中写入默认 block-64 量化配置：

```json
{
  "model": "/models/Qwen3.5-9B",
  "quant": "Q4_0_64"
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
  "eval": "/datasets/test.txt"
}
```

配置使用容器内路径。pipeline 负责 BF16 scale、device、resume、默认转换精度和
工具路径等底层参数。
CUDA runtime 默认以 group 64 启用 SageAttention A8W8，该行为属于产品运行时合同，
不需要用户在 JSON 中配置。

## 运行任务

先在任意宿主机目录执行预检：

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

预检成功满足以下条件：

- 进程退出码为 `0`；
- 输出显示正确的模型、量化方法、格式和目标 GGUF；
- `stages` 包含预期的转换、校准、量化、基线评测和量化后评测阶段。

需要检查底层命令时，在 `--dry-run` 后增加 `--verbose`。确认计划后执行量化：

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

每个阶段将标准输出和错误输出写入本次 execution 的 `logs/` 目录。启用评测时，
pipeline 先评测中间浮点 GGUF，再评测最终量化 GGUF，并输出 PPL 的绝对变化和相对
变化。命令退出码为 `0`，且终端显示的 execution 目录中存在
`reports/manifest.json` 时，量化成功。

## 缓存与重新评测

pipeline 为转换、imatrix、方法预处理和量化产物生成 `.rx-cache.json`。缓存签名
包含产品版本、源码身份、模型、校准数据、配置和工具身份。

- 修改评测数据、`context` 或 `chunks` 时重新执行基线和量化后 PPL，并复用匹配的
  转换与量化产物。
- 修改模型、量化格式、方法或校准数据时重建受影响的阶段。
- 产物缺少 sidecar 或内容发生变化时重建对应阶段。

需要无条件重建全部阶段时，在执行命令中加入 `--force`：

```bash
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -v /path/to/models:/models:ro \
  -v /path/to/datasets:/datasets:ro \
  -v /path/to/workspace:/workspace \
  rx-lm-quant:v1.0.0-cu126 \
  rx-lm-quant --force /workspace/config.json
```

## 输出说明

省略 `output` 时，pipeline 使用以下任务目录：

```text
/workspace/runs/<model>/<format>/<recipe>/
```

该路径对应宿主机的 `/path/to/workspace/runs/...`。显式设置 `output` 时，配置值直接
作为任务目录，不再追加模型、格式或 recipe 层级。

| 路径 | 内容 |
| --- | --- |
| `gguf/<model>-<type>.gguf` | 中间浮点 GGUF 和最终 block-64 GGUF |
| `calibration/imatrix.gguf` | RTN 可选 imatrix |
| `calibration/smoothquant-act-scales.pt` | SmoothQuant activation scale cache |
| `staging/01-<stage>/` | 方法预处理生成的 HuggingFace 中间模型 |
| `executions/<execution-id>/logs/<stage>.log` | 单次执行的阶段命令、时间和工具输出 |
| `executions/<execution-id>/reports/resolved_config.json` | 单次执行使用的完整解析配置 |
| `executions/<execution-id>/reports/manifest.json` | 单次执行的输入、工具、产物哈希和阶段信息 |
| `executions/<execution-id>/reports/experiment_report.md` | 单次执行的配置摘要、阶段和 PPL 对比 |
| `<artifact>.rx-cache.json` | 与对应可复用产物相邻的缓存签名 |

每次 CLI 调用都会创建新的 UTC execution ID，因此日志和报告不会覆盖。后续任务
继续读取原始用户配置；resolved config 只用于审计。旧目录结构中的产物不会自动
迁移。

启用 `eval` 后，两次评测使用相同的数据集、上下文长度和数据块数。终端显示基线
PPL、量化后 PPL、绝对变化和相对变化；正数表示量化后的 PPL 上升。
RTN、AWQ 和 SmoothQuant 使用进入最终量化器前的浮点 GGUF 作为基线。GPTQ 和
SpinQuant 启用评测时会从原始 HuggingFace 模型额外生成一个可复用的浮点 GGUF。

## 常见问题

### 配置包含未知字段

v1 配置接口会拒绝未知字段，并在错误中返回字段名称。根据
[配置说明](../examples/config/README.md)修改原始用户配置。

### 校准方法提示缺少数据

GPTQ、AWQ、SmoothQuant 和 SpinQuant 要求 `quant.calibration` 指向本地 `.jsonl`
文件。直接 block-64 量化的可选校准接受 llama-imatrix 可读取的文本。

### 容器找不到模型或数据

检查 `-v` 挂载目标与 JSON 中的 `/models`、`/datasets` 和 `/workspace` 是否一致。
宿主机路径和容器内路径是两个独立命名空间。

### 量化阶段重新执行

终端会显示“缓存未命中”原因。检查对应 `.rx-cache.json`，确认产品版本、工具、输入和
量化配置是否发生变化。

### 使用 FP16 或 FP32 中间 GGUF

在 `advanced.intermediate_gguf_type` 中选择 `f16` 或 `f32`。该设置会使转换和后续
量化缓存失效，最终输出格式仍为支持的 block-64 类型。

## 限制

- 输出格式为 REEX block-64 类型。
- SpinQuant 使用 R1；R2/R4 需要配套的推理运行时实现。
- 用户接口由配置说明中列出的字段组成，底层 llama.cpp 参数由 pipeline 管理。
- 最低驱动兼容性需要在对应最低驱动机器上验收。
