# rx-lm-quant 配置 v1

本文件是用户配置的权威参考。`rx-lm-quant` CLI 在进程启动时读取一份 JSON，校验
模型、量化方法和数据路径，再生成底层工具的执行计划。二进制路径、BF16 scale、
GPU offload、缓存、resume、imatrix 参数和报告文件由 pipeline 管理。

## 最小配置

```json
{
  "model": "/models/Qwen3.5-9B",
  "quant": "Q4_0_64"
}
```

`quant` 使用字符串时执行直接 block-64 量化。省略 `output` 时，字符串形式写入
`./runs/<model>-<format>/`，对象形式写入
`./runs/<model>-<method>-<format>/`。相对路径以启动 CLI 时的工作目录为基准。

## 顶层字段

| 字段 | 类型 | 必填 | 缺省行为 |
| --- | --- | --- | --- |
| `model` | 字符串 | 是 | 无；HuggingFace 模型目录或浮点 GGUF 路径 |
| `quant` | 字符串或对象 | 是 | 无；字符串形式等价于 RTN 方法 |
| `output` | 字符串 | 否 | 根据模型、方法和格式生成 `./runs/.../` |
| `eval` | 字符串或对象 | 否 | 不执行 PPL 评测 |
| `mixed_precision` | 对象数组 | 否 | 不设置 tensor 类型覆盖 |
| `advanced` | 对象 | 否 | 使用各方法的受控默认值 |

CLI 会在任何底层工具启动前检查模型、校准数据和评测数据是否存在。HuggingFace
模型目录还必须包含 `config.json`。

## 量化配置

对象形式包含以下字段：

| 字段 | 类型 | 必填 | 缺省行为 |
| --- | --- | --- | --- |
| `method` | 字符串 | 否 | `rtn` |
| `format` | 字符串 | 是 | 无 |
| `calibration` | 字符串 | 视方法而定 | RTN 不使用校准；其他方法必须提供本地 JSONL |

```json
{
  "model": "/models/Qwen3.5-9B",
  "quant": {
    "method": "gptq",
    "format": "Q4_0_64",
    "calibration": "/datasets/calibration.jsonl"
  }
}
```

| 方法 | 支持格式 | 校准与执行行为 |
| --- | --- | --- |
| `rtn` | 六种硬件 block-64 格式 | 直接 block-64 量化；可选文本校准生成 imatrix |
| `gptq` | `Q4_0_64`、`Q4_1_64`、`Q8_0_64` | 使用本地 JSONL 生成 packed Q64，并自动验证 |
| `awq` | `Q4_0_64`、`Q4_1_64` | 使用本地 JSONL 生成 AWQ 中间模型，再执行 RTN |
| `smoothquant` | 六种硬件 block-64 格式 | 使用本地 JSONL 生成 SmoothQuant 中间模型，再执行 RTN |
| `spinquant` | `Q4_0_64`、`Q4_1_64`、`Q8_0_64` | 执行 R1 + GPTQ；R2/R4 固定关闭 |

六种硬件格式是 `Q4_0_64`、`Q4_1_64`、`Q5_0_64`、`Q5_1_64`、
`Q8_0_64` 和 `Q8_1_64`。GPTQ、AWQ、SmoothQuant 和 SpinQuant 只接受
HuggingFace 模型目录。算法的 BF16 scale、device、resume、dtype 和 Hessian 策略
属于硬件或实现合同，不接受用户覆盖。

### 模型范围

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

`rtn` 是直接 block-64 量化的方法标识。该方法使用 imatrix 时也通过
`quant.calibration` 表达，路径接受 llama-imatrix 可以读取的文本数据：

```json
{
  "model": "/models/Qwen3.5-9B",
  "quant": {
    "method": "rtn",
    "format": "Q4_0_64",
    "calibration": "/datasets/wiki.train.raw"
  }
}
```

## 评测配置

字符串简写会使用 `context=512` 和 `chunks=8`：

```json
"eval": "/datasets/test.txt"
```

对象形式允许显式设置 PPL 参数：

```json
"eval": {
  "dataset": "/datasets/test.txt",
  "context": 512,
  "chunks": 8
}
```

| 字段 | 类型 | 缺省值 | 说明 |
| --- | --- | --- | --- |
| `dataset` | 字符串 | 无 | PPL 文本路径；存在时启用评测 |
| `context` | 整数 | `512` | 传递给 llama-perplexity 的上下文长度 |
| `chunks` | 整数 | `8` | 传递给 llama-perplexity 的数据块数 |

评测参数必须满足 llama-perplexity 的取值要求。启用 `eval` 后，pipeline 使用相同
参数分别评测中间浮点 GGUF 和最终量化 GGUF，并计算 PPL 的绝对变化及相对变化。
两次工具输出分别写入 `logs/perplexity_baseline.log` 和
`logs/perplexity_quantized.log`。修改 `eval` 只重新执行两次评测，不会使已经匹配
的转换或量化 GGUF 缓存失效。

## 高级配置

```json
{
  "model": "/models/Qwen3.5-9B",
  "quant": {
    "method": "gptq",
    "format": "Q4_0_64",
    "calibration": "/datasets/calibration.jsonl"
  },
  "advanced": {
    "calibration_samples": 256,
    "calibration_sequence_length": 1024,
    "intermediate_gguf_type": "bf16"
  }
}
```

| 字段 | 类型 | 缺省值 | 适用范围与约束 |
| --- | --- | --- | --- |
| `intermediate_gguf_type` | 字符串 | `bf16` | `bf16`、`f16` 或 `f32`；同时接受对应的完整 dtype 别名 |
| `calibration_samples` | 正整数 | GPTQ/AWQ/SpinQuant 为 `128`，SmoothQuant 为 `512` | 非 RTN 方法 |
| `calibration_sequence_length` | 正整数 | `512` | 非 RTN 方法 |
| `imatrix_chunks` | 正整数 | `100` | 仅 RTN imatrix |
| `smoothquant_alpha` | 0 到 1 的数字 | 由 SmoothQuant 工具决定 | 仅 SmoothQuant |
| `output_tensor_type` | 字符串 | 不覆盖 | RTN、AWQ 和 SmoothQuant；值为硬件 block-64 类型 |
| `token_embedding_type` | 字符串 | 不覆盖 | RTN、AWQ 和 SmoothQuant；值为硬件 block-64 类型 |

`intermediate_gguf_type` 的别名包括 `bfloat16`、`fp16`、`float16`、`fp32` 和
`float32`。改变中间 GGUF 类型会使转换及后续量化缓存失效。

`mixed_precision` 按顺序向 llama-quantize 传递 tensor 正则覆盖：

```json
"mixed_precision": [
  {"pattern": ".*\\.attn_v\\.weight$", "type": "Q5_0_64"}
]
```

每一项都必须包含可编译的 `pattern` 正则和受支持的 block-64 `type`。该字段适用于
以 RTN 完成最终量化的方法，不适用于 GPTQ 和 SpinQuant。

## 默认值与优先级

配置按以下顺序解析：

1. CLI 读取用户 JSON 中的显式值。
2. 配置解析器为省略的公开字段填充上述缺省值。
3. pipeline 注入硬件合同、方法参数、工具路径和报告设置。

用户字段不能覆盖第 3 步的固定合同。工具路径按 `RX_LM_QUANT_HOME`、安装目录
`/opt/rx-lm-quant`、源码构建目录的顺序解析，但这些路径不属于 JSON 接口。

## 保存与重新运行

用户 JSON 是任务配置的权威来源，pipeline 不会修改该文件，也不提供单独的保存
命令。配置仅在每次 CLI 启动时加载一次；修改 JSON 后需要重新运行命令。

运行时会把完整解析结果写入 `reports/resolved_config.json` 供审计。该文件包含实现
字段，后续任务继续读取原始用户 JSON。修改校准数据或量化设置后重新运行时，
pipeline 会根据缓存签名重建受影响的阶段。

## 错误行为

以下问题会在底层工具启动前使 CLI 返回非零退出码：

- 顶层、`quant`、`eval` 或 `advanced` 出现未知字段；
- 缺少 `model`、`quant` 或对象形式的 `quant.format`；
- 模型或数据路径不存在，HuggingFace 目录缺少 `config.json`；
- 非 RTN 方法缺少本地 `.jsonl` 校准文件；
- 方法与格式、高级字段或 mixed precision 组合不兼容；
- `advanced` 中要求正整数或限定范围的数值字段不合法。

CLI 默认输出简短错误且不显示 Python traceback。先使用 `--dry-run` 检查解析结果和
阶段计划，使用 `--verbose` 查看完整底层命令。

## 缓存与重新校准

转换、校准和量化产物旁会写入 `.rx-cache.json`。模型、量化配置、校准文件、产品
版本或工具身份变化时，相关缓存自动失效。需要无条件重建全部阶段时执行：

```bash
rx-lm-quant --force /path/to/config.json
```

更换正式校准数据后直接修改并重新运行原始 v1 配置。

## 使用仓库示例

示例文件使用容器路径。运行前需要准备模型、校准数据、评测数据和可写工作目录，
并按实际挂载修改 JSON。完整的镜像加载与容器命令见
[用户指南](../../docs/user-guide.md)。

在源码仓库根目录安装项目并准备 native 工具后，可以预检一个已修改的示例：

```bash
rx-lm-quant --dry-run examples/config/llm_quant.json
```

runtime 镜像中的原始示例位于 `/opt/rx-lm-quant/examples/config/`。实际任务应把
修改后的配置保存在已挂载的 `/workspace` 中，并按照用户指南执行
`/workspace/config.json`。

预检成功时命令退出码为 `0`，输出包含模型、方法、格式、目标 GGUF 和阶段列表。
去掉 `--dry-run` 后执行量化；结果写入配置的 `output`，并至少生成目标 GGUF 和
`reports/manifest.json`。示例路径是公开占位值，正式精度评估需要使用代表性校准
数据。

| 文件 | 用途 |
| --- | --- |
| `llm_quant.json` | RTN |
| `llm_quant_gptq.json` | GPTQ |
| `llm_quant_awq.json` | AWQ |
| `llm_quant_smoothquant.json` | SmoothQuant |
| `llm_quant_spinquant.json` | SpinQuant R1 + GPTQ |
