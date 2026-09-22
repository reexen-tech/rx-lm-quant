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

`quant` 使用字符串时执行默认 block-64 量化。省略 `output` 时，结果写入执行目录下
的 `./runs/Qwen3.5-9B-Q4_0_64/`。

## 顶层字段

| 字段 | 类型 | 必填 | 缺省行为 |
| --- | --- | --- | --- |
| `schema_version` | 字符串或整数 | 否 | 使用 `1`；显式值接受 `1`、`"1"` 或 `"v1"` |
| `model` | 字符串 | 是 | 无；HuggingFace 模型目录或浮点 GGUF 路径 |
| `quant` | 字符串或对象 | 是 | 无；字符串形式等价于 RTN 方法 |
| `output` | 字符串 | 否 | `./runs/<model>-<method-format>/` |
| `eval` | 字符串或对象 | 否 | 不执行 PPL 评测 |
| `mixed_precision` | 对象数组 | 否 | 不设置 tensor 类型覆盖 |
| `advanced` | 对象 | 否 | 使用各方法的受控默认值 |

相对路径以启动 CLI 时的工作目录为基准。CLI 会在任何底层工具启动前检查模型、校准
数据和评测数据是否存在。HuggingFace 模型目录还必须包含 `config.json`。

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
| `rtn` | 六种硬件 block-64 格式 | 默认 block-64 量化；可选文本校准生成 imatrix |
| `gptq` | `Q4_0_64`、`Q4_1_64`、`Q8_0_64` | 使用本地 JSONL 生成 packed Q64，并自动验证 |
| `awq` | `Q4_0_64`、`Q4_1_64` | 使用本地 JSONL 生成 AWQ 中间模型，再执行 RTN |
| `smoothquant` | 六种硬件 block-64 格式 | 使用本地 JSONL 生成 SmoothQuant 中间模型，再执行 RTN |
| `spinquant` | `Q4_0_64`、`Q4_1_64`、`Q8_0_64` | 执行 R1 + GPTQ；R2/R4 固定关闭 |

六种硬件格式是 `Q4_0_64`、`Q4_1_64`、`Q5_0_64`、`Q5_1_64`、
`Q8_0_64` 和 `Q8_1_64`。GPTQ、AWQ、SmoothQuant 和 SpinQuant 只接受
HuggingFace 模型目录。算法的 BF16 scale、device、resume、dtype 和 Hessian 策略
属于硬件或实现合同，不接受用户覆盖。

RTN 使用 imatrix 时也通过 `quant.calibration` 表达。该路径接受 llama-imatrix 可以
读取的文本数据：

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

评测参数必须满足 llama-perplexity 的取值要求。修改 `eval` 只重新执行 PPL，不会使
已经匹配的量化 GGUF 缓存失效。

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
2. schema 为省略的公开字段填充上述缺省值。
3. pipeline 注入硬件合同、方法参数、工具路径和报告设置。

用户字段不能覆盖第 3 步的固定合同。工具路径按 `RX_LM_QUANT_HOME`、安装目录
`/opt/rx-lm-quant`、源码构建目录的顺序解析，但这些路径不属于 JSON 接口。

配置仅在每次 CLI 启动时加载一次。修改 JSON 后需要重新运行命令；pipeline 不会
热重载配置。运行时会把完整解析结果写入 `resolved_config.json` 供审计，该文件不
能作为后续任务的输入配置。

## 错误行为

以下问题会在底层工具启动前使 CLI 返回非零退出码：

- 顶层、`quant`、`eval` 或 `advanced` 出现未知字段；
- 缺少 `model`、`quant` 或对象形式的 `quant.format`；
- 模型或数据路径不存在，HuggingFace 目录缺少 `config.json`；
- 非 RTN 方法缺少本地 `.jsonl` 校准文件；
- 方法与格式、高级字段或 mixed precision 组合不兼容；
- 数值字段超出 schema 已校验的范围。

CLI 默认输出简短错误且不显示 Python traceback。先使用 `--dry-run` 检查解析结果和
阶段计划，使用 `--verbose` 查看完整底层命令。

## 缓存与重新校准

转换、校准和量化产物旁会写入 `.rx-cache.json`。模型、量化配置、校准文件、产品
版本或工具身份变化时，相关缓存自动失效。需要无条件重建全部阶段时执行：

```bash
rx-lm-quant --force /path/to/config.json
```

更换正式校准数据后直接重新运行原始 v1 配置即可，不要编辑或重新加载
`resolved_config.json`。

## 使用仓库示例

示例文件使用容器路径。运行前需要准备 runtime 镜像、模型、校准数据、评测数据和
可写工作目录，并按实际挂载修改 JSON。完整容器命令见[用户指南](../../docs/user-guide.md)。

在仓库根目录或 runtime 镜像内预检一个已修改的示例：

```bash
rx-lm-quant --dry-run examples/config/llm_quant.json
```

预检成功时命令退出码为 `0`，输出包含模型、方法、格式、目标 GGUF 和阶段列表。
去掉 `--dry-run` 后执行量化；结果写入示例中的 `output`，并至少生成目标 GGUF 和
`manifest.json`。示例中的数据路径只是占位，不能直接用于正式精度评估。

| 文件 | 用途 |
| --- | --- |
| `llm_quant.json` | RTN |
| `llm_quant_gptq.json` | GPTQ |
| `llm_quant_awq.json` | AWQ |
| `llm_quant_smoothquant.json` | SmoothQuant |
| `llm_quant_spinquant.json` | SpinQuant R1 + GPTQ |
