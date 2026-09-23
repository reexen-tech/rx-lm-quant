# rx-lm-quant 配置 v1

本文件是用户配置的权威参考。`rx-lm-quant` CLI 在进程启动时读取一份 JSON，校验
模型、量化方法和数据路径，再调用底层工具完成量化。二进制路径、BF16 scale、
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

| 字段 | 类型 | 必填 | 含义与缺省行为 |
| --- | --- | --- | --- |
| `model` | 字符串 | 是 | 待量化模型在当前运行环境中的路径。可以是 HuggingFace 模型目录，也可以是已有的浮点 GGUF。GPTQ、AWQ、SmoothQuant 和 SpinQuant 只接受 HuggingFace 目录。 |
| `quant` | 字符串或对象 | 是 | 选择最终 block-64 格式，并可选择量化方法和校准数据。字符串形式是直接量化的简写；对象形式用于校准方法或 RTN imatrix。 |
| `output` | 字符串 | 否 | 本次任务的可写输出根目录。pipeline 会在其下创建 `gguf/`、`calibration/`、`staging/`、`logs/` 和 `reports/`。省略时按模型、方法和格式生成 `./runs/.../`。 |
| `eval` | 字符串或对象 | 否 | 配置 PPL 数据集和评测规模。存在时分别评测中间浮点 GGUF 与最终量化 GGUF；省略时不评测。 |
| `mixed_precision` | 对象数组 | 否 | 按 tensor 名称正则覆盖最终 GGUF 的权重格式，使一个模型同时使用多种硬件 block-64 类型。省略时不增加覆盖。 |
| `advanced` | 对象 | 否 | 调整转换精度、校准规模或特殊 tensor 类型。只接受本文列出的受控字段；省略时使用产品默认值。 |

CLI 会在任何底层工具启动前检查模型、校准数据和评测数据是否存在。HuggingFace
模型目录还必须包含 `config.json`。

### 路径含义

JSON 中的路径由运行 CLI 的环境解释。在 Docker 中，它们必须写成容器内路径，而不
是宿主机路径。例如宿主机目录通过 `-v /path/to/models:/models:ro` 挂载后，
`model` 应写成 `/models/<model-name>`。`model`、校准数据和评测数据可以只读挂载；
`output` 必须位于可写挂载中。相对路径以启动 `rx-lm-quant` 时的工作目录为基准。

## 量化配置

字符串形式只表达最终格式，例如：

```json
"quant": "Q4_0_64"
```

它等价于选择 `rtn` 且不生成 imatrix。对象形式可以进一步选择方法和校准数据：

| 字段 | 类型 | 必填 | 含义与缺省行为 |
| --- | --- | --- | --- |
| `method` | 字符串 | 否 | 量化 recipe。可选 `rtn`、`gptq`、`awq`、`smoothquant` 或 `spinquant`；省略时使用 `rtn`。 |
| `format` | 字符串 | 是 | 最终 GGUF 中普通可量化权重使用的默认 block-64 类型。它不控制中间 GGUF 精度。 |
| `calibration` | 字符串 | 视方法而定 | 校准数据在当前运行环境中的路径。GPTQ、AWQ、SmoothQuant、SpinQuant 必须使用每行含非空 `text` 字段的本地 JSONL；RTN 可选普通文本，用于生成 imatrix。 |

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

| 方法 | 作用 | 支持格式 | 校准与执行行为 |
| --- | --- | --- | --- |
| `rtn` | 不做算法预处理，直接把浮点权重转换为 block-64。 | 六种硬件 block-64 格式 | `calibration` 可省略；提供普通文本时先生成 imatrix。 |
| `gptq` | 使用校准数据生成 GPTQ packed 权重。 | `Q4_0_64`、`Q4_1_64`、`Q8_0_64` | 要求本地 JSONL；生成 packed GGUF 后自动验证 sidecar 与 tensor。 |
| `awq` | 搜索并应用 activation-aware scale/clip，再进行最终 RTN。 | `Q4_0_64`、`Q4_1_64` | 要求本地 JSONL；先生成 AWQ HuggingFace 中间模型。 |
| `smoothquant` | 根据 activation scale 平滑权重和激活范围，再进行最终 RTN。 | 六种硬件 block-64 格式 | 要求本地 JSONL；activation scale 可在中断后恢复。 |
| `spinquant` | 执行 SpinQuant R1，再使用 GPTQ 生成 packed 权重。 | `Q4_0_64`、`Q4_1_64`、`Q8_0_64` | 要求本地 JSONL；R2/R4 固定关闭。 |

六种硬件格式是 `Q4_0_64`、`Q4_1_64`、`Q5_0_64`、`Q5_1_64`、
`Q8_0_64` 和 `Q8_1_64`。`W4A8` / `W8A8` 描述部署时如何计算，不能写入 `quant`
或 `quant.format`。GPTQ、AWQ、SmoothQuant 和 SpinQuant 只接受 HuggingFace
模型目录。算法的 BF16 scale、device、resume、dtype 和 Hessian 策略属于硬件或
实现合同，不接受用户覆盖。

非 RTN 方法使用的校准 JSONL 每行至少包含一个非空 `text` 字段：

```json
{"text": "A representative calibration sample."}
```

其他字段会被忽略。校准文本应覆盖真实业务中的语言、主题和长度分布；仅为快速验证
准备的少量记录不能用于正式精度结论。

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

| 字段 | 类型 | 缺省值 | 含义 |
| --- | --- | --- | --- |
| `dataset` | 字符串 | 无 | llama-perplexity 可读取的普通文本文件路径。该文本同时用于浮点 baseline 和最终量化模型，保证两次 PPL 可直接比较。 |
| `context` | 正整数 | `512` | 每个评测上下文的最大 token 数，对应 llama-perplexity 的 `-c`。增大它会提高上下文覆盖和显存需求。 |
| `chunks` | 正整数 | `8` | 最多处理的数据块数，对应 `--chunks`。增大它通常能让 PPL 更稳定，但会线性增加评测时间。 |

评测参数必须满足 llama-perplexity 的取值要求。启用 `eval` 后，pipeline 使用相同
参数分别评测中间浮点 GGUF 和最终量化 GGUF，并计算 PPL 的绝对变化及相对变化。
两次工具输出分别写入 `logs/perplexity_baseline.log` 和
`logs/perplexity_quantized.log`。修改 `eval` 只重新执行两次评测，不会使已经匹配
的转换或量化 GGUF 缓存失效。

省略 `context` 和 `chunks` 时是 512×8，用来确认 GGUF 能评测。比较不同方法或写入
对外材料时，数据集、上下文和块数必须相同。协议不同的 PPL 不能并列。本仓库不把
尚未按同一协议复现的数字当作可引用结果。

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

| 字段 | 类型 | 缺省值 | 含义、适用范围与影响 |
| --- | --- | --- | --- |
| `intermediate_gguf_type` | 字符串 | `bf16` | HuggingFace 转换阶段和 PPL baseline 使用的浮点 GGUF 类型。可选 `bf16`、`f16`、`f32`；精度越高通常文件越大。最终输出仍由 `quant.format` 决定。 |
| `calibration_samples` | 正整数 | GPTQ/AWQ/SpinQuant 为 `128`，SmoothQuant 为 `512` | 非 RTN 方法请求读取的校准样本数。较小值适合流程冒烟；较大值提高数据覆盖，同时增加校准时间。实际 token block 数可能因文本长度而不同。 |
| `calibration_sequence_length` | 正整数 | `512` | 每条校准样本最多使用的 token 数。缩短可减少时间和显存，但会降低长上下文覆盖。仅适用于非 RTN 方法。 |
| `imatrix_chunks` | 正整数 | `100` | RTN 使用 imatrix 时，llama-imatrix 最多处理的数据块数。增大它会增加校准覆盖和运行时间；其他方法不接受该字段。 |
| `smoothquant_alpha` | 0 到 1 的数字 | 由模型适配器决定 | SmoothQuant 在权重与 activation 范围之间分配平滑强度的系数。它不是越大越好，需要通过 PPL 对比选择；其他方法不接受该字段。 |
| `output_tensor_type` | 字符串 | 不覆盖 | 单独指定最终模型 `output.weight` 的硬件 block-64 类型。适用于 RTN、AWQ、SmoothQuant；用于让输出层采用高于或不同于默认格式的精度。 |
| `token_embedding_type` | 字符串 | 不覆盖 | 单独指定 token embedding 权重的硬件 block-64 类型。适用于 RTN、AWQ、SmoothQuant；用于保护词嵌入层精度。 |

`intermediate_gguf_type` 的别名包括 `bfloat16`、`fp16`、`float16`、`fp32` 和
`float32`。改变中间 GGUF 类型会使转换及后续量化缓存失效。

示例 `llm_quant_awq.json` 显式使用较小的 `calibration_samples` 和
`calibration_sequence_length` 以缩短流程验证时间。这两个值覆盖默认值，仅适合
smoke test；正式比较应根据代表性数据和目标精度重新设置。

## Mixed precision 配置

`mixed_precision` 只控制最终 GGUF 的权重存储类型，不改变 activation、scale、
中间 GGUF 或评测精度。pipeline 按数组顺序向 llama-quantize 传递 tensor 正则覆盖：

```json
"mixed_precision": [
  {"pattern": ".*\\.attn_v\\.weight$", "type": "Q5_0_64"}
]
```

| 子字段 | 类型 | 含义 |
| --- | --- | --- |
| `pattern` | 字符串 | 用于搜索 GGUF tensor 名称的正则表达式，不要求匹配完整名称。一个 tensor 同时命中多条规则时，第一条生效，因此更具体的规则应放在前面。 |
| `type` | 字符串 | 命中 tensor 使用的硬件 block-64 类型，取值范围与 `quant.format` 相同。tensor 形状不兼容时底层工具会警告并回退到兼容类型。 |

该字段适用于以 RTN 完成最终量化的方法，即 RTN、AWQ 和 SmoothQuant；GPTQ 和
SpinQuant 会在配置校验阶段拒绝它。`output_tensor_type` 和
`token_embedding_type` 更适合覆盖对应的标准 tensor，`mixed_precision` 用于其他
需要按名称精细控制的权重。修改任一规则都会使最终量化缓存失效。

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

CLI 默认输出简短错误且不显示 Python traceback。需要查看完整底层命令时使用
`--verbose`。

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

在源码仓库根目录安装项目并准备 native 工具后，可以运行一个已修改路径的示例：

```bash
rx-lm-quant examples/config/llm_quant.json
```

runtime 镜像中的原始示例位于 `/opt/rx-lm-quant/examples/config/`。实际任务应把
修改后的配置保存在已挂载的 `/workspace` 中，并按照用户指南执行
`/workspace/config.json`。

命令退出码为 `0`，且目标 GGUF 和 `reports/manifest.json` 均存在时，量化成功。
示例路径是公开占位值，正式精度评估需要使用代表性校准数据。

| 文件 | 用途 |
| --- | --- |
| `llm_quant.json` | RTN |
| `llm_quant_gptq.json` | GPTQ |
| `llm_quant_awq.json` | AWQ |
| `llm_quant_smoothquant.json` | SmoothQuant |
| `llm_quant_spinquant.json` | SpinQuant R1 + GPTQ |
