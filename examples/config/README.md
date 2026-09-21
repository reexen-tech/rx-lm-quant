# examples/config 配置说明

本目录 JSON 用于大模型量化（`rx-lm-quant` CLI）。

| 文件 | 用途 | 入口 |
| ---- | ---- | ---- |
| `llm_quant.json` | RTN 大模型量化 | `rx-lm-quant <config.json>` |
| `llm_quant_gptq.json` | GPTQ packed Q64 | `rx-lm-quant <config.json>` |
| `llm_quant_awq.json` | AWQ 预处理 + RTN | `rx-lm-quant <config.json>` |
| `llm_quant_smoothquant.json` | SmoothQuant 预处理 + RTN | `rx-lm-quant <config.json>` |
| `llm_quant_spinquant.json` | 安全 SpinQuant R1 + GPTQ | `rx-lm-quant <config.json>` |

未写出的字段使用默认值。路径一律填容器/运行环境内路径，不要填宿主机绝对路径（除非你在宿主机直接跑）。

---

## 1. 最小配置

```json
{
  "model": "/models/Qwen3-30B-A3B",
  "quant": "Q4_0_64"
}
```

`model` 填 HuggingFace 模型目录（含 `config.json`）。流水线默认将全部 tensor
转换为 BF16 GGUF，再执行量化，无需单独转换。

## 2. 常用可选字段

```json
{
  "model": "/models/Qwen3-30B-A3B",
  "quant": "Q4_0_64",
  "output": "/workspace/runs/my_experiment",
  "calib": {
    "dataset": "/datasets/wiki.train.raw",
    "chunks": 100
  },
  "eval": {
    "dataset": "/datasets/evaluation.txt",
    "context": 512,
    "chunks": 8
  },
  "mixed_precision": [
    { "pattern": ".*\\.attn_v\\.weight$", "type": "Q5_0_64" },
    { "pattern": ".*\\.ffn_down\\..*", "type": "Q5_0_64" }
  ]
}
```

| 字段 | 必填 | 说明 |
| ---- | ---- | ---- |
| `model` | 是 | HF 模型目录，或已有未量化 GGUF 文件路径 |
| `quant` | 是 | 硬件 block-64 量化类型，如 `Q4_0_64`、`Q5_0_64` |
| `output` | 否 | 输出目录；RTN 默认 `./runs/<model>-<format>/`，其他方法默认包含 method 名 |
| `calib.dataset` | 否 | 校准文本；有则跑 imatrix，无则跳过 |
| `calib.chunks` | 否 | imatrix 采样块数；默认 `100` |
| `eval.dataset` | 否 | PPL 数据集；有则评估，无则跳过 |
| `eval.context` | 否 | PPL 上下文长度；默认 `512` |
| `eval.chunks` | 否 | PPL 采样块数；默认 `8` |
| `mixed_precision` | 否 | `[{pattern, type}, ...]`，按 tensor 名正则覆盖量化类型 |

### 量化方法

字符串形式的 `quant` 使用默认 RTN。GPTQ、AWQ、SmoothQuant 和 SpinQuant 使用
对象形式，且校准数据必须是本地 JSONL：

```json
{
  "model": "/models/Qwen3.5-35B-A3B",
  "quant": {
    "method": "gptq",
    "format": "Q4_0_64",
    "calibration": {
      "dataset": "/datasets/calibration.jsonl",
      "samples": 128,
      "sequence_length": 512
    },
    "scale_dtype": "bf16",
    "expert_hessian_weighting": "route_squared",
    "resume": true
  },
  "output": "/workspace/runs/gptq-q4-0-64"
}
```

| 方法 | 格式 | 流程 |
| ---- | ---- | ---- |
| `rtn` | 全部六种硬件 block-64 类型 | 浮点 GGUF → `llama-quantize --pure` |
| `gptq` | `Q4_0_64`、`Q4_1_64`、`Q8_0_64` | packed sidecar → converter 直出并验证 |
| `awq` | `Q4_0_64`、`Q4_1_64` | AWQ 浮点 staging → RTN |
| `smoothquant` | 全部六种硬件 block-64 类型 | SmoothQuant 浮点 staging → RTN |
| `spinquant` | `Q4_0_64`、`Q4_1_64`、`Q8_0_64` | R1（禁用 R2/R4）→ GPTQ → converter 直出 |

AWQ 可配置 `dtype`、`calibration_batch_size` 和 `scale_max_sequences`；
SmoothQuant 可配置 `dtype`、`alpha` 和 `calibration_mode`；SpinQuant 可配置
`seed`。所有方法都支持 `device`；GPTQ/SpinQuant 支持 layer resume，SmoothQuant
支持 activation cache resume。AWQ/SmoothQuant 还可使用顶层 `calib` 在 staging
之后生成 imatrix。方法配置和校准数据会进入缓存签名。

## 3. 默认值（无需配置）

| 项 | 默认 |
| -- | ---- |
| 二进制路径 | `$RX_LM_QUANT_HOME/bin` |
| HF → GGUF | 自动，中间 BF16 GGUF 写入 `output` |
| 量化输出名 | `<model_stem>-<quant>.gguf` |
| GPU 层数 | 全部 offload |
| `flash_attn` | `true` |
| `n_threads` | CPU 核数 |
| manifest / report | 始终生成 |

## 4. 高级字段

```json
{
  "calib": { "reuse_imatrix": "/path/to/imatrix.gguf" },
  "advanced": {
    "intermediate_gguf_type": "bf16",
    "output_tensor_type": "Q8_0_64",
    "token_embedding_type": "Q8_0_64",
    "prune_layers": [0, 1],
    "override_kv": []
  }
}
```

| 字段 | 说明 |
| ---- | ---- |
| `calib.reuse_imatrix` | 复用已有 imatrix，跳过重新校准 |
| `advanced.intermediate_gguf_type` | 中间 GGUF 浮点精度：`bf16`（默认）、`f16`/`fp16` 或 `f32`/`fp32` |
| `advanced.output_tensor_type` | 输出 tensor 单独量化类型 |
| `advanced.token_embedding_type` | embedding 层量化类型 |
| `advanced.prune_layers` | 剪枝层列表 |
| `advanced.override_kv` | 覆盖模型 KV 元数据 |

## 5. 运行

```bash
rx-lm-quant examples/config/llm_quant.json
rx-lm-quant --dry-run examples/config/llm_quant.json
```

## 6. 产物复用

转换、imatrix 和量化产物会写入同名 `.rx-cache.json` sidecar。再次运行时，只有
产品版本、源码 revision、输入模型、校准数据、相关配置和工具二进制均一致才会
复用。更换 `eval.dataset`、PPL context 或 chunks 不会使量化缓存失效，只重新执行
评估；更换 `calib.dataset` 会重新生成 imatrix 并重新量化。

强制忽略缓存并重新生成全部阶段：

```bash
rx-lm-quant --force examples/config/llm_quant.json
```

产物存在但 sidecar 缺失或不匹配时不会直接复用。

## 7. 支持的硬件量化类型（`quant`）

推荐使用以下 REEX block-64 类型，全部 block=64：

| 类型 | 位宽 | 对称性 | 说明 |
|------|------|--------|------|
| `Q4_0_64` | 4 | 对称 | 每 64 个权重使用一个 bf16 scale |
| `Q5_0_64` | 5 | 对称 | 每 64 个权重使用一个 bf16 scale |
| `Q8_0_64` | 8 | 对称 | 每 64 个权重使用一个 bf16 scale |
| `Q8_1_64` | 8 | 对称 | 额外保存 bf16 `s` |
| `Q4_1_64` | 4 | 非对称 | 带 bf16 `m` |
| `Q5_1_64` | 5 | 非对称 | 带 bf16 `m` |
