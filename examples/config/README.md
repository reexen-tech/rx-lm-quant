# examples/config 配置说明

本目录 JSON 用于大模型量化（`rx-lm-quant` CLI）。

| 文件 | 用途 | 入口 |
| ---- | ---- | ---- |
| `llm_quant.json` | 大模型量化 | `rx-lm-quant <config.json>` |

未写出的字段使用默认值。路径一律填容器/运行环境内路径，不要填宿主机绝对路径（除非你在宿主机直接跑）。

---

## 1. 最小配置

```json
{
  "model": "/models/Qwen3-30B-A3B",
  "quant": "Q4_K_64"
}
```

`model` 填 HuggingFace 模型目录（含 `config.json`）。流水线自动 HF → FP16 GGUF → 量化，无需单独转换。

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
    { "pattern": ".*\\.attn_v\\.weight$", "type": "Q5_K_64" },
    { "pattern": ".*\\.ffn_down\\..*", "type": "Q5_K_64" }
  ],
  "hw_export": true
}
```

| 字段 | 必填 | 说明 |
| ---- | ---- | ---- |
| `model` | 是 | HF 模型目录，或已有 FP16 GGUF 文件路径 |
| `quant` | 是 | 主量化类型，如 `Q4_K_64`、`Q4_0_64`、`Q4_0` |
| `output` | 否 | 输出目录；默认 `./runs/<model_stem>-<quant>/` |
| `calib.dataset` | 否 | 校准文本；有则跑 imatrix，无则跳过 |
| `calib.chunks` | 否 | imatrix 采样块数；默认 `100` |
| `eval.dataset` | 否 | PPL 数据集；有则评估，无则跳过 |
| `eval.context` | 否 | PPL 上下文长度；默认 `512` |
| `eval.chunks` | 否 | PPL 采样块数；默认 `8` |
| `mixed_precision` | 否 | `[{pattern, type}, ...]`，按 tensor 名正则覆盖量化类型 |
| `hw_export` | 否 | `true` 导出硬件 tiled GGUF；也可为对象（见高级） |

## 3. 默认值（无需配置）

| 项 | 默认 |
| -- | ---- |
| 二进制路径 | `$RX_LM_QUANT_HOME/bin` |
| HF → GGUF | 自动，中间 FP16 GGUF 写入 `output` |
| 量化输出名 | `<model_stem>-<quant>.gguf` |
| GPU 层数 | 全部 offload |
| `flash_attn` | `true` |
| `n_threads` | CPU 核数 |
| manifest / report | 始终生成 |

## 4. 高级字段

```json
{
  "calib": { "reuse_imatrix": "/path/to/imatrix.gguf" },
  "eval": { "cache_type_k": "q4_0", "cache_type_v": "q4_0" },
  "hw_export": { "patterns": ["blk\\..*\\.(attn_q|attn_k|attn_v|attn_output|ffn_.*)\\.weight"] },
  "advanced": {
    "output_tensor_type": "Q6_K",
    "token_embedding_type": "Q6_K",
    "prune_layers": [0, 1],
    "override_kv": []
  }
}
```

| 字段 | 说明 |
| ---- | ---- |
| `calib.reuse_imatrix` | 复用已有 imatrix，跳过重新校准 |
| `eval.cache_type_k` / `eval.cache_type_v` | KV cache 量化类型（小写，如 `q4_0`） |
| `hw_export.patterns` | 硬件导出 tensor 名匹配；默认 attn/ffn GEMM |
| `advanced.output_tensor_type` | 输出 tensor 单独量化类型 |
| `advanced.token_embedding_type` | embedding 层量化类型 |
| `advanced.prune_layers` | 剪枝层列表 |
| `advanced.override_kv` | 覆盖模型 KV 元数据 |

## 5. 运行

```bash
rx-lm-quant examples/config/llm_quant.json
rx-lm-quant --dry-run examples/config/llm_quant.json
```

## 6. 支持的量化类型（`quant`）

推荐使用 REEX block-64 类型（`*_64` / `*_64S`），全部 block=64：

| 类型 | 位宽 | 对称性 | 说明 |
|------|------|--------|------|
| `Q4_0_64` | 4 | 对称 | Legacy，每 64 一个 fp16 scale |
| `Q5_0_64` | 5 | 对称 | Legacy |
| `Q8_0_64` | 8 | 对称 | Legacy |
| `Q8_1_64` | 8 | 对称 | Legacy，另存 fp16 和 `s` |
| `Q4_1_64` | 4 | 非对称 | Legacy，带 fp16 `m` |
| `Q5_1_64` | 5 | 非对称 | Legacy，带 fp16 `m` |
| `Q2_K_64` | 2 | 非对称 | K-quant，带 `dmin` |
| `Q3_K_64` | 3 | 对称 | K-quant |
| `Q4_K_64` | 4 | 非对称 | K-quant，常用 |
| `Q5_K_64` | 5 | 非对称 | K-quant |
| `Q6_K_64` | 6 | 对称 | K-quant，常用于 output/embedding |
| `Q2_K_64S` | 2 | 对称 | K-quant 对称变体 |
| `Q4_K_64S` | 4 | 对称 | K-quant 对称变体 |
| `Q5_K_64S` | 5 | 对称 | K-quant 对称变体 |

也支持标准 ggml 类型，例如：`Q4_0`、`Q4_1`、`Q5_0`、`Q5_1`、`Q8_0`、`Q2_K`–`Q6_K`（含 `_S`/`_M`/`_L`）、`IQ*`、`F16`、`BF16`、`F32`。
