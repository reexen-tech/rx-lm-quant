# Qwen3.5-35B-A3B：HF → GGUF 全量 BF16 分阶段实验

基线文档：[Qwen3.5-35B-A3B-HF转BF16_GGUF默认各层精度.md](Qwen3.5-35B-A3B-HF转BF16_GGUF默认各层精度.md)

## 目标

默认 `--outtype bf16` 只写出 **432 BF16 + 301 F32**。本实验要把剩余 301 个也写成 BF16，分阶段确认：

1. 转换脚本改完能不能导出。
2. 推理端会不会断言/abort。
3. 相对当前默认 BF16 GGUF，PPL / 生成质量差在哪一类张量上。

对照输入：

```text
/mnt/data2/models/Qwen3.5-35B-A3B/
/mnt/data2/models/Qwen3.5-35B-A3B/GGUF/Qwen3.5-35B-A3B-bf16.gguf
```

## 为什么必须分阶段

剩余 301 个不是同一种算子。一次全转会在第一层 `attn_norm` 的 `ggml_mul` 上挂掉。

| 类 | 张量 | 数量 | 图上的 op | 只改转换脚本 |
|---|---|---:|---|---|
| A | `ffn_gate_inp` / `ffn_gate_inp_shexp` | 80 | `MUL_MAT` | 能跑 |
| B | `ssm_conv1d` | 30 | `SSM_CONV` | 能跑（图里已 `cast` 到 F32） |
| C | norm / `ssm_a` / `ssm_dt.bias` | 191 | `MUL` / `ADD` | **不能跑** |

CUDA `ADD`/`MUL` 的 `supports_op` 不接受 BF16；`binbcast` 没有 `F32 × BF16`。CPU `binary-ops.cpp` 同样没有 `src0=F32, src1=BF16`。不是隐式 BF16 计算，也不是隐式升 FP32，是类型组合直接失败。

## 转换侧改点（各阶段共用）

`rx-lm-quant/llama.cpp/conversion/base.py`（若用 `rx-lm-quant` 则对应 `convert_hf_to_gguf.py`）三处强制 F32：

1. `n_dims <= 1` 或 `*_norm.weight`
2. 白名单：`FFN_GATE_INP` / `FFN_GATE_INP_SHEXP` / `SSM_CONV1D`
3. 名称不以 `.weight` 结尾（拦住 `ssm_dt.bias`、`ssm_a`）

每阶段只放开对应规则，不要一次删光。产品开关 `--reex-outtype-all` 一次跳过全部三条；下面分阶段是历史路径。

## 阶段 A：只转 MoE 路由器

- **转换**：允许 `FFN_GATE_INP`、`FFN_GATE_INP_SHEXP` 走 BF16。
- **推理**：不改。`mul_mat` 输出仍是 F32，softmax / top-k 仍是 F32。
- **实际计算**：路由 GEMM 与现有大矩阵相同（decode：权重提成 FP32 再 FMA；prefill：`bf16×bf16→f32`）。**不是**全程 BF16 路由。
- **能量到的差**：路由 logits 的混合精度误差。这是相对基线最可能看得出的数值差。
- **通过**：能加载、能 decode/prefill；张量统计为 512 BF16 + 221 F32。
- **命令**：

```bash
python convert_hf_to_gguf.py /mnt/data2/models/Qwen3.5-35B-A3B \
  --outtype bf16 --reex-bf16-gate-inp --no-nextn \
  --outfile /mnt/data2/models/Qwen3.5-35B-A3B/GGUF/Qwen3.5-35B-A3B-bf16-gate.gguf
```

`--no-nextn` 与基线 733 tensors 对齐（不含 MTP `blk.40`）。当时用的 `--reex-bf16-gate-inp` 已删除，由 `--reex-outtype-all` 取代。

## 评测口径

相对 **当前默认 BF16 GGUF**，同一套数据与命令。

数据：

```text
Wiki：/mnt/data2/datasets/model_evaluation/wikitext/wikitext-103-v1/test-00000-of-00001.raw
CCI2：/mnt/data2/datasets/model_evaluation/CCI2-Data/data/cci2-00000-of-00178.ppl32x4096.raw
```

命令分两套，**数字不能混列**：

1. **Prefill 门禁**（与 [MERGE_QUALITY.md](MERGE_QUALITY.md) 产品门禁一致）：整段大 batch，计分也走 prefill kernel。

```text
llama-perplexity -ngl 99 -c 4096 --chunks 32 -b 2048 -ub 512 -t 8
```

2. **Serving 对照**（对齐线上「先 prefill 写 KV、再逐步 decode」）：`--reex-ppl-prefill-decode` 默认关；打开后计分窗与官方后半相同（`n_ctx/2-1`，`-c 4096` 即 2047）。logits 魔数 `RPDLOG01`，不能复用 prefill 的 `_logits_` cache，也不能复用旧的 `pd128` dump。

```text
llama-perplexity --reex-ppl-prefill-decode \
    -ngl 99 -c 4096 --chunks 32 -b 2048 -ub 512 -t 8
```

2026-08-20 阶段 A 另有一张当时 `--reex-ppl-decode-tokens 128` 的表（该开关已删），只能当历史对照。

- 本列 PPL：`Final estimate: PPL = X +/- Y`（不要 `--kl-divergence`）。基线 BF16 也用**同一二进制、同一套开关**再跑一遍。
- KL：基线先 `--kl-divergence-base OUT` 写出 logits；阶段 A 再 `--kl-divergence --kl-divergence-base OUT`。Serving 必须用本套开关打出的 `RPDLOG01`。
- 表顺序：WikiText-103 → CCI2 → 两数据集算术平均。

| 产物 | 相对基线多出来的变化 |
|---|---|
| A | 路由器 GEMM 混合精度 |
| A+B | 再加 conv 权重 round-trip |
| A+B+C1 | 再加 norm/bias/`ssm_a` round-trip |
| C2 | 与 C1 应接近，主要验通路 |

每阶段保存独立 GGUF 和转换日志，文件名带阶段号，避免覆盖基线 `Qwen3.5-35B-A3B-bf16.gguf`。

## 阶段 A 实测（2026-08-20）

转换：`rx-lm-quant` `convert_hf_to_gguf.py --outtype bf16 --reex-bf16-gate-inp --no-nextn`。733 tensors = **512 BF16 + 221 F32**；80 个 `ffn_gate_inp*` 全是 BF16。无 `blk.40`。

评测：`rx-lm-quant/llama.cpp/build_cuda/bin/llama-perplexity`（`GGML_CUDA=ON`，`GGML_USE_REEX_Q64=ON`，LUT 关）。`CUDA_VISIBLE_DEVICES=0,1,2,4`。命令与上表相同。基线与阶段 A 同一二进制。

产物：

- 基线：`/mnt/data2/models/Qwen3.5-35B-A3B/GGUF/Qwen3.5-35B-A3B-bf16.gguf`
- 阶段 A：`/mnt/data2/models/Qwen3.5-35B-A3B/GGUF/Qwen3.5-35B-A3B-bf16-gate.gguf`
- 基线 logits：`GGUF/eval/wikitext-103-v1/bf16-c4096-chunks32.logits`、`GGUF/eval/cci2-00000-of-00178/bf16-c4096-chunks32.logits`（未覆盖 F16 cache）
- 日志：`GGUF/eval/logs-bf16-gate-A/`

PPL 列为 `Final estimate`。KL 相对本轮 BF16 logits。ΔPPL% 相对本列基线 Final estimate。

| 配置 | 指标 | Wiki | CCI2 | 平均 |
|---|---|---:|---:|---:|
| 基线 BF16 | PPL | 6.1014 | 10.9090 | 8.5052 |
| 阶段 A 路由器 BF16 | PPL | 6.1024 | 10.9055 | 8.5040 |
| 阶段 A | ΔPPL | +0.0010 | −0.0035 | −0.0012 |
| 阶段 A | ΔPPL% | +0.02% | −0.03% | −0.01% |
| 阶段 A | Mean KLD | 0.0067 | 0.0037 | 0.0052 |
| 阶段 A | Same top-p | 98.3% | 98.1% | 98.2% |

Mean KLD 平均 0.0052，合入门禁 ≤0.01 为 **A**。PPL 与基线差在 uncertainty（wiki ±0.058、CCI2 ±0.122）以内。阶段 A 通过。

### Serving 对照（prefill 2048 + decode 128）

与上表 **不是同一口径**：每个 chunk 只对后半开头 128 个 decode 步计分（32×128 = 4096 token），走 `n_tokens=1` kernel，不是 2048 列 GEMM。PPL 绝对值会和 6.10 / 10.91 差一截，只能本表内比。

命令：上节 Serving 对照。`CUDA_VISIBLE_DEVICES=0,1,2,4`。同一二进制。`--reex-ppl-decode-tokens 128`。

产物：

- 基线 logits：`GGUF/eval/wikitext-103-v1/bf16-c4096-chunks32-pd128.logits`、`GGUF/eval/cci2-00000-of-00178/bf16-c4096-chunks32-pd128.logits`
- 日志：`GGUF/eval/logs-bf16-gate-A-prefill-decode/`

| 配置 | 指标 | Wiki | CCI2 | 平均 |
|---|---|---:|---:|---:|
| 基线 BF16 | PPL | 5.7473 | 13.2765 | 9.5119 |
| 阶段 A 路由器 BF16 | PPL | 5.7582 | 13.2565 | 9.5074 |
| 阶段 A | ΔPPL | +0.0109 | −0.0200 | −0.0045 |
| 阶段 A | ΔPPL% | +0.19% | −0.15% | −0.05% |
| 阶段 A | Mean KLD | 0.0035 | 0.0025 | 0.0030 |
| 阶段 A | Same top-p | 98.4% | 98.3% | 98.4% |

Mean KLD 平均 0.0030，仍是合入门禁 **A**。Wiki ΔPPL +0.0109 在 uncertainty（±0.218）以内；CCI2 阶段 A 略好于基线。decode 路径上阶段 A 相对基线也不比 prefill 门禁更差。

### Serving 对照（prefill 2048 + decode 2047，2026-08-24）

当前开关：每个 chunk 对官方后半 **2047** 步全程 `n_tokens=1` decode 计分（32×2047 = 65504 token）。与上两表都不是同一口径：和 prefill 门禁 token 集合相同、kernel 不同；和 128 表 kernel 相同、计分长度不同。只能本表内比。

命令：上节 Serving 对照（无 `--reex-ppl-decode-tokens`）。`CUDA_VISIBLE_DEVICES=0,1,2,4`。同一二进制（`build_cuda`，`GGML_CUDA=ON`，`GGML_USE_REEX_Q64=ON`，LUT 关）。

产物：

- 基线 logits：`GGUF/eval/wikitext-103-v1/bf16-c4096-chunks32-pd2047.logits`、`GGUF/eval/cci2-00000-of-00178/bf16-c4096-chunks32-pd2047.logits`
- 日志：`GGUF/eval/logs-bf16-gate-A-prefill-decode-2047/`

| 配置 | 指标 | Wiki | CCI2 | 平均 |
|---|---|---:|---:|---:|
| 基线 BF16 | PPL | 6.0963 | 10.9118 | 8.5041 |
| 阶段 A 路由器 BF16 | PPL | 6.1072 | 10.9063 | 8.5068 |
| 阶段 A | ΔPPL | +0.0109 | −0.0055 | +0.0027 |
| 阶段 A | ΔPPL% | +0.18% | −0.05% | +0.03% |
| 阶段 A | Mean KLD | 0.0052 | 0.0023 | 0.0038 |
| 阶段 A | Same top-p | 98.5% | 98.5% | 98.5% |

Mean KLD 平均 0.0038，仍是合入门禁 **A**。Wiki ΔPPL +0.0109 在 uncertainty（±0.058）以内；CCI2 阶段 A 略好于基线。全程 decode 后半相对基线也不比 prefill 门禁或 128 短窗更差。

## 孤立实验：路由 BF16 存储 × decode mmvf FMA（2026-08-25）

三行相对**同一份默认 BF16 GGUF**（路由 F32 存储）。Serving 口径（prefill 2048 + decode 2047）。当时 CMake 名是 `GGML_REEX_BF16_MMVF`，现已改名为 `GGML_REEX_BF16_FMA`（同一套算术）。decode 路径作用在**所有** BF16 的 mmvf 上，不是只打路由：默认 GGUF 里路由是 F32，开开关也进不了 BF16 FMA。

| 行 | GGUF | 路由存储 | decode mmvf | 开关 |
|---|---|---|---|---|
| 基线 | `Qwen3.5-35B-A3B-bf16.gguf` | F32 | 权重升 FP32 再 `FFMA.FTZ` | 关 |
| 路由改 BF16 存储 | `Qwen3.5-35B-A3B-bf16-gate.gguf` | BF16 | 仍升 FP32 再 `FFMA.FTZ` | 关 |
| 路由 BF16 存储 + BF16 算 | 同上 gate | BF16 | `HFMA2.BF16_V2` | 开 |

第三行开开关时，路由和其它已经是 BF16 的大矩阵 decode 都会改成 BF16 FMA。前两行数字来自 2026-08-24 Serving 2047（本轮默认 GGUF + 开关关的 PPL 与那列基线逐格相同，故复用）。第三行：`bf16-gate.gguf` + 当时的 `GGML_REEX_BF16_MMVF=ON`，KL 相对同一份 `pd2047` 基线 logits。日志：`GGUF/eval/logs-bf16-mmvf-fma/`（`driver-gate-on.log`）。

PPL 列为 `Final estimate`。KL / ΔPPL% 相对基线（默认 GGUF、开关关）。不要和 prefill 门禁混列。

| 配置 | 指标 | Wiki | CCI2 | 平均 |
|---|---|---:|---:|---:|
| 基线：默认 BF16，路由 F32 存储 | PPL | 6.0963 | 10.9118 | 8.5041 |
| 路由改 BF16 存储，decode 仍升 FP32 | PPL | 6.1072 | 10.9063 | 8.5068 |
| 路由改 BF16 存储，decode 仍升 FP32 | ΔPPL | +0.0109 | −0.0055 | +0.0027 |
| 路由改 BF16 存储，decode 仍升 FP32 | ΔPPL% | +0.18% | −0.05% | +0.03% |
| 路由改 BF16 存储，decode 仍升 FP32 | Mean KLD | 0.0052 | 0.0023 | 0.0038 |
| 路由改 BF16 存储，decode 仍升 FP32 | Same top-p | 98.5% | 98.5% | 98.5% |
| 路由 BF16 存储 + decode BF16 FMA | PPL | 6.1116 | 10.9225 | 8.5171 |
| 路由 BF16 存储 + decode BF16 FMA | ΔPPL | +0.0153 | +0.0107 | +0.0130 |
| 路由 BF16 存储 + decode BF16 FMA | ΔPPL% | +0.25% | +0.10% | +0.15% |
| 路由 BF16 存储 + decode BF16 FMA | Mean KLD | 0.0084 | 0.0054 | 0.0069 |
| 路由 BF16 存储 + decode BF16 FMA | Same top-p | 98.0% | 97.8% | 97.9% |

第三行 Mean KLD 平均 0.0069，合入门禁 ≤0.01 为 **A**。Wiki ΔPPL +0.0153、CCI2 +0.0107 都在 uncertainty（wiki ±0.059、CCI2 ±0.122）以内。相对「只改路由存储」（KLD 0.0038），再打开 BF16 FMA 大约再叠一层（0.0069），和「默认 GGUF + 只开开关、打不到路由」（KLD 0.0052）同量级：多出来的主要是 QKV / 共享专家 / lm_head 那些 BF16 mmvf，不是 routed 专家（仍走 mmf）。

附：2026-08-25 还跑过「默认 GGUF + 只开开关」（路由仍 F32）。那一列测的是其它 BF16 大矩阵的 decode FMA，**打不到路由**，不是本表主列。PPL 6.1028 / 10.9207，相对默认 Mean KLD 平均 0.0052。日志同一目录。

### Serving：当前 2D+3D FMA + all GGUF（2026-08-26）

08-25 那行只有 decode mmvf，3D 专家仍 mmf，也没有 all GGUF。本小节用当前库 `4c7312ae`（2D mmvf + 3D `mul_mat_id`）补 Serving。对照仍是 `*-pd2047.logits`。日志：`GGUF/eval/logs-bf16-fma-mmid-serving/`。FMA 关的 all 行用 OFF 库 `9c24462a`，跑完已把 ON 库拷回。

| 配置 | 指标 | Wiki | CCI2 | 平均 |
|---|---|---:|---:|---:|
| 路由 BF16 存储 + decode 2D/3D FMA | PPL | 6.1042 | 10.8954 | 8.4998 |
| 路由 BF16 存储 + decode 2D/3D FMA | Mean KLD | 0.0094 | 0.0055 | 0.0075 |
| 路由 BF16 存储 + decode 2D/3D FMA | Same top-p | 97.9% | 97.6% | 97.8% |
| 全量 BF16 存储 C1，FMA 关 | PPL | 6.0989 | 10.9008 | 8.4999 |
| 全量 BF16 存储 C1，FMA 关 | Mean KLD | 0.0075 | 0.0045 | 0.0060 |
| 全量 BF16 存储 C1，FMA 关 | Same top-p | 98.2% | 98.0% | 98.1% |
| 全量 BF16 + decode 2D/3D FMA | PPL | 6.1019 | 10.9056 | 8.5038 |
| 全量 BF16 + decode 2D/3D FMA | Mean KLD | 0.0091 | 0.0059 | 0.0075 |
| 全量 BF16 + decode 2D/3D FMA | Same top-p | 97.9% | 97.6% | 97.8% |

三行平均 KLD 均 ≤0.01，合入门禁 **A**。相对 08-25 仅 mmvf（gate 平均 0.0069），叠上 3D 后 gate 平均 0.0075。Serving 最满（all + 2D/3D）平均 0.0075，低于 Prefill 同配置的 0.0094。

## 孤立实验：路由 prefill 全程 BF16 FMA（2026-08-26）

decode 已有 `HFMA2.BF16_V2`。prefill 官方仍是 cuBLAS / mmf 的 `bf16×bf16→f32`。本实验在同一开关 `GGML_REEX_BF16_FMA` 下，用 SIMT GEMM 只拦 2D 且 `ne01<=256` 的瘦矩阵（本模型即 `ffn_gate_inp`；`ffn_gate_inp_shexp` 是 1D 也会进这条）。大矩阵继续走 FP32-acc 快路径。`mul_mat` 输出仍是 F32。

口径：**Prefill 门禁**（不要 `--reex-ppl-prefill-decode`）。不要和上一节 Serving 表混列。对照是**本轮同一二进制**的默认 BF16 GGUF（路由 F32）；QOQ 合入后基线 PPL 与 2026-08-20 那列差一点点，不要和那列混减。

| 行 | GGUF | 路由存储 | 路由 prefill | 开关 |
|---|---|---|---|---|
| 基线 | `Qwen3.5-35B-A3B-bf16.gguf` | F32 | F32 mmvf / GEMM | 关 |
| 路由改 BF16 存储 | `Qwen3.5-35B-A3B-bf16-gate.gguf` | BF16 | cuBLAS `CUBLAS_COMPUTE_32F` | 关 |
| 路由 BF16 存储 + 全程 BF16 算 | 同上 gate | BF16 | SIMT `HFMA2.BF16_V2` | 开 |

评测：`rx-lm-quant/llama.cpp/build_cuda/bin/llama-perplexity`（`GGML_CUDA=ON`，`GGML_USE_REEX_Q64=ON`，LUT 关）。`CUDA_VISIBLE_DEVICES=0,1,2,4`。命令与上表 Prefill 门禁相同。KL 相对本轮默认 GGUF logits（`*-fma-prefill.logits`，未覆盖 2026-08-20 那份）。

产物：

- 基线 logits：`GGUF/eval/wikitext-103-v1/bf16-c4096-chunks32-fma-prefill.logits`、`GGUF/eval/cci2-00000-of-00178/bf16-c4096-chunks32-fma-prefill.logits`
- 日志：`GGUF/eval/logs-bf16-fma-prefill/`
- 库：`libs-off` md5 `9c24462a`，`libs-on` md5 `ab7c9a82`

PPL 列为 `Final estimate`。KL / ΔPPL% 相对本轮基线。

| 配置 | 指标 | Wiki | CCI2 | 平均 |
|---|---|---:|---:|---:|
| 基线：默认 BF16，路由 F32 存储 | PPL | 6.1032 | 10.8987 | 8.5010 |
| 路由改 BF16 存储，prefill 仍 FP32 acc | PPL | 6.1037 | 10.9102 | 8.5070 |
| 路由改 BF16 存储，prefill 仍 FP32 acc | ΔPPL | +0.0005 | +0.0115 | +0.0060 |
| 路由改 BF16 存储，prefill 仍 FP32 acc | ΔPPL% | +0.01% | +0.11% | +0.06% |
| 路由改 BF16 存储，prefill 仍 FP32 acc | Mean KLD | 0.0063 | 0.0038 | 0.0051 |
| 路由改 BF16 存储，prefill 仍 FP32 acc | Same top-p | 98.3% | 98.0% | 98.2% |
| 路由 BF16 存储 + prefill BF16 FMA | PPL | 6.1038 | 10.9029 | 8.5034 |
| 路由 BF16 存储 + prefill BF16 FMA | ΔPPL | +0.0006 | +0.0042 | +0.0024 |
| 路由 BF16 存储 + prefill BF16 FMA | ΔPPL% | +0.01% | +0.04% | +0.02% |
| 路由 BF16 存储 + prefill BF16 FMA | Mean KLD | 0.0094 | 0.0062 | 0.0078 |
| 路由 BF16 存储 + prefill BF16 FMA | Same top-p | 97.7% | 97.4% | 97.5% |

第三行 Mean KLD 平均 0.0078，合入门禁 ≤0.01 为 **A**。Wiki / CCI2 ΔPPL 都在 uncertainty（wiki ±0.058、CCI2 ±0.122）以内。相对「只改路由存储」（KLD 0.0051），打开 BF16 FMA 大约再叠一层（0.0078），主要来自路由（以及 `ne01=1` 的 shexp）K 维每步 round 到 BF16，不是 QKV / 大 FFN（仍走 cuBLAS / mmf）。

### 铺开到全部 2D BF16 `mul_mat`（同日稍后）

去掉 `ne01<=256`。prefill 所有 2D BF16（QKV / 共享专家 / lm_head / 路由）都走 SIMT FMA。3D routed 专家仍是 mmf / cuBLAS。基线与「只改存储」两行复用上一张表（OFF 库未改）。只重跑开关开。KL 仍相对同一份 `*-fma-prefill.logits`。

日志：`GGUF/eval/logs-bf16-fma-prefill-all2d/`。ON 库 md5 `838c9d77`（不要覆盖瘦路由那份 `ab7c9a82`）。PPL 约 4.5–5.2 s/pass，没有因为 lm_head 走 SIMT 而把 32×4096 拉成不可用。

| 配置 | 指标 | Wiki | CCI2 | 平均 |
|---|---|---:|---:|---:|
| 路由 BF16 存储 + 全部 2D prefill BF16 FMA | PPL | 6.1135 | 10.9169 | 8.5152 |
| 路由 BF16 存储 + 全部 2D prefill BF16 FMA | ΔPPL | +0.0103 | +0.0182 | +0.0142 |
| 路由 BF16 存储 + 全部 2D prefill BF16 FMA | ΔPPL% | +0.17% | +0.17% | +0.17% |
| 路由 BF16 存储 + 全部 2D prefill BF16 FMA | Mean KLD | 0.0102 | 0.0066 | 0.0084 |
| 路由 BF16 存储 + 全部 2D prefill BF16 FMA | Same top-p | 97.4% | 97.1% | 97.3% |

Mean KLD 平均 0.0084，合入门禁 ≤0.01 为 **A**。Wiki / CCI2 ΔPPL 都在 uncertainty（wiki ±0.058、CCI2 ±0.122）以内。相对只拦瘦路由（KLD 0.0078）再叠一层 QKV / 共享专家 / lm_head，Wiki 单集 KLD 0.0102 贴着 0.01，但门禁看两集平均。

附：同库、默认 GGUF、只开开关（路由仍 F32）。测的是非路由 2D FMA，打不到 `ffn_gate_inp`。

| 配置 | 指标 | Wiki | CCI2 | 平均 |
|---|---|---:|---:|---:|
| 默认 GGUF + 全部 2D prefill BF16 FMA | PPL | 6.1005 | 10.9332 | 8.5169 |
| 默认 GGUF + 全部 2D prefill BF16 FMA | ΔPPL | −0.0027 | +0.0345 | +0.0159 |
| 默认 GGUF + 全部 2D prefill BF16 FMA | ΔPPL% | −0.04% | +0.32% | +0.14% |
| 默认 GGUF + 全部 2D prefill BF16 FMA | Mean KLD | 0.0093 | 0.0058 | 0.0076 |
| 默认 GGUF + 全部 2D prefill BF16 FMA | Same top-p | 97.7% | 97.3% | 97.5% |

非路由 2D FMA 单独平均 0.0076，和瘦路由那行（0.0078）同量级；两路叠在一起是 0.0084，不是简单相加。

### 全量 BF16 GGUF + 全部 2D FMA（同日再后）

`Qwen3.5-35B-A3B-bf16-all.gguf`：`--outtype bf16 --reex-outtype-all --no-nextn`，**733 BF16 + 0 F32**。转换器不再把路由 / norm / SSM / bias 提成 F32。推理侧 norm / `ssm_*` / conv 仍是图上 `ggml_cast` 到 F32（C1），不是 BF16 累加。2D `mul_mat` 在开关开时走 SIMT FMA（与上一小节相同）。本小节评测时 3D routed 专家仍走 mmf / cuBLAS；3D FMA 见下一小节。

对照是**本轮**默认 GGUF logits（`*-fma-prefill.logits`）。不要和 2026-08-24 全量 C1 那列混减（当时基线 6.1014 / 10.9090，QOQ 合入前）。

日志：`GGUF/eval/logs-bf16-all-fma-all2d/`。OFF 库 `9c24462a`，ON 库 `838c9d77`。

| 配置 | 指标 | Wiki | CCI2 | 平均 |
|---|---|---:|---:|---:|
| 全量 BF16 存储，prefill 仍 FP32 acc | PPL | 6.0975 | 10.9013 | 8.4994 |
| 全量 BF16 存储，prefill 仍 FP32 acc | ΔPPL | −0.0057 | +0.0026 | −0.0016 |
| 全量 BF16 存储，prefill 仍 FP32 acc | ΔPPL% | −0.09% | +0.02% | −0.04% |
| 全量 BF16 存储，prefill 仍 FP32 acc | Mean KLD | 0.0082 | 0.0051 | 0.0066 |
| 全量 BF16 存储，prefill 仍 FP32 acc | Same top-p | 98.0% | 97.9% | 97.9% |
| 全量 BF16 存储 + 全部 2D prefill BF16 FMA | PPL | 6.1075 | 10.9125 | 8.5100 |
| 全量 BF16 存储 + 全部 2D prefill BF16 FMA | ΔPPL | +0.0043 | +0.0138 | +0.0090 |
| 全量 BF16 存储 + 全部 2D prefill BF16 FMA | ΔPPL% | +0.07% | +0.13% | +0.10% |
| 全量 BF16 存储 + 全部 2D prefill BF16 FMA | Mean KLD | 0.0108 | 0.0067 | 0.0088 |
| 全量 BF16 存储 + 全部 2D prefill BF16 FMA | Same top-p | 97.4% | 97.0% | 97.2% |

全量存储 C1（开关关）Mean KLD 平均 0.0066，和 2026-08-24 那次 0.0069 同档，合入门禁 **A**。叠全部 2D FMA 之后平均 0.0088，仍是 **A**。Wiki 单集 0.0108 略过 0.01，CCI2 0.0067 把平均拉回来。相对只改路由的 gate GGUF + 全部 2D FMA（0.0084），多出来的是剩下 221 个 norm / SSM / conv 的存储 round-trip，大约 +0.0004，不是新的敏感点。PPL Δ 都在 uncertainty（wiki ±0.058、CCI2 ±0.122）以内。

### 3D `mul_mat_id`（routed 专家）也走 BF16 FMA（同日再后）

NVIDIA 上 BF16 `mul_mat_id` 官方走 mmf（`tile_C` 是 `float`），decode 也不进 mmvf。同一开关下补了 SIMT kernel：一 warp 对应 `(row, expert slot, token)`，ids 在 device 上读，内层 FMA 与 2D 相同。

对照仍是本轮 `*-fma-prefill.logits`。日志：`GGUF/eval/logs-bf16-fma-mmid/`。ON 库 md5 `4c7312ae`（不要覆盖 2D-only 的 `838c9d77`）。PPL 约 7–10 s/pass。

默认 GGUF 里 routed 专家本来就是 BF16，这一行把 3D FMA 从 2D-only 里拆出来（路由仍 F32）。

| 配置 | 指标 | Wiki | CCI2 | 平均 |
|---|---|---:|---:|---:|
| 默认 GGUF + 2D/3D prefill BF16 FMA | PPL | 6.1036 | 10.8926 | 8.4981 |
| 默认 GGUF + 2D/3D prefill BF16 FMA | ΔPPL | +0.0004 | −0.0061 | −0.0029 |
| 默认 GGUF + 2D/3D prefill BF16 FMA | ΔPPL% | +0.01% | −0.06% | −0.03% |
| 默认 GGUF + 2D/3D prefill BF16 FMA | Mean KLD | 0.0083 | 0.0057 | 0.0070 |
| 默认 GGUF + 2D/3D prefill BF16 FMA | Same top-p | 97.7% | 97.3% | 97.5% |
| 全量 BF16 + 2D/3D prefill BF16 FMA | PPL | 6.0992 | 10.9347 | 8.5170 |
| 全量 BF16 + 2D/3D prefill BF16 FMA | ΔPPL | −0.0040 | +0.0360 | +0.0160 |
| 全量 BF16 + 2D/3D prefill BF16 FMA | ΔPPL% | −0.07% | +0.33% | +0.13% |
| 全量 BF16 + 2D/3D prefill BF16 FMA | Mean KLD | 0.0113 | 0.0075 | 0.0094 |
| 全量 BF16 + 2D/3D prefill BF16 FMA | Same top-p | 97.4% | 97.0% | 97.2% |

默认 GGUF 叠上 3D FMA 之后平均 KLD 0.0070，和只拦 2D（0.0076）同档，合入门禁 **A**。全量 BF16 再叠 3D 是 0.0094，仍是 **A**；相对只拦 2D 的全量行（0.0088）大约 +0.0006。Wiki 单集 0.0113 过了 0.01，门禁看两集平均。PPL Δ 都在 uncertainty（wiki ±0.058、CCI2 ±0.122）以内。routed 专家从 mmf 的 `bf16×bf16→f32` 换成 `HFMA2.BF16_V2`，不是新的敏感点。

同日补跑 **gate GGUF + 当前 2D/3D FMA**（原先缺这一行）。对照仍是 `*-fma-prefill.logits`。库 md5 `4c7312ae`。日志：`GGUF/eval/logs-bf16-fma-mmid-gate/`。

| 配置 | 指标 | Wiki | CCI2 | 平均 |
|---|---|---:|---:|---:|
| 路由 BF16 存储 + 2D/3D prefill BF16 FMA | PPL | 6.1098 | 10.9123 | 8.5111 |
| 路由 BF16 存储 + 2D/3D prefill BF16 FMA | ΔPPL | +0.0066 | +0.0136 | +0.0101 |
| 路由 BF16 存储 + 2D/3D prefill BF16 FMA | Mean KLD | 0.0109 | 0.0068 | 0.0088 |
| 路由 BF16 存储 + 2D/3D prefill BF16 FMA | Same top-p | 97.5% | 97.1% | 97.3% |

平均 KLD 0.0088，合入门禁 **A**。Wiki 单集 0.0109 过 0.01。落在「只改路由存储」（0.0051）和「全量 C1 + 2D/3D」（0.0094）之间：有路由 FMA 和 3D，没有剩余 221 个 norm/SSM 的 C1。

## 孤立实验：只把 HF 原生 F32 写成 BF16（2026-08-24）

阶段 A/B/C 会把 **241 个 HF-BF16 被强制 F32** 的张量和这 **60 个本来就是 F32** 的张量搅在一起。本表只动后者，用来回答：`ssm_a = -exp(A_log)` 和 `ssm_norm` 存成 BF16 之后，推理 logits 差大不大。

对照仍是当前默认 BF16 GGUF。**不**改路由器、`ssm_conv1d`、其它 norm / bias。

| 项 | 内容 |
|---|---|
| 张量 | 30×`blk.*.ssm_a` + 30×`blk.*.ssm_norm.weight` |
| HF 来源 | `linear_attn.A_log`、`linear_attn.norm.weight`，全是 `torch.float32` |
| GGUF 统计 | 基线 432 BF16 + 301 F32 → **492 BF16 + 241 F32** |
| 产物 | `GGUF/Qwen3.5-35B-A3B-bf16-native-f32.gguf`（未覆盖基线） |
| 做法 | 从基线 GGUF 拷贝，只把这 60 个 F32 按 llama.cpp 的 BF16 RNE 重写；其余张量逐字节复制 |
| 脚本 | `scripts/reex/gguf_store_native_f32_as_bf16.py` |
| 推理 | `qwen35moe.cpp` 在 `ssm_a` / `ssm_norm` 使用处 `ggml_cast(..., F32)`。计算仍是 F32，测的是**存储 round-trip**，不是 C2 的 BF16 kernel |
| 评测 | 只跑 **prefill 门禁**。Serving 本轮不做，避免和存储误差混进 kernel 差 |

存储 round-trip（F32 → BF16 → F32，与写出 GGUF 同一套量化）：

| 张量 | 元素 | 值域 | max abs | max rel | 有变化的元素 |
|---|---:|---|---:|---:|---:|
| `ssm_a` | 960 | [−105.24, −0.0186] | 0.241 | 0.37% | 960 / 960 |
| `ssm_norm` | 3840 | [0.289, 1.295] | 0.00391 | 0.39% | 3303 / 3840 |

`ssm_a` 每个值都变了，是因为转换器已经把 `A_log` 折成 `-exp(A_log)`，这个值不在 BF16 网格上。`A_log` 本身若直接存 BF16 误差是 0；本实验测的是**已经折好的** `ssm_a`。

评测：`rx-lm-quant/llama.cpp/build_cuda/bin/llama-perplexity`（`GGML_CUDA=ON`，`GGML_USE_REEX_Q64=ON`，LUT 关）。`CUDA_VISIBLE_DEVICES=0,1,2,4`。命令与上表 Prefill 门禁相同。KL 复用阶段 A 的基线 logits（未重写）。

产物：

- GGUF：`/mnt/data2/models/Qwen3.5-35B-A3B/GGUF/Qwen3.5-35B-A3B-bf16-native-f32.gguf`
- 基线 logits：`GGUF/eval/wikitext-103-v1/bf16-c4096-chunks32.logits`、`GGUF/eval/cci2-00000-of-00178/bf16-c4096-chunks32.logits`
- 日志：`GGUF/eval/logs-bf16-native-f32/`
- round-trip：`GGUF/eval/logs-bf16-native-f32/roundtrip-stats.json`

PPL 列为 `Final estimate`。KL 相对本轮 BF16 logits。ΔPPL% 相对本列基线 Final estimate。

| 配置 | 指标 | Wiki | CCI2 | 平均 |
|---|---|---:|---:|---:|
| 基线 BF16 | PPL | 6.1014 | 10.9090 | 8.5052 |
| 仅原生 F32→BF16 | PPL | 6.1007 | 10.9239 | 8.5123 |
| 仅原生 F32→BF16 | ΔPPL | −0.0007 | +0.0149 | +0.0071 |
| 仅原生 F32→BF16 | ΔPPL% | −0.01% | +0.14% | +0.08% |
| 仅原生 F32→BF16 | Mean KLD | 0.0068 | 0.0038 | 0.0053 |
| 仅原生 F32→BF16 | Same top-p | 98.2% | 98.1% | 98.2% |

Mean KLD 平均 0.0053，合入门禁 ≤0.01 为 **A**，和阶段 A 路由器（0.0052）同一量级。Wiki ΔPPL −0.0007、CCI2 +0.0149 都在 uncertainty（wiki ±0.058、CCI2 ±0.122）以内。存储侧 `ssm_a` 每个元素都有最多 0.37% 的相对 round-trip，但折进整网 logits 之后看不到单独的大跌。这 60 个原生 F32 张量改成 BF16 **不是**精度敏感点。

## 全量 `--reex-outtype-all`（2026-08-24）

当前转换开关：`--reex-outtype-all`（默认关，不绑 BF16）。打开后三条强制 F32 全部跳过，每个张量跟 `--outtype`。取代 `--reex-bf16-gate-inp`。

```bash
python convert_hf_to_gguf.py /mnt/data2/models/Qwen3.5-35B-A3B \
  --outtype bf16 --reex-outtype-all --no-nextn \
  --outfile /mnt/data2/models/Qwen3.5-35B-A3B/GGUF/Qwen3.5-35B-A3B-bf16-all.gguf
```

`--outtype bf16` 实际写出 **733 BF16 + 0 F32**（含 60 个 HF 原生 F32）。不覆盖基线 `Qwen3.5-35B-A3B-bf16.gguf`。

产物：

- GGUF：`/mnt/data2/models/Qwen3.5-35B-A3B/GGUF/Qwen3.5-35B-A3B-bf16-all.gguf`
- 转换日志：`GGUF/Qwen3.5-35B-A3B-bf16-all.quantize.log`
- 评测日志：`GGUF/eval/logs-bf16-all/`

推理侧先走存储 BF16 + 图上 `ggml_cast` 到 F32（`build_norm`、`ssm_dt`/`ssm_a`、已有 conv cast），计算仍是 F32。这是为了全量 GGUF 能跑；C2 的 `F32×BF16` kernel 另做。

冒烟：`--chunks 1` prefill 能跑，`Final estimate: PPL = 6.5339 +/- 0.33929`（单 chunk，不能和 32-chunk 门禁比）。

评测：只跑 **prefill 门禁**。`CUDA_VISIBLE_DEVICES=0,1,2,4`。同一二进制（`build_cuda`，`GGML_CUDA=ON`，`GGML_USE_REEX_Q64=ON`，LUT 关）。KL 复用阶段 A 的基线 logits（未重写）。Serving 本轮不做。

PPL 列为 `Final estimate`。KL 相对本轮 BF16 logits。ΔPPL% 相对本列基线 Final estimate。

| 配置 | 指标 | Wiki | CCI2 | 平均 |
|---|---|---:|---:|---:|
| 基线 BF16 | PPL | 6.1014 | 10.9090 | 8.5052 |
| 全量 `--outtype`（C1） | PPL | 6.1040 | 10.9057 | 8.5048 |
| 全量 `--outtype`（C1） | ΔPPL | +0.0026 | −0.0033 | −0.0004 |
| 全量 `--outtype`（C1） | ΔPPL% | +0.04% | −0.03% | −0.00% |
| 全量 `--outtype`（C1） | Mean KLD | 0.0084 | 0.0054 | 0.0069 |
| 全量 `--outtype`（C1） | Same top-p | 98.1% | 97.8% | 97.9% |

Mean KLD 平均 0.0069，合入门禁 ≤0.01 为 **A**。比阶段 A 路由器（0.0052）和「仅原生 F32→BF16」（0.0053）略高，仍在同一档；Wiki ΔPPL +0.0026、CCI2 −0.0033 都在 uncertainty（wiki ±0.058、CCI2 ±0.122）以内。301 个原先强制 F32 的张量一次性改成 `--outtype` 之后，存储 round-trip 叠进整网 logits，没有单独的大跌。

2026-08-26 用同一份 `bf16-all.gguf`、本轮二进制再跑了一次（对照换成 `*-fma-prefill.logits`），并叠了全部 2D BF16 FMA。数字见上文「全量 BF16 GGUF + 全部 2D FMA」。不要和本表 6.1014 / 10.9090 混减。

## 阶段 B：再转 `ssm_conv1d`

- **转换**：允许 `SSM_CONV1D` 走 BF16。
- **推理**：`qwen35moe.cpp` 已有 `type != F32` 则 `ggml_cast(..., F32)`。CUDA `ssm_conv` 仍断言 F32。
- **实际计算**：卷积仍是 FP32。差只来自 BF16 存储再升回 F32。
- **通过**：能跑；统计 542 BF16 + 191 F32。

## 阶段 C：剩余 1D / norm / bias 也写成 BF16

分两步，不要跳过 C1。

**C1（先求能跑）**

- **转换**：放开 `n_dims<=1`、`*_norm.weight`、非 `.weight` 名称。
- **推理**：在 `build_norm`、以及 `ssm_a` / `ssm_dt` 使用处 `ggml_cast(..., F32)`，对齐 conv 的做法。
- **实际计算**：仍是 FP32 乘加。差只来自存储 round-trip。
- **通过**：733 全 BF16 能推理。

**C2（可选，真要让广播算子吃 BF16 操作数）**

- CUDA：`supports_op` + `binbcast` 增加 `F32×BF16→F32`。
- CPU：`binary-ops.cpp` 同样补组合。
- 融合 RMSNorm+MUL、SSM conv+bias 不要把 scale/bias 当 `float *` 读。
- 即便补上，默认实现仍会把 BF16 提成 float 再乘，**不会**变成 BF16 累加。

## 不在本实验范围

`GGML_REEX_BF16_PIPELINE`（激活也走 BF16）是另一条图，不和「权重量化类型」混在一次对比里。
