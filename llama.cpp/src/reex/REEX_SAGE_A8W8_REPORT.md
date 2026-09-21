# REEX SageAttention A8W8 实验报告

> 工程现状（主路径/1a）：见短文 [`REEX_SAGE_STATUS.md`](REEX_SAGE_STATUS.md)。本文只保留评测明细。

Qwen3.5-9B-f16、Qwen3.5-9B QoQ W4（QSERVE_G64）、Qwen3.5-35B-A3B-Q8_0_64、**Qwen3.5-35B-A3B-F16** · H200 NVL · 2026-08-16 / 08-17 / **08-19**。

整网对照 llama.cpp **官方 Flash Attention**。PPL / 速度用 WikiText-103 test 与 CCI2 的 **32×4096**；分布指标用 **64×256**。

默认路径是 64×64 WMMA + 现场量化 P + PV K-tile。fused prefill / split-K 已探索并撤回。本实现按论文 INT8 QK/PV 自研接入，**不是** thu-ml 仓库默认 kernel，也未做官网数值对齐。

| 标签 | 说明 |
| --- | --- |
| QK/PV 纯 INT8 | `Q₈×K₈ᵀ`、`P₈×V₈` → INT32 → × scale |
| Softmax 保持浮点 | 官方 `soft_max_ext` / FA online softmax |
| 默认 kernel | 64×64 WMMA + 现场量化 P + K-tile PV |
| 评测时 group | 第 6–8 节精度闭环为 **group=16**（当时默认，未设 `GROUP`）；合入分支后默认改为 **64**（第 10 节） |

---

## 0. 实验环境与统一协议

整网数字（第 6–8 节）都在同一台机器、同一套二进制上测，不是跨机汇总。

| 项 | 取值 |
| --- | --- |
| 机器 | gpu05，`192.168.40.60` |
| GPU | 1× NVIDIA H200 NVL，sm_90，约 140 GB；评测时卡上常有 vLLM，剩余约 66 GB |
| 运行 | Docker `nvidia/cuda:12.8.1-devel-ubuntu22.04`，`Release`，`CMAKE_CUDA_ARCHITECTURES=90` |
| 工具 | 容器内 `/build/bin/llama-perplexity`、`llama-bench`（宿主机 `reex_sage_build_h200`） |
| 并行 | `-ngl 99`，`n_seq=1`，`-b` 等于 `-c`（第 7 节）；不设 `-t` / `--seed` / temperature |
| 对照 | **同一条命令关掉 A8W8** 后的官方 Flash Attention，不是 HuggingFace / vLLM / thu-ml |
| 采样 | 无。PPL / KLD 都是因果 LM 的 next-token 分布，不是生成任务 |
| 关闭项 | 不设 `TRACE` / `TIME` / `FUSED_PREFILL` / `TC=0` / `F16_KV` / `GROUP` |

**官方 FA（base）**

- 不设 `LLAMA_REEX_SAGE_A8W8`（或 `=0`）
- `--flash-attn on`
- 不传 `-ctk/-ctv`，KV 保持默认 **F16**
- 9B 权重 F16；35B 权重仍是 **Q8_0_64**（与 A8W8 同一份，只是 Attention 走官方 FA）

**A8W8（test）**

- `LLAMA_REEX_SAGE_A8W8=1`
- `--flash-attn on`
- `-ctk q8_0 -ctv q8_0`（A8W8 会自动升 Q8 KV；显式写出以免歧义）
- 未设 `LLAMA_REEX_SAGE_GROUP` → 当时默认 **group=16**
- Prefill 走 full-attn 定点 QK/PV；decode（`q_len=1`）走 fused decode

**数据**

| 用途 | 切片 | 数据文件 | 说明 |
| --- | --- | --- | --- |
| PPL + perplexity 吞吐 | 32 × 4096 | Wiki：`wikitext-103-v1/test-00000-of-00001.raw` 取前 32 段；CCI2：`cci2-00000-of-00178.ppl32x4096.raw` | 约 13.1 万 token；`-c 4096 --chunks 32 -b 4096` |
| 分布（KLD / RMS Δp / Same top-1） | 64 × 256 | 同上两个 raw，但 `-c 256 --chunks 64 -b 256` | 词表 248320；32×4096 全词表 logits 约 130 GB，装不下 |
| llama-bench | pp512 / pp4096 / tg128 | 合成 prompt，不是 Wiki/CCI2 | 与 perplexity 吞吐**不可互换** |

CCI2 2.7G 全集、thu-ml kernel 数值对齐均未做。**35B F16** 已在空卡补测（第 11 节）。

---

## 1. 原理

SageAttention 把 Attention 里两个矩阵乘做成低比特，Softmax 仍用浮点：

| 步骤 | 公式 | 本项目 |
| --- | --- | --- |
| 缩放点积 | \(S = (Q K^{\top}) / \sqrt{d}\) | Q 先乘 attn scale，再 INT8 |
| K 平滑 | \(K \leftarrow K - \mathrm{mean}(K)\) | 降 INT8 outlier；普通 Softmax 平移不变 |
| QK | \(Q_8 \times K_8^{\top} \rightarrow \mathrm{INT32} \rightarrow \times \mathrm{scale}\) | per-token 有符号 INT8 |
| Softmax | \(P = \mathrm{softmax}(S + \mathrm{mask})\) | llama.cpp 官方浮点，不改 |
| PV | \(P_8 \times V_8 \rightarrow \mathrm{INT32} \rightarrow \times \mathrm{scale}\) | P 非负 \([0,127]\)，V 有符号 |

SageAttention 论文本身就有 INT8 PV：SAGEAttn-vT / SAGEAttn-vB 把 P、V 也量化成 INT8。thu-ml 仓库当前默认自动选择的是 QK INT8 + PV FP16/FP8，那是工程默认，不是论文没有 INT8 PV。本项目走的是论文里这条纯 INT8 QK/PV 路径，不是仓库默认 kernel。

---

## 2. 当前实现

### 2.1 量化粒度

| 操作数 | 粒度 | 范围 |
| --- | --- | --- |
| Q | per-token | 有符号 INT8，量化前乘 scale |
| K | per-token | 先减 mean（decode / TC 用 \(Q\cdot\mu\) 修正） |
| P | per-block | group=16 或 64，\([0,127]\) |
| V | per-block × per-channel | 每块每个 channel 一个 scale |

### 2.2 两条 GPU 路径

- **Prefill / 长 query**：full-attn 图，64×64 WMMA QK，官方 Softmax，PV 现场量化 P（不写完整 P8）；K/V 持久 INT8 旁路，序列变长只打新 token。
- **Decode（`q_len=1`）**：fused kernel，K 不烤 mean，QK 用浮点 \(Q\cdot\mu\)；P/V 与 Prefill 同 `p_block`；append 只重 pack 当前块。

代码位置（分支 `reex-sage-a8w8`）：

| 角色 | 文件 |
| --- | --- |
| 量化合同 + INT8 MAC | `llama.cpp/ggml/src/ggml-cuda/reex/reex_sage_quant.cuh` |
| Prefill QK/PV GPU kernel | `llama.cpp/ggml/src/ggml-cuda/reex/reex_sage_full_mm.cu` |
| Decode fused kernel | `llama.cpp/ggml/src/ggml-cuda/reex/reex_sage_fused_decode.cu` |
| 图标记 / Q8 KV | `llama.cpp/src/reex/reex_sage_attention.cpp` |

开关（合入后）：编译宏 `-DREEX_SAGE_A8W8=ON`（本仓库默认 ON）。运行时可用 `LLAMA_REEX_SAGE_A8W8=0` 对照官方；`LLAMA_REEX_SAGE_GROUP=16|64` 选 P/V 块。Fused prefill 需 `LLAMA_REEX_SAGE_FUSED_PREFILL=1`，默认关。

---

## 3. 与官网 SageAttention 的差异

| 项 | thu-ml/SageAttention | 本项目 REEX |
| --- | --- | --- |
| 形态 | PyTorch 插件，替换 SDPA | llama.cpp CUDA，隔离在 `src/reex` 与 `ggml-cuda/reex` |
| 论文 PV | SAGEAttn-vT/vB：P、V 均为 INT8 | 同一条：\(P_8\times V_8\rightarrow\mathrm{INT32}\) |
| 仓库默认 PV | 自动选 QK INT8 + PV FP16/FP8 | 不走仓库默认，固定纯 INT8 PV |
| Q/K 粒度 | 论文：per-token / per-block / per-tensor；仓库 CUDA 默认 per-thread（另有 per-warp） | 仅 per-token |
| P 粒度 | Flash tile 上 per-block，常静态 \(1/127\) | 对官方 Softmax 后的 P 做动态 per-block |
| V 粒度 | per-channel，scale 为 `[B,H,D]`，整段序列 | Prefill 与 Decode 均 per-block×per-channel（`p_block`，默认 64） |
| K 平滑 | 写前减 mean | decode/TC：mean-out + \(Q\cdot\mu\)；dp4a：mean-in |
| Softmax | kernel 内 online softmax | 官方 `soft_max_ext` / FA online softmax |
| KV 存储 | 运行时从 FP16/BF16 量化 | ggml Q8_0 cache，kernel 内再打成 Sage INT8 |
| 数值对齐 | — | 未对照 thu-ml kernel；整网对照 llama.cpp 官方 FA |

**和 thu-ml 仓库的关系：** 论文有 INT8 PV（vT/vB）。仓库默认实现不是这条，而是 QK INT8 + PV FP16/FP8。本项目按论文 INT8 QK/PV 语义自研接入 llama.cpp，没有复现官网 kernel，也没有做官网数值对齐。

---

## 4. QK / PV 纯 INT8 精度

合成数据，分布带 channel outlier，对齐 Qwen3.5 `head_dim=256`。对照是同一组 Q/K/P/V 的 FP32 矩阵乘。P 来自 FP32 Softmax。MAC 为 INT8×INT8→INT32，再乘因子化 scale。

### 4.1 QK：per-token INT8，K 减 mean

| 形状 | MAE | RMSE | 相对 RMSE | Cosine | Max \|Δ\| |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 × 256 | 0.0776 | 0.0965 | 5.73% | 0.99836 | 0.466 |
| 512 × 4096 | 0.0347 | 0.0442 | 2.54% | 0.99968 | 0.333 |
| 16 × 256 | 0.1159 | 0.1386 | 8.33% | 0.99652 | 0.337 |

QK 误差主要来自 per-token 动态范围。更长的 K 上相对误差下降，因为均值更稳、点积更长。

### 4.2 PV：group_size 决定 P/V 块大小

NQ=512，D=256。

| PV 配置 | NK | MAE | 相对 RMSE | Cosine |
| --- | ---: | ---: | ---: | ---: |
| group=16 | 256 | 0.00148 | 0.90% | 0.99996 |
| group=64 | 256 | 0.00250 | 1.55% | 0.99988 |
| 整行+整列（旧合同） | 256 | 0.00390 | 2.52% | 0.99968 |
| group=16 | 4096 | 0.00047 | 0.79% | 0.99997 |
| group=64 | 4096 | 0.00080 | 1.36% | 0.99991 |
| 整行+整列（旧合同） | 4096 | 0.00319 | 5.85% | 0.99829 |

长序列上 group=16 比旧的「一行一个 P scale、一列一个 V scale」相对误差小约 7 倍。group=64 介于两者之间：比 16 粗，仍远好于整行整列。

### 4.3 QK INT8 + Softmax + PV INT8（级联）

| 配置 | NK=256 Cosine | NK=4096 Cosine | NK=4096 相对 RMSE |
| --- | ---: | ---: | ---: |
| group=16 | 0.99933 | 0.99900 | 4.47% |
| group=64 | 0.99924 | 0.99894 | 4.60% |

级联误差主要由 QK 量化主导，PV 的 group 从 16 改到 64 只把相对 RMSE 从 4.47% 提到 4.60%。

---

## 5. QK / PV 纯 INT8 速度（微基准）

独立 CUDA 微基准：朴素 `__dp4a` / FP32 点积，**不是**线上 WMMA。用来看 INT8 MAC 相对 FP32 的算术吞吐，不能直接当成 `llama-perplexity` 的 t/s。

| 算子 | 形状 | INT8 ms | FP32 ms | INT8 / FP32 |
| --- | --- | ---: | ---: | ---: |
| QK | 512×256×256 | 0.041 | 0.157 | 3.79× |
| QK | 512×4096×256 | 0.614 | 2.441 | 3.97× |
| PV group=16 | 512×4096×256 | 0.496 | 0.183 | 0.37× |
| PV group=64 | 512×4096×256 | 0.403 | 0.183 | 0.45× |

QK 是规则的 INT8 点积，`__dp4a` 大约快 4 倍。PV 每个 group 都要换 scale，朴素核把反量化写进内层循环，占不满 Tensor Core。线上 full-attn 用 WMMA，端到端速度看第 7、8 节。group=64 比 group=16 少做 4 次反量化，PV 核从 0.496 ms 降到 0.403 ms。

---

## 6. 端到端：group=16 vs 64（优化前对照）

`llama-perplexity`，Qwen3.5-9B-f16，`--flash-attn on`，`-ctk/-ctv q8_0`。官方 FA 为 F16 KV。本组是 64×64 tile **之前**测的 group 对照：PPL 仍代表量化合同，CCI2 绝对速度已被后面的 64×64 + 现场量化 P 超过。

**协议与第 7 节不同，不要直接横比吞吐：** Wiki 是 **32×256**（`-c 256 --chunks 32 -b 2048`，`n_seq=8`）；CCI2 是 32×4096，但 `-b 2048`、`n_seq=1`。第 7 节统一成 `-b = -c`、`n_seq=1`。

| 配置 | Wiki 32×256 PPL | Wiki 32 prefill | CCI2 PPL | CCI2 vs FA | CCI2 prefill |
| --- | ---: | ---: | ---: | ---: | ---: |
| 官方 FA | — | 11713（全集） | 12.184 | 0 | 12372 t/s |
| group=16 | 11.008 | 12971 t/s | 12.186 | +0.018% | 4836 t/s |
| group=64 | 11.015 | 13235 t/s | 12.204 | +0.16% | 5349 t/s |

Wiki 全集上一轮 group=16 为 9.357，官方 9.356。本轮 group 对照用 32 chunk，避免重复跑全集。group=64 的 CCI2 比当时的 group=16 快 10.6%，PPL 从 +0.018% 放到 +0.16%，仍远好于改 block 之前的 12.361。

---

## 7. 整网：Same top-1 / Mean KLD / RMS Δp / 速度

### 7.0 这一节怎么测的

第 0 节的环境这里全部适用。再拆开四类数字，避免把不同工具、不同切片混在一张表里理解错。

**（1）PPL 与 perplexity 吞吐（32×4096）**

`llama-perplexity` 因果 next-token NLL。吞吐取日志里的 **prompt eval tokens/s**（prefill），不是 `llama-bench`。`n_seq=1`，`-b` 与 `-c` 相同。

```bash
# 官方 FA
llama-perplexity -m $MODEL --flash-attn on -f $DATA \
  -c 4096 --chunks 32 -b 4096 -ngl 99

# A8W8
LLAMA_REEX_SAGE_A8W8=1 llama-perplexity -m $MODEL --flash-attn on -f $DATA \
  -c 4096 --chunks 32 -b 4096 -ngl 99 -ctk q8_0 -ctv q8_0
```

Wiki 用 test raw 的前 32 个 4096 窗口；CCI2 用已经切好的 `ppl32x4096.raw`。长上下文比 Wiki 全集 1159×256 更能暴露 QK/PV 量化误差，并和 CCI2 同一协议。

**（2）分布：Mean KLD / RMS Δp / Same top-1（64×256）**

先跑官方 FA，把全部 next-token logits 存盘；再跑 A8W8，用 `llama-perplexity --kl-divergence` 对同一批 token 比分布。

```bash
# base：官方 FA，存 logits
llama-perplexity -m $MODEL --flash-attn on -f $DATA \
  -c 256 --chunks 64 -b 256 -ngl 99 \
  --save-all-logits /tmp/base_logits.bin

# test：A8W8，对 base 算散度
LLAMA_REEX_SAGE_A8W8=1 llama-perplexity -m $MODEL --flash-attn on -f $DATA \
  -c 256 --chunks 64 -b 256 -ngl 99 -ctk q8_0 -ctv q8_0 \
  --kl-divergence --kl-divergence-base /tmp/base_logits.bin
```

指标都来自该工具的汇总行，不是自己另算：

| 报告里的名字 | 工具输出 | 含义 |
| --- | --- | --- |
| Mean KLD | `Mean KLD` | 各位置 \(D_{\mathrm{KL}}(p_{\mathrm{FA}}\|p_{\mathrm{A8W8}})\) 的均值 ± 标准误 |
| RMS Δp | `RMS Δp` | next-token 概率差的 RMS（%） |
| Same top-1 | `Same top p` | 两边 argmax 相同的位置比例（%） |

官方 FA 相对自己：KLD=0、RMS=0、Same top-1=100%。表里这样写只是对照，不是又跑了一次。

**（3）模型与 kernel 版本**

| 模型 | 权重 | 架构（A8W8 只动 full-attn） | 第 7 节数字对应的 kernel |
| --- | --- | --- | --- |
| Qwen3.5-9B-f16 | 17G F16 GGUF | 32 层 hybrid，`full_attention_interval=4` → **8** 层 full-attn + 24 GDN；`n_embd=4096`，`n_head=16`，`n_kv=4`，`d=256` | Wiki PPL/吞吐：`fn_9b_wiki4096_*`（64×64 + 现场量化 P）；CCI2 PPL/吞吐 + Wiki/CCI2 分布：`close_9b_*`。都在 **K-tile 之前** |
| Qwen3.5-35B-A3B-Q8_0_64 | 34G Q8 GGUF | 40 层 hybrid，**10** 层 full-attn + 30 GDN；`n_embd=2048`，MoE 256 选 8；`n_head=16`，`n_kv=2`，`d=256` | `fn_eval4096`：PPL 后来用新 tile 重跑；**分布未用新 tile 重测**（`fn_35b_*kl*`） |

早期 35B 评测用 Q8（65G F16 + 卡上 vLLM 放不下）。官方 FA 与 A8W8 **同一份 Q8 权重**，差别只在 Attention 路径和 KV 类型（FA 默认 F16 KV，A8W8 用 Q8 KV）。**空卡后 F16 整网见第 11 节。**

**（4）本节没有覆盖的**

- 不是 `llama-bench`（见第 8 节）
- 不是 group=64 默认（见第 10 节 Wiki PPL 7.664）
- 9B 分布未在 K-tile 后再跑；35B 分布未在 64×64 / K-tile 后再跑
- 没有 temperature / top-p 生成，没有 CCI2 全集

### 7.1 Qwen3.5-9B-f16

| 数据集 | 指标 | 官方 FA | A8W8 | 相对官方 |
| --- | --- | ---: | ---: | ---: |
| WikiText-103 test 32×4096 | PPL | 7.638 | 7.644 | +0.088% |
| WikiText-103 test 32×4096 | Prefill | 12527 t/s | 8944 t/s | 71.4% |
| WikiText-103 test | Mean KLD（64×256） | 0 | 0.00037 | — |
| WikiText-103 test | RMS Δp | 0 | 0.597% | — |
| WikiText-103 test | Same top-1 | 100% | 98.84% | — |
| CCI2 32×4096 | PPL | 12.184 | 12.186 | +0.018% |
| CCI2 32×4096 | Prefill | 12372 t/s | 8943 t/s | 72.3% |
| CCI2 | Mean KLD（64×256） | 0 | 0.00036 | — |
| CCI2 | RMS Δp | 0 | 0.534% | — |
| CCI2 | Same top-1 | 100% | 98.78% | — |

工具原始汇总：Wiki `Mean KLD 0.000368 ± 0.000013`，`RMS Δp 0.597 ± 0.014%`，`Same top p 98.844 ± 0.119%`；CCI2 `0.000364 ± 0.000038`，`0.534 ± 0.014%`，`98.782 ± 0.122%`。

9B Wiki 全集 1159×256 仍是 9.356 vs 9.357。短上下文上看起来更快，是因为 Attention 更短。64×64 + 现场量化 P 之后：Wiki 32×4096 PPL 7.644，perplexity prefill 8944 t/s（官方 71.4%）；CCI2 PPL 12.186，prefill 从优化前 4836 提到 8943 t/s（官方 72.3%）。

K-tile 之后 Wiki 32×4096 PPL 为 **7.645**（误差内）。llama-bench pp4096 约 **10200 t/s**（相对重测官方 FA 14001 约 **73%**）属于第 8 / 10 节，不要和第 7 节 perplexity 吞吐 8944 互换。

### 7.2 Qwen3.5-35B-A3B-Q8_0_64

| 数据集 | 指标 | 官方 FA | A8W8 | 相对官方 |
| --- | --- | ---: | ---: | ---: |
| WikiText-103 test 32×4096 | PPL | 6.109 | 6.106 | −0.047% |
| WikiText-103 test 32×4096 | Prefill | 240 t/s | 237 t/s | 98.8% |
| WikiText-103 test | Mean KLD（64×256） | 0 | 0.00394 | — |
| WikiText-103 test | RMS Δp | 0 | 1.824% | — |
| WikiText-103 test | Same top-1 | 100% | 97.50% | — |
| CCI2 32×4096 | PPL | 10.910 | 10.900 | −0.100% |
| CCI2 32×4096 | Prefill | 240 t/s | 237 t/s | 98.8% |
| CCI2 | Mean KLD（64×256） | 0 | 0.00355 | — |
| CCI2 | RMS Δp | 0 | 1.694% | — |
| CCI2 | Same top-1 | 100% | 96.62% | — |

官方 FA 与 A8W8 都跑同一份 Q8_0_64。新 kernel 后重跑 PPL：Wiki 6.106 ± 0.059、CCI2 10.900 ± 0.122。Prefill 从 231 提到 237 t/s（官方 98.8%）。分布是更早的 `fn_35b_*kl*`：Wiki `Mean KLD 0.003937 ± 0.000140`，`RMS Δp 1.824 ± 0.094%`，`Same top p 97.502 ± 0.173%`；CCI2 `0.003551 ± 0.000175`，`1.694 ± 0.155%`，`96.617 ± 0.201%`。**未用 64×64 / K-tile 重测分布。**

35B 几乎看不出速度差距，是因为 MoE FFN 把 Attention 税挡住了，不是 35B 的 Attention 实现更好。A8W8 只改 full-attn（9B 8 层，35B 10 层），GDN / FFN / MoE 与官方相同。

---

## 8. llama-bench：Prefill / Decode

同一台 H200、同一套二进制。`llama-bench -ngl 99 -fa 1 -p 512,4096 -n 128`，合成 prompt（不是 Wiki/CCI2）。重复次数多为 `-r 2`（个别早期表可能是 3）。A8W8：`LLAMA_REEX_SAGE_A8W8=1`、group=16、`-ctk/-ctv q8_0`。官方 FA：`A8W8=0`、不传 `-ctk`。tg128 走 fused decode（`q_len=1`）和 INT8 旁路。卡上常有 vLLM，吞吐会抖；官方 FA pp4096 请以重测 **14001 ± 13** 为分母。

官方 9B FA pp4096 **重测可信值是 14001 ± 13**（旧表 14063，差 0.4%）。下表保留实验过程数字；相对比例请以 14001 为分母理解后期结果。

| 模型 | 测试 | 官方 FA | A8W8 | 相对官方 |
| --- | --- | ---: | ---: | ---: |
| Qwen3.5-9B-f16 | pp512 | 12673 t/s | 9015 t/s | 71.1% |
| Qwen3.5-9B-f16 | pp4096（16×16 tile） | 14063 t/s | 4996 t/s | 35.5% |
| Qwen3.5-9B-f16 | pp4096（64×64 tile） | 14063 t/s | 7943 t/s | 56.5% |
| Qwen3.5-9B-f16 | pp4096（64×64 + 现场量化 P） | 14063 t/s | 9695 t/s | 68.9% |
| Qwen3.5-9B-f16 | tg128 | 131.1 t/s | 123.1 t/s | 93.9% |
| Qwen3.5-35B-A3B-Q8 | pp512 | 254.6 t/s | 250.3 t/s | 98.3% |
| Qwen3.5-35B-A3B-Q8 | pp4096 | 252.3 t/s | 242.4 t/s | 96.1% |
| Qwen3.5-35B-A3B-Q8 | tg128 | 81.4 t/s | 76.9 t/s | 94.5% |

Decode 已经接近官方：9B 94%，35B 95%。9B 长 prefill 两刀：WMMA 16×16→64×64（4996→7943 t/s），再去掉完整 P8 物化、PV 现场量化（→9695 t/s，当时表内官方 69%）。剩下的主要是官方 Softmax 仍要写出完整 P。35B 是 MoE，prefill / decode 都在 94% 以上。35B bench 数字来自优化前同一套量化合同，未用新 tile 重测。

---

## 9. 已撤回的 fused / split-K

精度闭环后试过把 Softmax 融进 FA 节点，避免写出完整 S/P。量化合同不变，但并行度和数值合并都没有超过默认的 2D tile QK。

| 路径 | 9B pp4096 | 相对官方 | Wiki 32×4096 PPL | 结论 |
| --- | ---: | ---: | ---: | --- |
| 默认：64×64 + 现场量化 P | 9695 t/s | 68.9% | 7.644 | 当时线上 |
| Fused prefill（单段扫 K） | 6884 t/s | 49% | 7.644 | 更慢，默认关 |
| Fused + split-K=256 | 8734 t/s | 62% | 不合格 | 已撤回 |

Fused 一个 block 扫完整段 K，并行度大约 128，远低于 2D tile 的约 8000 block。Split-K 把速度拉回 8734 t/s，但 online softmax 的 m/l/O 合并先出现 `exp(-inf-(-inf))=1`，修好后前 4 chunk PPL 仍到 16–29，对不上 7.644。默认保持整段 K。要试 fused 需显式 `LLAMA_REEX_SAGE_FUSED_PREFILL=1`。

当时还试过并撤回：PV K 切 8 段写缓冲再归约（更慢）、先 pack 整表 P8 再 GEMM（pack 把 PV 拖到数百 ms）。当时的性能取舍认为再搬一层 HBM 比 `atomicAdd` 更贵。

**2026-09-18 勘误**：跨 K tile 的 FP32 `atomicAdd` 归并顺序不确定，seq512 重复运行 logits 不能保证 bit-exact。提交 `59562d2` 重新采用有界 `part_o` workspace（每 wave 上限 256 MiB）和 `ks=0..n_ksplit-1` 有序 left fold；该确定性修复取代上述“保持 atomicAdd”的历史取舍。2026-09-21 在 Qwen3.5-35B-A3B、Wikitext、`NQ=NK=512`、`ksplit=8` 上两次 logits SHA256 均为 `062a74ca939a0acf7d853023039705cf5a8bcb2ecd53133facf8efb9a70c2546`，PPL 均为 `4.4116 +/- 0.63660`。

---

## 10. 合入默认路径补测（group=64 + K-tile，2026-08-16 20:04）

协议与第 0 / 7.0 节相同，只改产品默认：

- 不设 `LLAMA_REEX_SAGE_A8W8`（宏默认 ON，日志 `A8W8 on (group=64)`）
- 官方 FA 仍显式 `LLAMA_REEX_SAGE_A8W8=0`、F16 KV
- A8W8 仍 `-ctk q8_0 -ctv q8_0`
- `llama-bench -r 3`，pp512 / pp4096 / tg128
- **不是空卡**：vLLM 仍占 77133 MiB，剩余 66024 MiB，利用率 0%

第 7 节是 group=16、K-tile 之前的精度闭环；本节才是合入后默认路径。

### 10.1 Qwen3.5-9B-f16（默认 group=64）

| 数据集 | 指标 | 官方 FA | A8W8 g64 | 相对官方 | 第 7 节 g16 |
| --- | --- | ---: | ---: | ---: | ---: |
| Wiki 32×4096 | PPL | 7.638 | **7.664** ± 0.082 | +0.34% | 7.644 |
| Wiki 32×4096 | Prefill（ppl） | 12527 t/s | 9248 t/s | 73.8% | 8944 |
| Wiki 64×256 | Mean KLD | 0 | **0.000491** ± 0.000020 | — | 0.000368 |
| Wiki 64×256 | RMS Δp | 0 | **0.678** ± 0.015% | — | 0.597% |
| Wiki 64×256 | Same top-1 | 100% | **98.66** ± 0.13% | — | 98.84% |
| CCI2 32×4096 | PPL | 12.184 | **12.209** ± 0.139 | +0.20% | 12.186 |
| CCI2 32×4096 | Prefill（ppl） | 12372 t/s | 9279 t/s | 75.0% | 8943 |
| CCI2 64×256 | Mean KLD | 0 | **0.000831** ± 0.000150 | — | 0.000364 |
| CCI2 64×256 | RMS Δp | 0 | **0.930** ± 0.160% | — | 0.534% |
| CCI2 64×256 | Same top-1 | 100% | **98.46** ± 0.14% | — | 98.78% |

`llama-bench`（同卡、vLLM 占着）：

| 测试 | 官方 FA | A8W8 g64 | 相对官方 |
| --- | ---: | ---: | ---: |
| pp512 | 13312 ± 2043 | 11533 ± 1628 | 86.6%（方差大，不采信） |
| pp4096 | **14050 ± 38** | **9987 ± 6** | **71.1%** |
| tg128 | 132.53 ± 0.28 | 123.28 ± 0.17 | 93.0% |

pp4096 比 K-tile + group=16 的约 10200 / 73% 略慢，符合 group 更粗、PV 反量化更少但精度/访存权衡后的墙钟。pp512 标准差超过 10%，只看 pp4096 / tg128。

### 10.2 Qwen3.5-9B 汇总：F16 与 QoQ W4

同一基准：**Qwen3.5-9B-f16 官方 FA**。四列从左到右是「浮点权重 + 官方 Attention → 浮点权重 + A8W8 → QoQ W4 + 官方 Attention → QoQ W4 + A8W8」。

QoQ 权重：`phase2/models/9b-qoq-full-128x1024-qserve-g64.gguf`（`QSERVE_G64`，group=64）。分布（KLD / RMS Δp / Same top-1）全部对 **F16 官方 FA logits** 计算。

**精度**

| 指标 | F16 官方 FA | F16 + A8W8 g64 | QoQ-W4 + FA | QoQ-W4 + A8W8 |
| --- | ---: | ---: | ---: | ---: |
| Wiki PPL 32×4096 | 7.638 | 7.664（+0.34%） | 7.313 | **7.327（−4.07%）** |
| Wiki Same top-1 | 100% | 98.66% | 90.23% | **90.35%** |
| Wiki Mean KLD | 0 | 0.00049 | 0.0511 | **0.0494** |
| Wiki RMS Δp | 0 | 0.678% | 6.576% | **6.500%** |
| CCI2 PPL 32×4096 | 12.184 | 12.209（+0.20%） | 12.330 | **12.341（+1.29%）** |
| CCI2 Same top-1 | 100% | 98.46% | 86.87% | **86.59%** |
| CCI2 Mean KLD | 0 | 0.00083 | 0.0744 | **0.0750** |
| CCI2 RMS Δp | 0 | 0.930% | 7.354% | **7.415%** |

括号里的相对值都相对最左列 F16 官方 FA。对 F16 的缺口主要来自 **QoQ W4 权重**：W4+FA 和 W4+A8W8 几乎一样。Wiki PPL 低于 F16 不能读成「W4 更准」——QoQ 经过 rotation / reorder / Smooth，和共享目录 F16 GGUF 不是同一份浮点导出。

相对同一份 W4+FA 的旧数（Wiki KLD 0.0116 / Same top 95.2%）只说明再叠 A8W8 的增量，不再当基准。

**速度**

| 测试 | F16 官方 FA | F16 + A8W8 g64 | QoQ-W4 + FA | QoQ-W4 + A8W8 |
| --- | ---: | ---: | ---: | ---: |
| Wiki perplexity prefill | 12527 t/s | 9248（73.8%） | 324 | **316（2.5%）** |
| CCI2 perplexity prefill | 12372 t/s | 9279（75.0%） | 318 | **315（2.5%）** |
| llama-bench pp4096 | 14050 | 9987（71.1%） | 311.3 | **310.3（2.2%）** |
| llama-bench tg128 | 132.5 | 123.3（93.0%） | 98.3 | **92.3（69.6%）** |

F16 上 A8W8 的 Attention 税还能看见（prefill 71%、decode 93%）。换 QoQ W4 后墙钟被 **QSERVE GEMM** 挡住，prefill 只剩 F16 的 2%；decode 约 70%。W4+A8W8 相对 W4+FA 仍是 99.7% / 93.8%，但那不是这张表的基准。

llama-bench 对 `qserve_g64` 会打印 `unknown, may not work`，类型名没进展示表，模型已跑完。

### 10.3 Qwen3.5-35B-A3B-Q8_0_64（默认 group=64）

| 数据集 | 指标 | 官方 FA | A8W8 g64 | 第 7 节 g16（旧核） |
| --- | --- | ---: | ---: | ---: |
| Wiki 32×4096 | PPL | 6.109 | **6.102** ± 0.059 | 6.106 |
| Wiki 32×4096 | Prefill（ppl） | 240 t/s | 237 t/s | 237 |
| Wiki 64×256 | Mean KLD | 0 | **0.00443** ± 0.00029 | 0.00394 |
| Wiki 64×256 | RMS Δp | 0 | **1.845** ± 0.092% | 1.824% |
| Wiki 64×256 | Same top-1 | 100% | **97.42** ± 0.18% | 97.50% |
| CCI2 32×4096 | PPL | 10.910 | **10.888** ± 0.121 | 10.900 |
| CCI2 32×4096 | Prefill（ppl） | 240 t/s | 238 t/s | 237 |
| CCI2 64×256 | Mean KLD | 0 | **0.00346** ± 0.00009 | 0.00355 |
| CCI2 64×256 | RMS Δp | 0 | **1.534** ± 0.059% | 1.694% |
| CCI2 64×256 | Same top-1 | 100% | **96.57** ± 0.20% | 96.62% |

`llama-bench`：

| 测试 | 官方 FA | A8W8 g64 | 相对官方 |
| --- | ---: | ---: | ---: |
| pp512 | 253.97 ± 0.07 | 251.43 ± 0.03 | 99.0% |
| pp4096 | 251.75 ± 0.01 | 249.18 ± 0.01 | 99.0% |
| tg128 | 80.19 ± 0.23 | 75.88 ± 0.24 | 94.6% |

35B PPL 与官方在误差内重合（Wiki 6.102 vs 6.109，CCI2 10.888 vs 10.910）。分支仍是 `reex-sage-a8w8` @ `ff2724d`。group=64 精度略松，和后期 W4/W8 g64 共用块大小。

---

## 11. Qwen3.5-35B-A3B-F16（空卡补测，2026-08-19）

协议对齐第 0 / 10 节（默认 **group=64**），权重换成 **F16** 整网；对照仍是同一份 F16 上的官方 FA。

| 项 | 取值 |
| --- | --- |
| 机器 / GPU | gpu05，1× H200 NVL；**空卡**（评测时 `memory.used=0`，约 143 GB free） |
| 权重 | `/mnt/data1/share/models/Qwen/Qwen3.5-35B-A3B/GGUF/Qwen3.5-35B-A3B-F16.gguf`（约 65 GiB） |
| 二进制 | `reex_sage_build_h200`（含 A8W8 + 1a 符号；Docker `nvidia/cuda:12.8.1-runtime-ubuntu22.04`） |
| 数据 | Wiki / CCI2，同第 0 节：PPL **32×4096**；分布 **64×256** |
| 官方 FA | `LLAMA_REEX_SAGE_A8W8=0`，`--flash-attn on`，默认 F16 KV |
| A8W8 | `LLAMA_REEX_SAGE_A8W8=1`，`-ctk q8_0 -ctv q8_0`，日志 `A8W8 on (group=64)` |
| 日志 | `reex_sage_e2e/ppl_35b_f16/` |

与第 10.3 节 Q8 权重对比时注意：此处是 **F16 权重 + 空卡**，绝对吞吐会高一个数量级；相对官方比例才与 Attention 税直接相关。

### 11.1 精度与 perplexity 吞吐（Wiki / CCI2）

| 数据集 | 指标 | 官方 FA | A8W8 g64 | 相对官方 |
| --- | --- | ---: | ---: | ---: |
| Wiki 32×4096 | PPL | 6.1068 ± 0.0585 | **6.1029 ± 0.0585** | **−0.064%** |
| Wiki 32×4096 | Prefill（ppl） | 3028.9 t/s | 2742.8 t/s | 90.6% |
| Wiki 64×256 | Mean KLD | 0 | **0.002264 ± 0.000077** | — |
| Wiki 64×256 | RMS Δp | 0 | **1.398 ± 0.053%** | — |
| Wiki 64×256 | Same top-1 | 100% | **97.921 ± 0.158%** | — |
| CCI2 32×4096 | PPL | 10.9243 ± 0.1221 | **10.9148 ± 0.1219** | **−0.087%** |
| CCI2 32×4096 | Prefill（ppl） | 3040.6 t/s | 2759.4 t/s | 90.8% |
| CCI2 64×256 | Mean KLD | 0 | **0.001893 ± 0.000114** | — |
| CCI2 64×256 | RMS Δp | 0 | **1.282 ± 0.129%** | — |
| CCI2 64×256 | Same top-1 | 100% | **97.798 ± 0.163%** | — |

PPL 与官方在误差条内重合（甚至略低，属噪声）。分布相对 Q8 权重第 10.3 节更紧（Wiki KLD 0.00226 vs 0.00443；Same top-1 约 97.9% vs 97.4%），说明浮点权重下 A8W8 只引入 Attention 量化误差。

### 11.2 llama-bench（合成 prompt，`-r 3`）

| 测试 | 官方 FA | A8W8 g64 | 相对官方 |
| --- | ---: | ---: | ---: |
| pp512 | 3423.3 ± 14.1 t/s | 3254.9 ± 4.2 t/s | **95.1%** |
| pp4096 | 3264.3 ± 4.3 t/s | 2927.5 ± 2.6 t/s | **89.7%** |
| tg128 | 111.05 ± 0.19 t/s | 102.17 ± 0.11 t/s | **92.0%** |

空卡 F16 下 prefill 约 **90%**、decode 约 **92%**；而第 10.3 节 Q8 权重非空卡时 prefill 约 99%——Q8 MoE GEMM 更重，把 Attention 差距盖住了。F16 更能暴露 A8W8 Attention 墙钟税。

### 11.3 与 Q8 权重（第 10.3）对照（仅作参照）

| 项 | 35B-Q8（第 10.3，非空卡） | 35B-F16（本节，空卡） |
| --- | ---: | ---: |
| Wiki PPL FA / A8W8 | 6.109 / 6.102 | 6.107 / 6.103 |
| CCI2 PPL FA / A8W8 | 10.910 / 10.888 | 10.924 / 10.915 |
| Wiki Same top-1 | 97.42% | 97.92% |
| pp4096 相对官方 | 99.0% | 89.7% |
| tg128 相对官方 | 94.6% | 92.0% |

---

## 12. Decode 与 Prefill 对齐 `p_block`（2026-08-24）

原先 Decode 的 V 是**整列 per-channel 一个 scale**，P 是整行一个 scale；append 时若 scale 抬升会 requant 全部历史。Prefill 则是 `p_block=64` 的 per-block×per-channel。已把主路径 Decode（`reex_sage_fused_decode.cu`）改成与 Prefill 相同：

- `vs` 布局：`[head][n_v_blocks][DV]`，`n_v_blocks = ceil(cap_nk / p_block)`
- Rebuild：按块从 Q8_0 算 amax 并 pack
- Append：只重算当前块 `[blk·p_block, last]`；已封口块不动
- PV：`O[c] = Σ_blk float(Σ_{t∈blk} p8[t]·v8[t,c]) · ps[blk] · vs[blk,c]`

可选 **1a**（`LLAMA_REEX_SAGE_V_PER_CHANNEL=1`）仍是整列 per-channel 旁路，不是默认路径。

### 12.1 9B Wiki：同一套 FA decode logits 对照

模型 `Qwen3.5-9B-f16.gguf`，Wiki test raw，`-c 256 --chunks 16 -b 1 -ctk/-ctv q8_0`。A8W8 Decode 相对 **同一份官方 FA decode logits**。Prefill 行相对 **FA prefill logits**（`-b 256`），基座不同，不能直接比绝对 KLD，只作量级参照。

| 路径 | Mean KLD | RMS Δp | Same top-1 | PPL(Q) |
| --- | --- | --- | --- | --- |
| A8W8 Prefill（已是 `p_block`） | 0.000455 ± 0.000023 | 0.626 ± 0.024% | 98.720 ± 0.249% | 11.250 |
| A8W8 Decode **旧整列 V** | 0.000785 ± 0.000169 | 0.585 ± 0.026% | 99.114 ± 0.208% | 11.244 |
| A8W8 Decode **`p_block=64`** | **0.000132 ± 0.000011** | **0.301 ± 0.050%** | **99.459 ± 0.163%** | 11.254 |

Decode 相对 FA 的 KLD 从 0.000785 降到 **0.000132**（约 **1/6**），不再高于 Prefill。ctx=1024、8 chunks 的 Decode PPL：FA 9.631、旧整列 9.635、`p_block` 9.652（误差条内，PPL 分辨不出粒度差）。

日志：`reex_sage_e2e/ppl_prefill_vs_decode/wiki/a8w8_decode_pblock_*`。

---

## 13. 结论

1. **QK 纯 INT8**：cosine ≥ 0.998，长序列相对误差约 2.5%，朴素核相对 FP32 约 4 倍。
2. **PV 纯 INT8**：精度由 `group_size` 决定。16 最好（长序列相对误差 0.79%），64 次之（1.36%），旧的整行整列最差（5.85%）。
3. **精度闭环（group=16，第 7 节）**：9B Wiki / CCI2 PPL 7.644 / 12.186，Same top-1 98.84% / 98.78%。
4. **合入默认（group=64 + K-tile，第 10 节）**：9B Wiki / CCI2 PPL **7.664 / 12.209**，Same top-1 **98.66% / 98.46%**。35B-Q8 PPL **6.102 / 10.888**，Same top-1 **97.42% / 96.57%**。
5. **9B 汇总（第 10.2 节，相对 F16 官方 FA）**：F16+A8W8 为 7.664 / 12.209、Same top-1 98.66% / 98.46%；QoQ W4+A8W8 为 **7.327 / 12.341**、Same top-1 **90.35% / 86.59%**。缺口主要是 W4 权重。pp4096：F16+A8W8 为 F16 的 71%，QoQ W4+A8W8 为 **2.2%**。
6. **速度（F16 9B，非空卡）**：9B pp4096 **9987 / 14050 ≈ 71%**，tg128 **93%**；35B-Q8 prefill **99%**，tg128 **95%**。
7. **35B-F16 空卡（第 11 节）**：Wiki / CCI2 PPL **6.103 / 10.915**（相对官方 −0.06% / −0.09%），Same top-1 **97.92% / 97.80%**；pp4096 **2927 / 3264 ≈ 90%**，tg128 **92%**。F16 权重下 Attention 税比 Q8 权重更可见（Q8 时 MoE GEMM 把差距挡住）。
8. **Decode `p_block`（第 12 节）**：与 Prefill 同粒度后，9B Wiki Decode vs FA 的 Mean KLD 从 0.000785 降到 **0.000132**，Same top-1 **99.46%**。
9. **不要**把本实现写成「复现了官网 SageAttention」。Softmax 仍是浮点；未对照 thu-ml kernel。

---

## 14. 仍缺

| 缺口 | 现状 |
| --- | --- |
| 9B 空卡吞吐 | 未做。早期 vLLM 占 77 GB；9B pp512 标准差曾超过 10% |
| 生成样例 | 未做 |
| thu-ml 数值对齐 | 未做 |
| 报告未进 git | `llama.cpp/src/reex/REEX_SAGE_A8W8_REPORT.md`（本地已更新第 11、12 节） |

---

## 附录 A：路径与限制

| 项 | 取值 |
| --- | --- |
| 9B 权重 | `/mnt/data1/share/models/Qwen/Qwen3.5-9B-f16.gguf` |
| 9B QoQ W4 | `.../qoq-causal-attribution/phase2/models/9b-qoq-full-128x1024-qserve-g64.gguf` |
| 35B Q8 权重 | `/mnt/data1/share/models/Qwen/Qwen3.5-35B-A3B/GGUF/Qwen3.5-35B-A3B-Q8_0_64.gguf` |
| 35B F16 权重 | `/mnt/data1/share/models/Qwen/Qwen3.5-35B-A3B/GGUF/Qwen3.5-35B-A3B-F16.gguf` |
| Wiki | `/mnt/data1/share/datasets/model_evaluation/wikitext-103-v1/test-00000-of-00001.raw` |
| CCI2 | `/mnt/data1/share/datasets/model_evaluation/CCI2-Data/data/cci2-00000-of-00178.ppl32x4096.raw` |
| 35B-F16 日志 | `reex_sage_e2e/ppl_35b_f16/` |
| 实现限制 | `head_dim ≤ 256`，`NK ≤ 4096` |
| 未做 | CCI2 全集、thu-ml 数值对齐、Softmax 定点 |

## 附录 B：第 7 节命令模板

容器内模型挂在 `/models`，数据挂在 `/data`。`MODEL` / `DATA` 按上表替换。

```bash
# PPL + perplexity prefill 吞吐
LLAMA_REEX_SAGE_A8W8=0 llama-perplexity -m $MODEL --flash-attn on -f $DATA \
  -c 4096 --chunks 32 -b 4096 -ngl 99
LLAMA_REEX_SAGE_A8W8=1 llama-perplexity -m $MODEL --flash-attn on -f $DATA \
  -c 4096 --chunks 32 -b 4096 -ngl 99 -ctk q8_0 -ctv q8_0

# 分布（不要对 32×4096 开 --save-all-logits）
LLAMA_REEX_SAGE_A8W8=0 llama-perplexity -m $MODEL --flash-attn on -f $DATA \
  -c 256 --chunks 64 -b 256 -ngl 99 --save-all-logits /tmp/base.bin
LLAMA_REEX_SAGE_A8W8=1 llama-perplexity -m $MODEL --flash-attn on -f $DATA \
  -c 256 --chunks 64 -b 256 -ngl 99 -ctk q8_0 -ctv q8_0 \
  --kl-divergence --kl-divergence-base /tmp/base.bin
```

`llama-bench`（第 8 节，合成 prompt）：

```bash
llama-bench -m $MODEL -ngl 99 -fa 1 -p 512,4096 -n 128 -r 3
LLAMA_REEX_SAGE_A8W8=1 llama-bench -m $MODEL -ngl 99 -fa 1 -p 512,4096 -n 128 -r 3 \
  -ctk q8_0 -ctv q8_0
```
