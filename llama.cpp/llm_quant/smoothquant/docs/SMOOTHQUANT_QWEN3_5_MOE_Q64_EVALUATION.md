<!-- === REEX_SMOOTHQUANT BEGIN: Qwen3.5-35B-A3B MoE Q64 evaluation === -->

# Qwen3.5-35B-A3B MoE SmoothQuant + Q64 评测报告

**模型**：Qwen3.5-35B-A3B  
**实现基线**：llama.cpp `2ba9773d040e5605adae97e1d0139f712659fd26`，分支 `zcx`  
**环境**：`rx-met-zcx` 容器，NVIDIA H200 NVL  
**评测日期**：2026-08-06 至 2026-08-07  
**评测阶段**：暂停审核点 2 后用户授权的 alpha 扩展，固定 `ctx=512, chunks=8`

这里的 Q64 指 block size 为 64 的 `Q8_0_64` 和 `Q4_0_64`，不是
64-bit 整数。表格中的唯一质量 baseline 是原始模型转换得到的 F16 GGUF；
未经 SmoothQuant 的 direct quant 是同量化格式的参考组，不是 baseline。

本报告仍严格停在 8 chunks。结果用于初步排除损坏、拆分误差来源并比较 alpha 趋势，
不能据此宣称统计显著，也不在本报告中选择 alpha。

## 1. 实验结论

1. 正式 HF 导出满足实现门禁。六档 alpha `0.50/0.60/0.70/0.75/0.80/0.85`
   均从原始 checkpoint 独立加载并共用同一份 complete calibration cache；校准在
   512 samples 时覆盖全部 10240 个 layer-expert pair；每档恰好平滑 40 个 MoE group，
   不平滑 attention。
2. 六档 BF16 HF 端到端侧验全部严格等价。logits max/mean difference 与 KLD 均为 0，
   Same top-p 为 100%，router top-k 为 `51840/51840 = 100%`，没有 NaN/Inf。
3. BF16 HF 转为 F16 GGUF 后不再 bit-exact。六档 F16 GGUF 相对原始 F16 的 Mean KLD
   为 `0.002002` 到 `0.002201`，但 PPL ratio 为 `0.996896` 到 `1.000666`，未显示
   F16 PPL 损坏。量化模型对原始 F16 的 KLD 会混入这部分重参数化漂移。
4. 扩展数据推翻了“所有 alpha 都退化”的笼统结论。Q8 alpha 0.50/0.70 的 KLD
   分别为 direct 的 `0.958x/0.968x`，但 Same top-p 仍低于 direct，三个 PPL 的排序也
   不一致；其余四档 Q8 KLD 高于 direct。8 chunks 不支持据此宣称稳定收益。
5. Q4 alpha 0.50 最接近 direct：KLD 为 direct 的 `1.007x`，Same top-p 略高；其余
   五档 KLD 为 direct 的 `1.026x` 到 `1.147x`。仍没有跨指标一致的 SmoothQuant 收益。
6. 主要原因不是 BF16 实现错误，而是目标错配与 MoE scale 折中：当前 Q64 是
   weight-only，activation 保持浮点，SmoothQuant 只把动态范围重新分配进待量化 expert
   权重；每层 256 routed experts 和 shared expert 又必须共用一个静态 scale。实际统计中，
   group global max / 本 expert max 的中位数为 `1.66x`、p99 为 `5.31x`，且 power-of-two
   离散化使结果随少数通道跨档而非随 alpha 平滑变化。
7. alpha 0.50 的 non-PO2 GGUF FP32 直写原型已跑通。它从原始 BF16 checkpoint 出发，
   在 converter 提升到 FP32 后应用 requested scale，160 个 expert/shared gate-up 直接从
   F32 中间张量量化到 Q8_0_64，没有 BF16/F16 权重写回。
8. 解除 PO2 没有改善 Q8：non-PO2 的原始-base KLD 为 0.005557，高于 direct 的
   0.005339 和 PO2 alpha 0.50 的 0.005116；Same top-p 为 96.765%，三组 PPL
   排序仍不一致。自身 mixed-F32 base 下 KLD 为 0.005319，也没有显示稳定收益。
9. mixed-F32 未量化模型相对原始 F16 仍有 0.002207 KLD，与 PO2 alpha 0.50 F16 的
   0.002177 接近。这排除了“主要由 BF16 scale 写回或 PO2 离散化导致退化”的假设；
   剩余差异来自浮点重参数化计算漂移，以及 weight-only Q64 对重分布权重的响应。

## 2. 环境与输入

### 2.1 软件和硬件

| 项目 | 值 |
| --- | --- |
| Host | `gpu05` |
| Kernel | Linux `6.8.0-136-generic` x86_64 |
| Python | `3.14.6` |
| PyTorch | `2.9.1+cu128` |
| Transformers | `5.5.1` |
| CUDA runtime | `12.8` |
| GPU | NVIDIA H200 NVL，143771 MiB |
| llama.cpp commit | `2ba9773d040e5605adae97e1d0139f712659fd26` |
| Build | Release，CUDA arch 90，`GGML_CUDA=ON`，`GGML_USE_REEX_Q64=ON` |

使用的 binary 及 SHA-256：

| Binary | SHA-256 |
| --- | --- |
| `build_cuda_q64/bin/llama-quantize` | `ea46a44ddbd7f4b743a9db482d3105f2dcb6a8f13c9def8a4621652fce3063c5` |
| `build_cuda_q64/bin/llama-perplexity` | `067533dae4fa178ebcaf074b31b0a57db74f4affd427e1f1780272a7a73076e2` |

### 2.2 模型与数据

原始多模态 checkpoint：
`/mnt/data1/share/models/Qwen/Qwen3.5-35B-A3B`。SmoothQuant 只加载 text tower，
没有加载或导出 vision/mmproj/mtp。

| 输入 | 路径 | SHA-256 |
| --- | --- | --- |
| PileVal calibration | `/mnt/data1/share/datasets/model_evaluation/pile_val/pile_val_backup.jsonl` | `ef166b20b6f6ed74dd92901ea378666e251a9125e1b53e18e98831984e096540` |
| WikiText-2 raw test | `/mnt/data1/share/datasets/model_evaluation/wikitext-2-raw/wiki.test.raw` | `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08` |
| MBPP prompt-only raw | `/mnt/data1/share/datasets/model_evaluation/mbpp-raw/mbpp.test.raw` | `c0903ca6a73af929ec53ee6d64266fdae8c8534a2c68dbcf0a558599d42faf11` |
| MATH500 prompt-only raw | `/mnt/data1/share/datasets/model_evaluation/math500-raw/math500.test.raw` | `503e96e31e25ada3f825375ef92c4da16f9e6244addcbfde1ef8edf102aac27d` |
| BF16 holdout | `llm_quant/smoothquant/data/qwen35_bf16_holdout.jsonl` | `d1ecbb1bf89125ac08fc0e1aa1a079507fbc3fdd48e68b00881c1cc982fd6c17` |

MBPP 和 MATH500 的 PPL 衡量 prompt 文本的语言模型拟合，不是 MBPP pass@k 或
MATH500 exact match。三份 PPL 文件均由 `llama-perplexity` 连续 tokenize，
只评测前 8 个 512-token chunks。BF16 holdout 包含 general、code、math、dialogue
四类共 162 个有效预测 token，与 PileVal 没有 exact-text overlap；渲染后 SHA-256 为
`9aefcd75a8f88df8c3633224b860e72618390efdc30ab0f5d081dcf02ca5af8e`。

## 3. 模型结构与处理范围

Qwen3.5-35B-A3B 的 text tower 有 40 个 decoder block、hidden size 2048、30 个
linear-attention layer 和 10 个 full-attention layer。每层有 256 个 routed expert，
每 token 选择 8 个 routed expert，并有一个 shared expert；expert intermediate size
为 512。

正式方案为 MoE-only smoothing：

| 模块 | 数量 | SmoothQuant 操作 | 最终 GGUF |
| --- | ---: | --- | --- |
| Token embedding | 1 | 不处理 | F16 |
| Attention norm 与 full/linear attention 输入投影 | 40 组 | 不处理 | norm F32，线性权重目标 Q64 |
| Attention output / linear-attention output | 40 | 不处理 | 目标 Q64 |
| `post_attention_layernorm` | 40 | 按 scale 除有效 gamma `1 + weight`；以 FP32 offset 保存 | F32 |
| Routed expert gate/up | 80 个逻辑投影，HF 为 40 个 3D `gate_up_proj` | 输入通道乘相同 scale | 目标 Q64 |
| Routed expert down | 40 个 3D 权重 | 不平滑 | 目标 Q64 |
| Shared expert gate/up | 80 | 输入通道乘相同 scale | 目标 Q64 |
| Shared expert down | 40 | 不平滑 | 目标 Q64 |
| Router `mlp.gate` | 40 | 乘相同输入通道补偿 scale；不进入 `w_max` | F32 |
| Shared expert gate | 40 | 乘相同输入通道补偿 scale；不进入 `w_max` | F32 |
| Final norm | 1 | 不处理 | F32 |
| Output `lm_head` | 1 | 不处理 | F16 |

scale 的统计和公式计算使用 FP32。正式应用的 scale 为
`2 ** round(log2(requested_scale))`。这使 BF16/F16 权重侧的乘法成为二进制指数移动，
避免一般实数乘法的额外写回舍入。六档 applied scale 总范围如下：alpha 0.50 为
2 到 32，0.60 为 1 到 32，0.70/0.75/0.80 为 0.5 到 32，0.85 为 0.25 到 64。

HF 保存不是把原始 checkpoint 整体转换成 FP32。每个正式 HF 产物只有 40 个
`post_attention_layernorm.weight` 为 FP32，共 81920 个标量；所有其他参数均为 BF16。

每个 F16 GGUF 有 733 个张量：432 个 F16、301 个 F32。每个量化 GGUF 有：

| 类型 | 张量数 |
| --- | ---: |
| 目标 `Q8_0_64` 或 `Q4_0_64` | 430 |
| F16 embedding/output | 2 |
| F32 norm/router/辅助张量 | 301 |

## 4. Formal calibration 与 HF 验证

### 4.1 Coverage 与 cache

校准策略固定为 minimum 512、maximum 2048、sequence length 512，并要求每个
layer-expert pair 至少命中一次。实际在 512 samples 时即满足：

| 指标 | 结果 |
| --- | ---: |
| Actual samples | 512 |
| Total layer-expert pairs | 10240 |
| Covered pairs | 10240 |
| Missing pairs | 0 |
| Per-layer coverage | 40/40 层均为 100% |
| Hit count min | 38 |
| Hit count p10 | 1961.9 |
| Hit count median | 5094 |
| Hit count max | 42350 |
| Stop reason | `minimum_samples_and_full_coverage` |

alpha 被排除在 cache key 外。alpha 0.80 产生完整 cache；其余五档均从原始
checkpoint 重新加载并复用同一个 complete cache，没有在已平滑模型上二次平滑。

### 4.2 正式 BF16 等价性

这项侧验直接重载六个正式 HF 目录，并严格验证每档 40 个 MoE norm 为 FP32、其余参数
为 BF16。reference 是原始 BF16 text tower。

| Alpha | Logits abs max/mean | Mean/maximum KLD | Same top-p | Router top-k position match | Finite logits |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0.50 | 0 / 0 | 0 / 0 | 100% (162/162) | 100% (51840/51840) | 全部 finite |
| 0.60 | 0 / 0 | 0 / 0 | 100% (162/162) | 100% (51840/51840) | 全部 finite |
| 0.70 | 0 / 0 | 0 / 0 | 100% (162/162) | 100% (51840/51840) | 全部 finite |
| 0.75 | 0 / 0 | 0 / 0 | 100% (162/162) | 100% (51840/51840) | 全部 finite |
| 0.80 | 0 / 0 | 0 / 0 | 100% (162/162) | 100% (51840/51840) | 全部 finite |
| 0.85 | 0 / 0 | 0 / 0 | 100% (162/162) | 100% (51840/51840) | 全部 finite |

HF fingerprint：

| Artifact | Fingerprint SHA-256 |
| --- | --- |
| 原始模型 | `c5b914989c064e37f1060588a600747663cf044e3c22b804178ac39ee25b9ee7` |
| alpha 0.50 text HF | `6adc5004dd7c7ee0fdcd5764c36c3832781bcc03c0e9b20f28492d53a0e82394` |
| alpha 0.60 text HF | `5ed32208e621b1c8e9d058fcf2c84dece40aa01b0fd17356f0a2508c6b20fbb9` |
| alpha 0.70 text HF | `8eff10f2d9d815588ab2bf13013bd9046aa2ca38553e1847eab77f4b88dad8b2` |
| alpha 0.75 text HF | `4483ea09614cda209650234888158cd902c8ac3f0d8f398221d02c9211ded72e` |
| alpha 0.80 text HF | `9a29e8f4bdde084ae290cc5a7ef6c4c4b6b91bc3a428a8769e12d2db79e95d20` |
| alpha 0.85 text HF | `ac98abda87f107596934eb3bd019cbfe940e0ffd586c3bf46986d952a3227368` |

### 4.3 F16 GGUF 前置等价性

量化前用 WikiText 前 8 chunks 将每档 F16 GGUF 与原始 F16 GGUF 的同一份 logits base
配对比较：

| Alpha | Mean PPL(Q) | Mean PPL(Q)/PPL(base) | Mean KLD | Same top-p |
| ---: | ---: | ---: | ---: | ---: |
| 0.50 | 6.098222 +/- 0.324783 | 0.998448 +/- 0.001674 | 0.002177 +/- 0.000127 | 97.843 +/- 0.322% |
| 0.60 | 6.110373 +/- 0.325799 | 1.000437 +/- 0.001711 | 0.002128 +/- 0.000133 | 97.941 +/- 0.314% |
| 0.70 | 6.095829 +/- 0.324648 | 0.998056 +/- 0.001658 | 0.002124 +/- 0.000141 | 98.039 +/- 0.307% |
| 0.75 | 6.088747 +/- 0.324117 | 0.996896 +/- 0.001723 | 0.002201 +/- 0.000126 | 98.039 +/- 0.307% |
| 0.80 | 6.111774 +/- 0.325768 | 1.000666 +/- 0.001621 | 0.002002 +/- 0.000106 | 98.284 +/- 0.288% |
| 0.85 | 6.101350 +/- 0.325112 | 0.998960 +/- 0.001640 | 0.002101 +/- 0.000129 | 98.529 +/- 0.267% |

各档 Mean PPL(base) 均为 `6.107703 +/- 0.324858`。因此 BF16 HF 保存/重载路径是
严格等价的；F16 GGUF 路径存在约 0.002 KLD 的数值差异，但没有显示 PPL 损坏。两类
数据不能混用：前者验证 Transformers mixed-dtype 重参数化，后者还包含 BF16 到 GGUF
F16、llama.cpp kernel 和计算顺序的变化。

## 5. 8-chunk PPL 与 KLD

PPL 和 Same top-p 列先列真实值及 stderr；PPL 括号内为相对同数据集 F16 baseline
的变化。主表 Mean KLD 相对同一个原始 WikiText F16 logits base。

| 量化格式 | 类别 | 非 expert 线性层 | expert | WikiText PPL | MBPP PPL | MATH500 PPL | Same top-p | Mean KLD |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| F16 baseline | 浮点 | F16 | routed/shared expert F16 | 6.1128 +/- 0.32586 (0%) | 4.0746 +/- 0.19263 (0%) | 2.6308 +/- 0.11058 (0%) | 100% (0%) | 0 (F16 自比) |
| Q8_0_64 direct | Q64 整数 | Q8_0_64，embedding/output F16 | Q8_0_64 | 6.1146 +/- 0.32534 (+0.029%) | 4.0758 +/- 0.19252 (+0.029%) | 2.7068 +/- 0.11695 (+2.889%) | 97.108 +/- 0.371% (-2.892%) | 0.005339 +/- 0.000344 |
| SmoothQuant Q8_0_64 (alpha=0.50) | Q64 整数 | Q8_0_64，attention 不平滑 | MoE-only 平滑后 Q8_0_64 | 6.1254 +/- 0.32739 (+0.206%) | 4.0726 +/- 0.19220 (-0.049%) | 2.6601 +/- 0.11154 (+1.114%) | 96.863 +/- 0.386% (-3.137%) | 0.005116 +/- 0.000248 |
| SmoothQuant Q8_0_64 (alpha=0.60) | Q64 整数 | Q8_0_64，attention 不平滑 | MoE-only 平滑后 Q8_0_64 | 6.0947 +/- 0.32403 (-0.296%) | 4.0679 +/- 0.19174 (-0.164%) | 2.6750 +/- 0.11429 (+1.680%) | 96.520 +/- 0.406% (-3.480%) | 0.006428 +/- 0.000637 |
| SmoothQuant Q8_0_64 (alpha=0.70) | Q64 整数 | Q8_0_64，attention 不平滑 | MoE-only 平滑后 Q8_0_64 | 6.1303 +/- 0.32672 (+0.286%) | 4.0695 +/- 0.19206 (-0.125%) | 2.6647 +/- 0.11219 (+1.289%) | 96.716 +/- 0.395% (-3.284%) | 0.005167 +/- 0.000260 |
| SmoothQuant Q8_0_64 (alpha=0.75) | Q64 整数 | Q8_0_64，attention 不平滑 | MoE-only 平滑后 Q8_0_64 | 6.1195 +/- 0.32589 (+0.110%) | 4.0658 +/- 0.19151 (-0.216%) | 2.6436 +/- 0.11103 (+0.487%) | 96.961 +/- 0.380% (-3.039%) | 0.006204 +/- 0.000800 |
| SmoothQuant Q8_0_64 (alpha=0.80) | Q64 整数 | Q8_0_64，attention 不平滑 | MoE-only 平滑后 Q8_0_64 | 6.1038 +/- 0.32525 (-0.147%) | 4.0657 +/- 0.19170 (-0.218%) | 2.7119 +/- 0.11730 (+3.083%) | 97.010 +/- 0.377% (-2.990%) | 0.006270 +/- 0.000607 |
| SmoothQuant Q8_0_64 (alpha=0.85) | Q64 整数 | Q8_0_64，attention 不平滑 | MoE-only 平滑后 Q8_0_64 | 6.1203 +/- 0.32560 (+0.123%) | 4.0714 +/- 0.19212 (-0.079%) | 2.6885 +/- 0.11438 (+2.193%) | 96.618 +/- 0.400% (-3.382%) | 0.005608 +/- 0.000343 |
| Q4_0_64 direct | Q64 整数 | Q4_0_64，embedding/output F16 | Q4_0_64 | 6.4607 +/- 0.34835 (+5.691%) | 4.1710 +/- 0.19998 (+2.366%) | 2.6607 +/- 0.10870 (+1.137%) | 88.775 +/- 0.699% (-11.225%) | 0.063047 +/- 0.002964 |
| SmoothQuant Q4_0_64 (alpha=0.50) | Q64 整数 | Q4_0_64，attention 不平滑 | MoE-only 平滑后 Q4_0_64 | 6.4527 +/- 0.34929 (+5.560%) | 4.1534 +/- 0.19890 (+1.934%) | 2.6767 +/- 0.11108 (+1.745%) | 88.971 +/- 0.694% (-11.029%) | 0.063500 +/- 0.003178 |
| SmoothQuant Q4_0_64 (alpha=0.60) | Q64 整数 | Q4_0_64，attention 不平滑 | MoE-only 平滑后 Q4_0_64 | 6.4529 +/- 0.34905 (+5.564%) | 4.1510 +/- 0.19854 (+1.875%) | 2.6597 +/- 0.10806 (+1.099%) | 88.333 +/- 0.711% (-11.667%) | 0.064715 +/- 0.003110 |
| SmoothQuant Q4_0_64 (alpha=0.70) | Q64 整数 | Q4_0_64，attention 不平滑 | MoE-only 平滑后 Q4_0_64 | 6.4251 +/- 0.34694 (+5.109%) | 4.1508 +/- 0.19826 (+1.870%) | 2.6342 +/- 0.10536 (+0.129%) | 88.284 +/- 0.712% (-11.716%) | 0.068612 +/- 0.003640 |
| SmoothQuant Q4_0_64 (alpha=0.75) | Q64 整数 | Q4_0_64，attention 不平滑 | MoE-only 平滑后 Q4_0_64 | 6.4553 +/- 0.34796 (+5.603%) | 4.1694 +/- 0.19988 (+2.327%) | 2.7201 +/- 0.11394 (+3.394%) | 88.529 +/- 0.706% (-11.471%) | 0.071243 +/- 0.003824 |
| SmoothQuant Q4_0_64 (alpha=0.80) | Q64 整数 | Q4_0_64，attention 不平滑 | MoE-only 平滑后 Q4_0_64 | 6.5097 +/- 0.35072 (+6.493%) | 4.1803 +/- 0.20079 (+2.594%) | 2.7608 +/- 0.11943 (+4.941%) | 88.284 +/- 0.712% (-11.716%) | 0.072316 +/- 0.004081 |
| SmoothQuant Q4_0_64 (alpha=0.85) | Q64 整数 | Q4_0_64，attention 不平滑 | MoE-only 平滑后 Q4_0_64 | 6.5605 +/- 0.35628 (+7.324%) | 4.1591 +/- 0.19918 (+2.074%) | 2.6913 +/- 0.11188 (+2.300%) | 87.892 +/- 0.722% (-12.108%) | 0.072259 +/- 0.003744 |

### 5.1 阶段误差拆分

主表将所有 target 都与原始 F16 比较，因而同时包含 F16 GGUF 重参数化漂移和量化误差。
下表另将每个 Q64 模型与同 alpha 的 F16 GGUF logits base 比较；“自身 F16 KLD”更接近
量化新增误差，但 KLD 不是可直接相加的线性量。

| Alpha | F16 对原始 KLD | Q8 对原始 KLD | Q8 对自身 F16 KLD | Q4 对原始 KLD | Q4 对自身 F16 KLD |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 0.002177 | 0.005116 | 0.005164 | 0.063500 | 0.063445 |
| 0.60 | 0.002128 | 0.006428 | 0.006272 | 0.064715 | 0.064379 |
| 0.70 | 0.002124 | 0.005167 | 0.005162 | 0.068612 | 0.068938 |
| 0.75 | 0.002201 | 0.006204 | 0.006055 | 0.071243 | 0.071653 |
| 0.80 | 0.002002 | 0.006270 | 0.006197 | 0.072316 | 0.072281 |
| 0.85 | 0.002101 | 0.005608 | 0.005399 | 0.072259 | 0.074178 |

alpha 0.85 Q8 的表观差距从对原始 F16 的 `1.050x direct` 缩小为对自身 F16 的
`1.011x direct`，说明原先差距大部分来自 F16 路径漂移。alpha 0.80 Q8 以及大多数 Q4
在自身-base 下仍明显高于 direct，不能用 F16 漂移单独解释。

### 5.2 Scale 分布与 MoE 共用 scale

power-of-two 后 applied scale 的主要分布如下。`4/8` 列给 81920 个 MoE 输入通道中
scale 为 4 或 8 的数量；“与前档相同”是相邻 alpha 逐通道 applied scale 完全相同的比例。

| Alpha | Applied range | scale=4 | scale=8 | 与前档相同 |
| ---: | ---: | ---: | ---: | ---: |
| 0.50 | 2 .. 32 | 1045 | 79731 | - |
| 0.60 | 1 .. 32 | 3482 | 77339 | 96.501% |
| 0.70 | 0.5 .. 32 | 10161 | 70589 | 91.475% |
| 0.75 | 0.5 .. 32 | 22078 | 58637 | 85.311% |
| 0.80 | 0.5 .. 32 | 38754 | 41895 | 79.478% |
| 0.85 | 0.25 .. 64 | 51149 | 29270 | 84.280% |

在原始 40 层 routed/shared expert gate/up 权重上另做了只读极值统计：

| 指标 | 结果 |
| --- | ---: |
| Routed global max / 中位 routed expert max，median / p99 / max | 1.612 / 4.566 / 13.211 |
| Group global max / 每个 routed expert max，median / p99 / max | 1.660 / 5.310 / 23.482 |
| 每通道处于 routed max 90% 以内的 expert 比例，median | 1.172%（约 3/256） |
| Shared expert 支配 group global max 的 layer-channel pairs | 12389/81920 = 15.123% |

因此“一个 scale 被全部 experts 共用”确实产生折中：多数 expert-channel 的自身权重 max
显著低于决定 scale 的 group max。但在同一个 norm 输出进入 router、shared expert 和任意
被选 routed expert 的静态重参数化下，共用 scale 是保持数学等价所必需的。改成每 expert
独立 scale 需要 expert-specific activation 变换或运行时/kernel 支持，不能当作当前实现 bug
直接修改。

### 5.3 为什么会退化

1. **Weight-only 目标错配是主因。** SmoothQuant 原本通过把 activation outlier 转移到
   权重来帮助 activation quantization；本实验的 Q64 activation 仍为浮点，只量化权重。
   因此没有获得 activation 量化收益，却改变了每个 64-value weight block 内的通道分布。
   自身 F16 KLD 显示 alpha 0.80 Q8 和绝大多数 Q4 的量化新增误差仍高于 direct。
2. **原始 F16 比较混入约 0.002 KLD 漂移，但不是完整解释。** 它可解释 alpha 0.85 Q8
   的大部分表观差距，不能解释 alpha 0.80 Q8 或 Q4 的持续退化。
3. **MoE 共用 scale 放大了目标折中。** 每个通道通常只有少数 experts 接近 group max，
   但同一 scale 会改变 256 routed experts 的对应输入列。Q64 又按连续 64 个输入值做
   block quantization，少数通道的 scale 跨档会改变大量 expert block 的量化范围。
4. **Power-of-two 使 alpha 响应离散且非单调。** 0.50 到 0.60 有 96.5% 通道 scale
   相同，但 Q8 KLD 从 0.005116 跳到 0.006428；说明改变的少数通道比全局 range 更关键。
   六档 Q8/Q4 排序也都不随 alpha 单调。
5. **PileVal 域错配仍只是次要假设。** Formal calibration 已有 100% routing coverage，
   当前数据没有直接证明换校准域会改善 Q64；本轮保持校准数据不变，未混入第二个变量。

### 5.4 Corruption gates

已确认的 Q8 粗粒度门禁是逐数据集
`PPL(SQ) <= 1.10 * PPL(direct)`，且
`Mean KLD(SQ) <= 5 * Mean KLD(direct)`。

| Arm | WikiText PPL/direct | MBPP PPL/direct | MATH500 PPL/direct | KLD/direct | 结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| alpha 0.50 Q8 | 1.001766 | 0.999215 | 0.982747 | 0.958232 | 通过 |
| alpha 0.60 Q8 | 0.996745 | 0.998062 | 0.988252 | 1.203971 | 通过 |
| alpha 0.70 Q8 | 1.002568 | 0.998454 | 0.984447 | 0.967784 | 通过 |
| alpha 0.75 Q8 | 1.000801 | 0.997546 | 0.976651 | 1.162015 | 通过 |
| alpha 0.80 Q8 | 0.998234 | 0.997522 | 1.001884 | 1.174377 | 通过 |
| alpha 0.85 Q8 | 1.000932 | 0.998920 | 0.993239 | 1.050384 | 通过 |

将相同倍率仅作为 Q4 的附加损坏检查时，六档也通过：

| Arm | WikiText PPL/direct | MBPP PPL/direct | MATH500 PPL/direct | KLD/direct |
| --- | ---: | ---: | ---: | ---: |
| alpha 0.50 Q4 | 0.998762 | 0.995780 | 1.006013 | 1.007185 |
| alpha 0.60 Q4 | 0.998793 | 0.995205 | 0.999624 | 1.026456 |
| alpha 0.70 Q4 | 0.994490 | 0.995157 | 0.990040 | 1.088267 |
| alpha 0.75 Q4 | 0.999164 | 0.999616 | 1.022325 | 1.129998 |
| alpha 0.80 Q4 | 1.007584 | 1.002230 | 1.037622 | 1.147017 |
| alpha 0.85 Q4 | 1.015447 | 0.997147 | 1.011501 | 1.146113 |

所有纳入统计的正式 PPL/KLD 日志均无 NaN、traceback 或计算错误。llama.cpp 为 EOG token
打印的 `logit bias = -inf` 是预期 mask，不是数值异常。连续批量启动评测时曾因 CUDA
显存延迟到父 shell 退出才回收而出现两次加载 OOM；失败日志被保留，随后每项使用独立
exec 重跑成功，正式数值来自 `-rerun.log`，不使用失败日志。

### 5.5 当前可下的结论

- Q8：alpha 0.50/0.70 的 KLD 略低于 direct，但 Same top-p 均低于 direct，PPL 排序
  跨数据集不一致且变化远小于 stderr；其余四档 KLD 高于 direct。不能宣称 Q8 稳定收益。
- Q4：alpha 0.50 基本回到 direct，其他档位随 alpha 总体变差但并非严格单调。没有证据
  支持 Q4 默认启用 SmoothQuant。
- BF16 HF 严格等价说明公式、模块补偿、混合精度保存和 router 路径实现正确。量化后的
  差异反映 weight-only Q64 对重分布后权重的响应，不应倒推出 BF16 实现错误。
- 当前只有前 8 chunks。按暂停审核点 2 的边界，不扩到 256 chunks 或完整数据集，
  也不执行 alpha 定档。

## 6. 可复现命令

### 6.1 Formal calibration 与 HF 导出

alpha 0.80 首次生成 formal cache；其余档位均使用 `--reuse_act_scales`，且每次
exporter 都重新加载原始 checkpoint：

```bash
python llm_quant/smoothquant/scripts/export_smoothquant_hf.py \
  --model_path /mnt/data1/share/models/Qwen/Qwen3.5-35B-A3B \
  --output_dir /home/chengxing.zou.srv/sq_exp/qwen35-smoothquant/formal/alpha0.80/hf \
  --alpha 0.80 --calibration-mode formal \
  --calib_data /mnt/data1/share/datasets/model_evaluation/pile_val/pile_val_backup.jsonl \
  --device cuda:0 \
  --act_scales_cache /home/chengxing.zou.srv/sq_exp/qwen35-smoothquant/formal/calibration/act_scales.pt

for SQ_ALPHA in 0.50 0.60 0.70 0.75 0.85; do
  python llm_quant/smoothquant/scripts/export_smoothquant_hf.py \
    --model_path /mnt/data1/share/models/Qwen/Qwen3.5-35B-A3B \
    --output_dir /home/chengxing.zou.srv/sq_exp/qwen35-smoothquant/formal/alpha$SQ_ALPHA/hf \
    --alpha "$SQ_ALPHA" --calibration-mode formal \
    --calib_data /mnt/data1/share/datasets/model_evaluation/pile_val/pile_val_backup.jsonl \
    --device cuda:0 \
    --act_scales_cache /home/chengxing.zou.srv/sq_exp/qwen35-smoothquant/formal/calibration/act_scales.pt \
    --reuse_act_scales
done
```

### 6.2 GGUF 转换与量化

```bash
python convert_hf_to_gguf.py <HF_DIR> \
  --outtype f16 --outfile <MODEL_F16_GGUF>

./build_cuda_q64/bin/llama-quantize \
  --token-embedding-type f16 \
  --output-tensor-type f16 \
  --leave-output-tensor \
  <MODEL_F16_GGUF> <MODEL_Q64_GGUF> <Q8_0_64_OR_Q4_0_64>
```

量化命令没有使用 `--pure`。baseline 和六档 alpha、Q8 和 Q4 均使用同一个 binary
和相同 flags。

### 6.3 PPL 与 KLD

```bash
./build_cuda_q64/bin/llama-perplexity \
  -m <MODEL_GGUF> -f <DATASET_RAW> \
  -c 512 --chunks 8 -ngl 99

./build_cuda_q64/bin/llama-perplexity \
  -m <BASELINE_F16_GGUF> -f <WIKITEXT_RAW> \
  -c 512 --chunks 8 -ngl 99 \
  --kl-divergence-base <WIKI_F16_BASE_KLD>

./build_cuda_q64/bin/llama-perplexity \
  -m <TARGET_GGUF> -f <WIKITEXT_RAW> \
  -c 512 --chunks 8 -ngl 99 \
  --kl-divergence-base <WIKI_F16_BASE_KLD> --kl-divergence
```

同一份 `wiki-f16-base.kld` 供 12 个量化 target 和六个 F16 target 复用；另外每档
生成一份自身 F16 base，用于拆分量化新增误差。所有 PPL 和 KLD target 的
`ctx/chunks` 完全一致。

## 7. Artifact 与验证状态

正式 artifact 根目录：
`/home/chengxing.zou.srv/sq_exp/qwen35-smoothquant/formal`。

完整 SHA-256 清单位于 `formal/SHA256SUMS`：

| Artifact | SHA-256 |
| --- | --- |
| baseline F16 | `f6ca4332293efec65e39758afadeffc6f47155ee319171ef64e379c805c78b32` |
| direct Q8_0_64 | `ae9e8bfe26214e7d958754c014a87c5b8adc5fd3d3505564c6f91eaecdaa668a` |
| direct Q4_0_64 | `dbd0188fe7c548dcc1deef61e37efae4e658a847a88d59033078a1343ae8b6c1` |
| alpha 0.50 F16 | `534b4ccb82aaf51b58ad5f387811e81dc45ea6ad34d6ae5977bb0272ffadf1a0` |
| alpha 0.50 Q8_0_64 | `9825e019f27d772e84946151c2ae0970d8c42bb6b10b306c97cc16e3bf4b04ad` |
| alpha 0.50 Q4_0_64 | `84611dba3b5e09c2d6d17b6f6b1574f25cb05f4f56afcef29670739acd90a9b9` |
| alpha 0.60 F16 | `3b74d6d31c54b526dc7127068d10c334e58ff829ac9dd6355f6ed67c69aedfca` |
| alpha 0.60 Q8_0_64 | `28130c7c5e81fccb3eac5912178ee3efb963c108e68ab477e0b5860616ff4d39` |
| alpha 0.60 Q4_0_64 | `d040905a1404c0b09fa1104cb3da35079bbfd9ef17e38707e68351c80a27a3c8` |
| alpha 0.70 F16 | `952b6452b2fa432a45e0b5d35df9ed45cbda3175c6506d06901e3ebaaf9188c7` |
| alpha 0.70 Q8_0_64 | `40278638451bb701002118a8d306e7c21eab12a49f6b712975940a2d69c8fe1e` |
| alpha 0.70 Q4_0_64 | `e7e6fa7cbdf06136c315dee3192a97c65348186e3d79ce37be5c9b4d5ff1ed2f` |
| alpha 0.75 F16 | `8ff2e2411901648f8476de875f38b019d858bbfbd67d3c90b8e57a1676a01bcf` |
| alpha 0.75 Q8_0_64 | `3cad194f0b1c97b6891fb03de5234f3eca78897d7c9ce3482f2d81e3690e2cc2` |
| alpha 0.75 Q4_0_64 | `fada357b4632ea5ff88c32b83b420c27c50c5d9f89134c3c47d5f688f02ec6c7` |
| alpha 0.80 F16 | `6596b0e765fcfab154f370c1df18aa6ba13fc22c7e580b2adb66bf0384efc980` |
| alpha 0.80 Q8_0_64 | `75c4a6750b7b7960180489571032b2b34325855ea8c120e74511b4066605b512` |
| alpha 0.80 Q4_0_64 | `bdd87a0e07dc9a2fa24d1378679bd42134ecd629743a72c38784d522782b93b9` |
| alpha 0.85 F16 | `397b78d3790db08d867a7520b6528ff85420fdbdf24a7e8bc0598b2176c41a2c` |
| alpha 0.85 Q8_0_64 | `905bf6cbc0641c1f799c90fc32f546d169c1a2aafd286b1771696ba463e332f5` |
| alpha 0.85 Q4_0_64 | `ee861174c98648b0958b756453eb892c88826ca0cab34c75c79a218afd924163` |
| WikiText F16 KLD base | `000b330fe29bd560249142ea59bf7acded9f130d6e7d888ec6dc7def3d860c44` |
| Formal activation cache | `45410d8f9a278d2113f2bdd2022345aabce1682e55cd3cc93eace7f89106fb54` |

诊断与阶段拆分 artifact：

| Artifact | SHA-256 |
| --- | --- |
| Alpha 0.50 own F16 KLD base | `9656b61faae2dd97498eb757a2c5f74dd16edb33f72a1d75025267f1a47c1414` |
| Alpha 0.60 own F16 KLD base | `f9081b5b2fd0563bc277e6a803ffc93b44955f7fce1cfff3eaeb719ec79529da` |
| Alpha 0.70 own F16 KLD base | `33cdb3f73812d31f862e33fad9aabcf45822811546ee84c797b2c1ac5e4fc9e5` |
| Alpha 0.75 own F16 KLD base | `90b2e173cbe3ecfd3b6fc6d00dcaf5c3399f06949e137a23df7e282682904246` |
| Expanded BF16 equivalence JSON | `52970d506efef20b09169a8b0b56c1a5b4bc4ad94c9e93777cc7dfd5c478de30` |
| Applied scale histograms JSON | `aaac3429b4465d683ad8061cfbb272b7d48027aefb66ed08e39c3dfabcfa3fdb` |
| Expert scale dominance JSON | `cade8d194f0795492340fa1971d95b3932a53caa1db8effd96443e9b462a830d` |


本轮代码验证：

```text
61 passed, 1 xfailed, 2 expected warnings
compileall passed
git diff --check passed
```

`xfail` 是已记录的普通 BF16 offset-one norm 写回无法保证 router top-k 的反例；
正式 power-of-two + 40 个 FP32 norm offset 路径的真实 HF 侧验为 100% router top-k。

本轮是用户在暂停审核点 2 后明确授权的 alpha 扩展。仍未运行超过 8 chunks 的评测，
未选择 alpha，未提交 commit。

## 8. Non-PO2 + GGUF FP32 直写诊断（alpha 0.50）

### 8.1 目的与实现边界

本实验只改变 scale 的应用和中间写回路径，用于检验 BF16/F16 写回与 PO2 离散化是否
掩盖 Q8_0_64 收益。模型、formal activation cache、alpha、MoE-only 模块范围、Q64
binary、数据和 ctx=512, chunks=8 均保持不变。

原型脚本为
llm_quant/smoothquant/scripts/prototype_qwen35_nonpo2_gguf.py。它运行时只 monkeypatch
Qwen3_5MoeTextModel，没有修改通用 convert_hf_to_gguf.py：

1. 从原始 14 个 BF16 safetensors shard 和正式 cache 计算 requested scale，不做 PO2 round。
2. converter 将源 BF16 lazy tensor 提升为 FP32 后，再对 40 层执行 norm 除 scale，
   routed/shared gate-up、router 和 shared router 乘 scale。
3. routed/shared gate-up 的 160 个中间 GGUF tensor 强制为 F32；随后由
   llama-quantize 直接量化为 Q8_0_64。
4. attention、expert down、embedding/output 和其他 tensor 沿用 stock converter 策略。
5. converter 结束时断言恰好变换 280 个补偿 tensor、强制 160 个 tensor 为 F32。

alpha 0.50 的 81920 个 scale 统计：

| 指标 | 值 |
| --- | ---: |
| Layers | 40 |
| Requested scale min / max / mean | 1.530640 / 30.580069 / 8.356503 |
| 非 PO2 channels | 81083 / 81920 = 98.978% |
| Scale manifest 生成耗时 | 10.9 s |

### 8.2 GGUF 与运行时门禁

| 阶段 | Tensor dtype 分布 | 关键断言 |
| --- | --- | --- |
| mixed-F32 GGUF | 461 F32 + 272 F16 = 733 | 160 gate/up F32；120 norm/router F32；expert down/attention 保持 F16 |
| Q8_0_64 GGUF | 430 Q8_0_64 + 301 F32 + 2 F16 = 733 | 160 gate/up 已量化；norm/router F32；embedding/output F16 |

mixed-F32 GGUF 为 112494082624 bytes，转换耗时 114.57 s。Q8_0_64 GGUF 为
36806023424 bytes，量化耗时 158.51 s。量化日志明确显示 gate/up 从 F32 直接
converting to q8_0_64，中间没有 BF16/F16 materialization。

原型 self-test、py_compile、LazyTorchTensor 广播实测和 GGUFReader dtype 断言均
通过。llama-perplexity --check-tensors 成功加载并检查 mixed-F32 模型；Q8 模型完整
offload 41/41 层并执行 4096 tokens。正式日志无 NaN、traceback 或计算错误；EOG token
的 logit bias = -inf 是预期 mask。

### 8.3 PPL 与原始 F16 base KLD

| Arm | WikiText PPL | MBPP PPL | MATH500 PPL | Mean KLD vs 原始 F16 | Same top-p |
| --- | ---: | ---: | ---: | ---: | ---: |
| F16 baseline | 6.1128 +/- 0.32586 | 4.0746 +/- 0.19263 | 2.6308 +/- 0.11058 | 0 | 100% |
| Q8_0_64 direct | 6.1146 +/- 0.32534 | 4.0758 +/- 0.19252 | 2.7068 +/- 0.11695 | 0.005339 +/- 0.000344 | 97.108 +/- 0.371% |
| PO2 alpha 0.50 Q8 | 6.1254 +/- 0.32739 | 4.0726 +/- 0.19220 | 2.6601 +/- 0.11154 | 0.005116 +/- 0.000248 | 96.863 +/- 0.386% |
| Non-PO2 mixed-F32 | 6.1197 +/- 0.32635 | - | - | 0.002207 +/- 0.000120 | 97.941 +/- 0.314% |
| Non-PO2 Q8 | 6.1227 +/- 0.32631 | 4.0692 +/- 0.19189 | 2.6802 +/- 0.11533 | 0.005557 +/- 0.000464 | 96.765 +/- 0.392% |

相对 direct，non-PO2 Q8 的 WikiText/MBPP/MATH500 PPL 分别为
1.001330x / 0.998381x / 0.990173x，KLD 为 1.040831x。相对 PO2 alpha 0.50，
三组 PPL 分别为 0.999556x / 0.999165x / 1.007556x，KLD 为 1.086200x。
变化方向跨数据集不一致，且 PPL 差异远小于 stderr。

### 8.4 阶段误差拆分

| Target / 配对 base | Mean KLD | Same top-p |
| --- | ---: | ---: |
| PO2 alpha 0.50 F16 / 原始 F16 | 0.002177 +/- 0.000127 | 97.843 +/- 0.322% |
| Non-PO2 mixed-F32 / 原始 F16 | 0.002207 +/- 0.000120 | 97.941 +/- 0.314% |
| Q8 direct / 原始 F16 | 0.005339 +/- 0.000344 | 97.108 +/- 0.371% |
| PO2 alpha 0.50 Q8 / 自身 F16 | 0.005164 +/- 0.000257 | 96.814 +/- 0.389% |
| Non-PO2 Q8 / 自身 mixed-F32 | 0.005319 +/- 0.000446 | 96.225 +/- 0.422% |

KLD 不能线性相减，但这组配对可区分误差阶段：

1. 如果 BF16/F16 scale 写回或 PO2 是主要退化原因，FP32 non-PO2 路径应显著降低
   原始-base 与自身-base KLD；实际没有发生。
2. mixed-F32 的 0.002207 说明即使权重全程 F32，重参数化仍会改变浮点乘加的舍入路径，
   并通过 router/专家选择敏感性累积；它与 PO2 F16 的 0.002177 基本相同。
3. non-PO2 Q8 的自身-base KLD 为 direct 的 0.996254x，仅低 0.4%；同时它是 PO2
   alpha 0.50 自身-base KLD 的 1.030016x。8 chunks 下不能视为稳定收益。
4. 结果继续支持 weight-only 目标错配：activation 不量化，requested per-channel scale
   只重排了每个 64-value weight block 的动态范围，没有获得 activation quantization 收益。

因此，不建议为了当前 Q8_0_64 weight-only 路径将“non-PO2 + gate/up F32 中间 GGUF”
推广为默认实现。这个实验否定的是当前 per-channel、全专家共用 scale 的方案；它不否定
后续单独研究与 Q64 block 边界对齐的 per-block64 目标，但两者不能混为同一实现。

### 8.5 可复现命令

    python llm_quant/smoothquant/scripts/prototype_qwen35_nonpo2_gguf.py --model-path /mnt/data1/share/models/Qwen/Qwen3.5-35B-A3B --act-scales-cache /home/chengxing.zou.srv/sq_exp/qwen35-smoothquant/formal/calibration/act_scales.pt --alpha 0.50 --scale-manifest /home/chengxing.zou.srv/sq_exp/qwen35-smoothquant/formal/nonpo2-fp32-direct/alpha0.50/requested-scales.pt --prepare-scales-only --device cuda:0

    python llm_quant/smoothquant/scripts/prototype_qwen35_nonpo2_gguf.py --model-path /mnt/data1/share/models/Qwen/Qwen3.5-35B-A3B --act-scales-cache /home/chengxing.zou.srv/sq_exp/qwen35-smoothquant/formal/calibration/act_scales.pt --alpha 0.50 --scale-manifest /home/chengxing.zou.srv/sq_exp/qwen35-smoothquant/formal/nonpo2-fp32-direct/alpha0.50/requested-scales.pt --outfile /home/chengxing.zou.srv/sq_exp/qwen35-smoothquant/formal/nonpo2-fp32-direct/alpha0.50/model-mixed-f32.gguf

    ./build_cuda_q64/bin/llama-quantize --token-embedding-type f16 --output-tensor-type f16 --leave-output-tensor model-mixed-f32.gguf model-Q8_0_64.gguf Q8_0_64

    ./build_cuda_q64/bin/llama-perplexity -m model-Q8_0_64.gguf -ngl 99 -f <DATASET_RAW> -c 512 --chunks 8

    ./build_cuda_q64/bin/llama-perplexity -m model-Q8_0_64.gguf -ngl 99 -f <WIKITEXT_RAW> -c 512 --chunks 8 --kl-divergence-base <WIKI_F16_BASE_KLD> --kl-divergence

原型 SHA-256 为 3823f749a41b8282ec0bd57a0904f98676285c71dd960803fbaadd779a369257；
requested scale manifest SHA-256 为
c5bdaff11e26a25176f527c42731424445b58ebb97b4671ab4d497442d6d7340；最终
non-PO2 Q8_0_64 GGUF SHA-256 为
cbdd55ea21d35d540a9022e9998b7a6d6a5dc770115e2562169c4d9ab0312e5f。

### 8.6 清理与审核边界

2026-08-07 删除了已被 formal 实验替代的 alpha 0.80/0.85 smoke HF 目录，释放约
130 GB；保留 smoke/evaluation 诊断 JSON 和 smoke cache。non-PO2 最终 Q8、manifest、
sidecar 与全部日志继续保留。mixed-F32 中间 GGUF 在完成全部验证、固化报告后已删除，
释放 112494082624 bytes；可由原模型、formal cache 和 manifest 在约两分钟内重建。

本节仍严格停在暂停审核点 2 的 chunks=8 范围：未扩展到 256 chunks，未搜索更多
non-PO2 alpha，未选择最终 alpha，也未提交 commit。

<!-- === REEX_SMOOTHQUANT END === -->
