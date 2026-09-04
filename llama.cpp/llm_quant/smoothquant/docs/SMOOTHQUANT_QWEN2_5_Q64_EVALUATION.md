<!-- === REEX_SMOOTHQUANT BEGIN: Qwen2.5-7B-Instruct Q64 evaluation === -->

# SmoothQuant + Q64 评测报告

**模型**：Qwen2.5-7B-Instruct
**实现基线**：llama.cpp `e237d89`
**环境**：`quant-gru-cuda128`，NVIDIA GeForce RTX 5090
**评测日期**：2026-08-05

这里的 Q64 指以 64 个元素为 block 的 `Q8_0_64`、`Q4_K_64`、`Q4_0_64` 和
`Q4_1_64`，不是 64-bit 整数。所有结论都以 **FP16 为唯一 baseline**；未经
SmoothQuant 的 direct quant 只是各量化格式的参考组。

## 1. 综合评测结果

### 1.1 测试集与输入参数

PPL 使用三份固定的 prompt-only 文本输入：

| 测试集   | 原始数据与渲染方式                                                         |   评测规模 | 渲染文件 SHA-256                                                     |
| -------- | -------------------------------------------------------------------------- | ---------: | -------------------------------------------------------------------- |
| WikiText | WikiText-2 raw test，不做额外渲染                                          | 583 chunks | `bfe9eb16ab9987fb88bde4ea9a30a00f2a45db01dfc14bad78d05325789c4f12` |
| MBPP     | MBPP test 500 条，只拼接`text` 字段，样本间用三个换行分隔                |  15 chunks | `a228ec48021e6e6f45fdaa4c4f4097ad05b0c3aaa2604d4375d4951ef966ae2d` |
| MATH500  | HuggingFaceH4/MATH-500，commit`6e4ed1a`，500 条，只拼接 `problem` 字段 |  69 chunks | `ff866ccf4527c45a6ae426d61d17701024ada64cab5ed4d8ee839637145913d1` |

MBPP 和 MATH500 的结果衡量输入 prompt 的语言模型 PPL，不是 MBPP pass@k 或
MATH500 exact-match 准确率。三份文件都由 `llama-perplexity` 连续 tokenize 后按
512 token 切分，所有模型复用完全相同的文本和 chunk 范围。

SmoothQuant 使用 pile-val 校准集，取 512 条样本，每条独立 tokenize 并截断到
512 token，测试 `alpha=0.85` 和 `alpha=0.80`。标准实验入口和关键参数为：

```bash
python llm_quant/smoothquant/scripts/run_smoothquant_experiment.py \
  --model_path /home/zcx/sq_exp/models/Qwen2.5-7B-Instruct \
  --output_dir /home/zcx/sq_exp/runs/pileval-alpha0.85 \
  --calib_data /mnt/data8t/share/datasets/model_evaluation/pile_val_backup.jsonl \
  --ppl_dataset /home/zcx/sq_exp/data/wiki.test.raw \
  --alpha 0.85 --n_samples 512 --seqlen 512 --device cuda:0 \
  --quant-type Q4_K_64
```

其他组只替换 `--alpha` 和 `--quant-type`，其余参数保持一致。

模型先导出为 FP16 GGUF，再调用原有 quantizer；Q4 实验没有使用 `--pure`，当前
标准命令也不再加入该参数：

```bash
./build_cuda_q64/bin/llama-quantize \
  --token-embedding-type f16 \
  --output-tensor-type f16 \
  --leave-output-tensor \
  <model-f16.gguf> <model-quant.gguf> <QUANT_TYPE>

./build_cuda_q64/bin/llama-perplexity \
  -m <model.gguf> -f <dataset.raw> -c 512 --chunks -1 -ngl 99
```

Same top-p 和 Mean KLD 使用 WikiText-2 前 256 个 chunk，在相同的 65,280 个
token 位置与 FP16 保存的概率分布逐 token 配对比较。19 GB FP16 基准只生成一次，
所有格式共同复用：

```bash
./build_cuda_q64/bin/llama-perplexity \
  -m model-f16.gguf -f wiki.test.raw -c 512 --chunks 256 -ngl 99 \
  --kl-divergence-base f16.logits.kld

./build_cuda_q64/bin/llama-perplexity \
  -m model-quant.gguf -f wiki.test.raw -c 512 --chunks 256 -ngl 99 \
  --kl-divergence-base f16.logits.kld --kl-divergence
```

### 1.2 结果

PPL 和 Same top-p 先列真实值及 stderr，括号内是相对各数据集 FP16 baseline 的
变化。Mean KLD 是相对 FP16 概率分布的散度；FP16 与自身的 KLD 为 0，不能计算
相对百分比，因此该列只列真实值。Qwen2.5-7B-Instruct 是 dense 模型，没有 expert。

| 量化格式                       | 类别     | 非 expert 线性层            | expert              |                 WikiText PPL |                     MBPP PPL |                  MATH500 PPL |                   Same top-p |             Mean KLD |
| ------------------------------ | -------- | --------------------------- | ------------------- | ---------------------------: | ---------------------------: | ---------------------------: | ---------------------------: | -------------------: |
| FP16 baseline                  | 浮点     | FP16                        | 不适用（无 expert） |      7.9197 ± 0.05626（0%） |      4.5297 ± 0.17421（0%） |      2.6662 ± 0.03779（0%） |                   100%（0%） |       0（FP16 自比） |
| Q8_0_64 direct                 | Q64 整数 | Q8_0_64（`lm_head` FP16） | 不适用（无 expert） | 7.9262 ± 0.05630（+0.082%） | 4.5349 ± 0.17460（+0.115%） | 2.6705 ± 0.03786（+0.161%） |  97.374 ± 0.063%（-2.626%） | 0.001944 ± 0.000015 |
| SmoothQuant Q8_0_64（α=0.85） | Q64 整数 | Q8_0_64（`lm_head` FP16） | 不适用（无 expert） | 7.9191 ± 0.05625（-0.008%） | 4.5369 ± 0.17464（+0.159%） | 2.6708 ± 0.03793（+0.173%） |  97.655 ± 0.059%（-2.345%） | 0.001612 ± 0.000012 |
| SmoothQuant Q8_0_64（α=0.80） | Q64 整数 | Q8_0_64（`lm_head` FP16） | 不适用（无 expert） | 7.9206 ± 0.05625（+0.011%） | 4.5349 ± 0.17452（+0.115%） | 2.6648 ± 0.03772（-0.053%） |  97.669 ± 0.059%（-2.331%） | 0.001583 ± 0.000011 |
| Q4_K_64 direct                 | Q64 整数 | Q4_K_64（`lm_head` FP16） | 不适用（无 expert） | 8.3150 ± 0.06028（+4.991%） | 4.7697 ± 0.18800（+5.298%） | 2.8293 ± 0.04108（+6.117%） | 88.523 ± 0.125%（-11.477%） | 0.060900 ± 0.000517 |
| SmoothQuant Q4_K_64（α=0.85） | Q64 整数 | Q4_K_64（`lm_head` FP16） | 不适用（无 expert） | 8.2994 ± 0.05989（+4.794%） | 4.7260 ± 0.18382（+4.334%） | 2.8223 ± 0.04116（+5.855%） | 88.938 ± 0.123%（-11.062%） | 0.056739 ± 0.000476 |
| SmoothQuant Q4_K_64（α=0.80） | Q64 整数 | Q4_K_64（`lm_head` FP16） | 不适用（无 expert） | 8.2655 ± 0.05945（+4.366%） | 4.6538 ± 0.17776（+2.740%） | 2.8312 ± 0.04147（+6.189%） | 89.269 ± 0.121%（-10.731%） | 0.054734 ± 0.000465 |
| Q4_0_64 direct                 | Q64 整数 | Q4_0_64（`lm_head` FP16） | 不适用（无 expert） | 8.2272 ± 0.05865（+3.883%） | 4.8223 ± 0.18662（+6.460%） | 2.7960 ± 0.03993（+4.868%） | 87.551 ± 0.129%（-12.449%） | 0.071255 ± 0.000567 |
| SmoothQuant Q4_0_64（α=0.85） | Q64 整数 | Q4_0_64（`lm_head` FP16） | 不适用（无 expert） | 8.4317 ± 0.06131（+6.465%） | 4.9291 ± 0.19325（+8.817%） | 2.8685 ± 0.04219（+7.588%） | 86.729 ± 0.133%（-13.271%） | 0.084598 ± 0.000718 |
| SmoothQuant Q4_0_64（α=0.80） | Q64 整数 | Q4_0_64（`lm_head` FP16） | 不适用（无 expert） | 8.3550 ± 0.06036（+5.496%） | 4.9353 ± 0.19558（+8.954%） | 2.8896 ± 0.04294（+8.379%） | 87.166 ± 0.131%（-12.834%） | 0.077958 ± 0.000628 |
| Q4_1_64 direct                 | Q64 整数 | Q4_1_64（`lm_head` FP16） | 不适用（无 expert） | 8.2971 ± 0.05988（+4.765%） | 4.8370 ± 0.18882（+6.784%） | 2.8566 ± 0.04175（+7.141%） | 88.370 ± 0.125%（-11.630%） | 0.065939 ± 0.000594 |
| SmoothQuant Q4_1_64（α=0.85） | Q64 整数 | Q4_1_64（`lm_head` FP16） | 不适用（无 expert） | 8.2166 ± 0.05825（+3.749%） | 4.6982 ± 0.17675（+3.720%） | 2.7895 ± 0.03953（+4.625%） | 88.411 ± 0.125%（-11.589%） | 0.064153 ± 0.000545 |
| SmoothQuant Q4_1_64（α=0.80） | Q64 整数 | Q4_1_64（`lm_head` FP16） | 不适用（无 expert） | 8.2522 ± 0.05876（+4.198%） | 4.6879 ± 0.17891（+3.493%） | 2.8435 ± 0.04123（+6.650%） | 88.589 ± 0.124%（-11.411%） | 0.061523 ± 0.000516 |

#### 8-chunk 快速评测

下表是独立重跑的前 8 chunks 结果，不是从上表截取或估算。PPL 在三个数据集上分别
使用 `-c 512 --chunks 8 -ngl 99`；KLD 只使用 WikiText，并以同样参数重新生成独立的
FP16 `--kl-divergence-base`，量化模型再增加 `--kl-divergence`。括号内百分比全部相对
同一数据集的 8-chunk FP16，不能与上表的完整数据集百分比混用。

| 量化格式 | 类别 | 非 expert 线性层 | expert | WikiText PPL | MBPP PPL | MATH500 PPL | Same top-p | Mean KLD |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| FP16 baseline | 浮点 | FP16 | 不适用（无 expert） | 6.7275 ± 0.39806（0%） | 4.6813 ± 0.25295（0%） | 3.2191 ± 0.14011（0%） | 100%（0%） | 0（FP16 自比） |
| Q8_0_64 direct | Q64 整数 | Q8_0_64（`lm_head` FP16） | 不适用（无 expert） | 6.7461 ± 0.39931（+0.276%） | 4.6812 ± 0.25321（-0.002%） | 3.2154 ± 0.14003（-0.115%） | 97.255 ± 0.362%（-2.745%） | 0.002588 ± 0.000120 |
| SmoothQuant Q8_0_64（α=0.85） | Q64 整数 | Q8_0_64（`lm_head` FP16） | 不适用（无 expert） | 6.7440 ± 0.39969（+0.245%） | 4.6924 ± 0.25380（+0.237%） | 3.2256 ± 0.14101（+0.202%） | 97.696 ± 0.332%（-2.304%） | 0.002132 ± 0.000082 |
| SmoothQuant Q8_0_64（α=0.80） | Q64 整数 | Q8_0_64（`lm_head` FP16） | 不适用（无 expert） | 6.7294 ± 0.39780（+0.028%） | 4.6813 ± 0.25303（0.000%） | 3.2128 ± 0.13964（-0.196%） | 97.451 ± 0.349%（-2.549%） | 0.002035 ± 0.000070 |
| Q4_K_64 direct | Q64 整数 | Q4_K_64（`lm_head` FP16） | 不适用（无 expert） | 7.1968 ± 0.43358（+6.976%） | 4.9021 ± 0.27069（+4.717%） | 3.5020 ± 0.16137（+8.788%） | 87.108 ± 0.742%（-12.892%） | 0.095077 ± 0.004539 |
| SmoothQuant Q4_K_64（α=0.85） | Q64 整数 | Q4_K_64（`lm_head` FP16） | 不适用（无 expert） | 7.2405 ± 0.43509（+7.625%） | 4.8632 ± 0.26464（+3.886%） | 3.4520 ± 0.15711（+7.235%） | 87.647 ± 0.729%（-12.353%） | 0.089115 ± 0.003884 |
| SmoothQuant Q4_K_64（α=0.80） | Q64 整数 | Q4_K_64（`lm_head` FP16） | 不适用（无 expert） | 7.2884 ± 0.43952（+8.337%） | 4.7166 ± 0.24978（+0.754%） | 3.4817 ± 0.16076（+8.158%） | 88.873 ± 0.696%（-11.127%） | 0.083106 ± 0.003733 |
| Q4_0_64 direct | Q64 整数 | Q4_0_64（`lm_head` FP16） | 不适用（无 expert） | 7.3337 ± 0.44291（+9.011%） | 5.0134 ± 0.27334（+7.094%） | 3.3869 ± 0.14857（+5.213%） | 85.245 ± 0.785%（-14.755%） | 0.109977 ± 0.004637 |
| SmoothQuant Q4_0_64（α=0.85） | Q64 整数 | Q4_0_64（`lm_head` FP16） | 不适用（无 expert） | 7.5424 ± 0.45645（+12.113%） | 5.1006 ± 0.27954（+8.957%） | 3.6756 ± 0.17362（+14.181%） | 84.853 ± 0.794%（-15.147%） | 0.134789 ± 0.006204 |
| SmoothQuant Q4_0_64（α=0.80） | Q64 整数 | Q4_0_64（`lm_head` FP16） | 不适用（无 expert） | 7.3986 ± 0.44659（+9.975%） | 5.1274 ± 0.28428（+9.529%） | 3.6547 ± 0.17377（+13.532%） | 85.490 ± 0.780%（-14.510%） | 0.122635 ± 0.005220 |
| Q4_1_64 direct | Q64 整数 | Q4_1_64（`lm_head` FP16） | 不适用（无 expert） | 7.4379 ± 0.45046（+10.560%） | 5.0518 ± 0.27893（+7.914%） | 3.5075 ± 0.15974（+8.959%） | 86.618 ± 0.754%（-13.382%） | 0.099464 ± 0.004459 |
| SmoothQuant Q4_1_64（α=0.85） | Q64 整数 | Q4_1_64（`lm_head` FP16） | 不适用（无 expert） | 7.3632 ± 0.44257（+9.449%） | 4.8311 ± 0.25468（+3.200%） | 3.3701 ± 0.14481（+4.691%） | 86.569 ± 0.755%（-13.431%） | 0.102394 ± 0.004532 |
| SmoothQuant Q4_1_64（α=0.80） | Q64 整数 | Q4_1_64（`lm_head` FP16） | 不适用（无 expert） | 7.4436 ± 0.44543（+10.644%） | 4.8002 ± 0.25709（+2.540%） | 3.4343 ± 0.15327（+6.685%） | 87.696 ± 0.727%（-12.304%） | 0.097283 ± 0.004057 |

## 2. 当前状态、结论与建议

### 2.1 Qwen2.5 层级与量化范围

Qwen2.5-7B-Instruct 是 dense decoder-only Transformer：28 个 decoder block，hidden
size 3584，FFN intermediate size 18944，28 个 attention head，4 个 KV head，词表
152064，输入 embedding 与输出 `lm_head` 不共享权重。前向结构为：token embedding ->
28 ×（RMSNorm -> self-attention -> residual -> RMSNorm -> gated MLP -> residual）->
final RMSNorm -> `lm_head`。

| Qwen2.5 模块                                | GGUF 张量                    | 数量 | SmoothQuant Phase 1           | 最终类型      |
| ------------------------------------------- | ---------------------------- | ---: | ----------------------------- | ------------- |
| Token embedding                             | `token_embd.weight`        |    1 | 不处理                        | F16           |
| Attention 前 RMSNorm                        | `blk.N.attn_norm.weight`   |   28 | 除以 attention 平滑因子       | F32           |
| `q_proj` / `k_proj` / `v_proj` weight | `blk.N.attn_q/k/v.weight`  |   84 | 输入列乘以 attention 平滑因子 | 目标 Q64 类型 |
| `q_proj` / `k_proj` / `v_proj` bias   | `blk.N.attn_q/k/v.bias`    |   84 | 不处理                        | F32           |
| Attention`o_proj` weight                  | `blk.N.attn_output.weight` |   28 | 不平滑                        | 目标 Q64 类型 |
| MLP 前 RMSNorm                              | `blk.N.ffn_norm.weight`    |   28 | 除以 MLP 平滑因子             | F32           |
| MLP`gate_proj` / `up_proj` weight       | `blk.N.ffn_gate/up.weight` |   56 | 输入列乘以 MLP 平滑因子       | 目标 Q64 类型 |
| MLP`down_proj` weight                     | `blk.N.ffn_down.weight`    |   28 | 不平滑                        | 目标 Q64 类型 |
| Final RMSNorm                               | `output_norm.weight`       |    1 | 不处理                        | F32           |
| Output`lm_head`                           | `output.weight`            |    1 | 不处理                        | F16           |

每个实测 Q64 GGUF 均有 339 个张量：196 个二维 Linear 权重使用目标量化类型，
`token_embd.weight` 和 `output.weight` 两个张量为 F16，141 个 norm/bias 张量为 F32。
因此 196 个线性权重被量化，143 个张量未量化；模型没有 expert 层。SmoothQuant 只
处理 56 个 RMSNorm 及其后方的 140 个 `q/k/v/gate/up` 权重，不处理 `o_proj`、
`down_proj`、embedding 或 `lm_head`。

### 2.2 结果结论

1. **Q8_0_64：分布误差改善，PPL 与 FP16 持平。** 两档 SmoothQuant 都降低了
   Mean KLD 并提高 Same top-p，但三套 PPL 与 FP16 的差异都不超过 0.18%，且远小于
   各自 stderr。Q8 上可以确认平滑有效，不能声称它显著提升 PPL，也不能据此在 0.80
   和 0.85 之间定档。
2. **Q4_K_64：SmoothQuant 整体有效，0.80 更适合作为候选。** 两档都改善 KLD、
   Same top-p 和 WikiText；0.80 在 WikiText、MBPP、KLD 和 Same top-p 上最好，只有
   MATH500 略差于 direct，且差异远小于 stderr。
3. **Q4_0_64：当前平滑方案明确不适用。** 两档 alpha 的 KLD、Same top-p 和三套
   PPL 全部劣于 direct。SmoothQuant 把激活 outlier 迁移到权重后，Q4_0_64 的 4-bit
   权重量化误差反而增大，不能把 Q8 或 Q4_K_64 的收益外推到该格式。
4. **Q4_1_64：SmoothQuant 有效，但指标对 alpha 的排序不同。** 0.85 在 WikiText 和
   MATH500 上最好，0.80 在 MBPP、KLD 和 Same top-p 上最好。若强调三套 PPL 的均衡表现，
   0.85 是更稳妥的候选；若强调逐 token 分布保真度，则 0.80 更优。
5. **不存在跨格式统一最优 alpha。** Q4_K_64 偏向 0.80，Q4_1_64 的 PPL 偏向 0.85，
   Q4_0_64 两档都不应启用。alpha 必须与最终量化格式联合定档，不能只在 Q8 上 sweep
   后直接复用到所有 4-bit 格式。

### 2.3 当前状态与建议

SmoothQuant Phase 1 已完成校准、等价平滑、FP16 GGUF 导出和 `--quant-type` 泛化，
没有修改 ggml/CUDA kernel。实现与 MIT SmoothQuant 交叉验证通过：197 个 activation
scale 和抽查的 62 个平滑后权重张量最大差异均为 0.0。

建议按量化格式启用，而不是设置全局开关：

1. `Q8_0_64` 可保留为可选预处理，暂不宣称 PPL 收益，也暂不定档 alpha。
2. `Q4_K_64` 下一轮优先验证 `alpha=0.80`，`Q4_1_64` 优先验证 `alpha=0.85`。
3. `Q4_0_64` 默认禁用当前 SmoothQuant Phase 1，除非重新设计权重侧约束或重新 sweep。
4. 下一步应跑 MBPP pass@k、MATH500 exact match 等真实下游指标；当前 prompt-only PPL
   只能衡量语言模型拟合，不能代替任务质量。
5. 当前结论只覆盖 Qwen2.5-7B-Instruct dense 模型。MoE 尚未实现，其他模型架构、生成
   质量和更广泛校准集也未验证，因此不应扩展为通用默认策略。

总体判断：Phase 1 算法实现正确，Q8_0_64、Q4_K_64 和 Q4_1_64 的分布结果证明平滑
可以有效；但 Q4_0_64 的反例同时证明收益高度依赖量化格式。当前最合理的工程策略是
按格式设置候选 alpha，并用真实下游任务完成最终定档。

<!-- === REEX_SMOOTHQUANT END === -->
