# vision_quant 评价指标

- 评测对象：mmproj（视觉侧）量化配置；文本模型固定不量化。
- 数据集/口径：MMStar@val-n500（500 题），指标均在答案 token 位置 `T_ans` 上计算；分布类指标基于 `--save-all-logits` 落盘的全词表 FP32 logits（`.vlppl`），由 `vision_quant/scripts/compare_vlppl.py` 离线比对。
- KL 参考基线：FP16 满精度 no-Sage 臂（量化臂为 Sage ON 部署形态时，KL 语义 = 满精度 → 部署形态的总损伤）。

## 1. NLL / PPL

**介绍**：模型对金标答案 token 的负对数似然。PPL = exp(NLL)。

**公式**：

```
NLL = -(1/N) Σ_i log p(x_i,ans | context_i)        # item-macro：先逐题平均
PPL = exp(NLL)
```

**用途**：整体拟合质量。**注意**：500 样本上臂间差异通常在 bootstrap CI 内（宽约 0.05~0.08），小幅差异不单独解释为显著；不构成量化方案选型依据。

## 2. KL 散度（mean / P95 / max）

**介绍**：量化臂输出分布与 FP16 基线分布的逐位置散度，逐题计算后取统计量。

**公式**：

```
KL_i = Σ_v p_i(v) · log( p_i(v) / q_i(v) )          # 全词表 v，第 i 题的答案位置
KL mean = mean_i(KL_i)      # 平均偏离
KL P95   = percentile_95(KL_i)
KL max   = max_i(KL_i)      # 最坏样本的偏离
```

**用途**：数值输出保真度的核心维度。

- **mean**：被 Sage attention 底噪（≈0.0055）部分掩盖，臂间 range 小，区分力有限；
- **max（尾部）**：抓"个别样本分布被推歪"的极端个案——对应部署中偶发生成跑偏/自信错答的风险，是**跨口径最稳健的选型区分维度**（mean 类指标不显著时，以 max 定优劣）。

## 3. Same-top

**介绍**：答案位置上候选与参考的 top-1 token 一致率（500 题中占比）。

**公式**：

```
same_top = (1/N) Σ_i 1[argmax_v q_i(v) = argmax_v p_i(v)]
```

**用途**：离散输出决策稳定性。与逐题 argmax 一致率互为印证；**绝对水位依赖参考口径**（换参考后排序可能翻转），须声明分母侧。

## 4. Accuracy（单 token 协议）

**介绍**：答案 token 的 argmax 命中率，teacher-forcing 协议（不生成）。

**公式**：

```
acc = (1/N) Σ_i 1[argmax_v q_i(v) = target_token_id_i]
```

**用途**：任务级无损性检查（量化臂 acc ≥ FP16 基线即"任务级无损"）。天花板受协议限制（部分题答案需多 token 生成，基线约 45%），臂间 ±1pp 为二项噪声。

## 5. 配对 bootstrap ΔNLL（95% CI）

**介绍**：两臂 per-item NLL 按样本 id 配对做差，对 500 个差值做 bootstrap 重抽样（10k 次）。

**公式**：

```
ΔNLL = mean_i(nll_i^X) - mean_i(nll_i^Y)
CI95  = percentile_{[2.5, 97.5]}(bootstrap 重抽样均值)   # 不含 0 判显著
```

**用途**：臂间差异的显著性检验；配对消除题目难度方差。

## 6. 校准侧指标（sidecar 质量，非端到端）

**介绍**：校准搜索目标自身报告的重构质量，对 feature 层。

**公式**：

```
mse   = mean( (ẑ - z)² )                    # merger feature 重构
cos   = mean( cos(ẑ, z) )                   # 逐 token 余弦
relL2 = mean( ||ẑ - z|| / ||z|| )
```

**用途**：校准过程健康度检查（收敛/回退监测）。**与端到端指标（KL max 等）不构成单调关系**——校准目标只优化均值意义下的拟合，尾部极值不在此目标控制内。

## 7. 校准方差（run-to-run drift，0917 增补）

**介绍**：校准搜索含 CUDA 非确定归约，同 seed、同校准数据、同配置重跑 sidecar 权重 SHA 每次不同，端到端指标随之漂移。三点实测（F5′ 配置，bf16+pad+β=1.2+calib32，sidecar SHA `59cea864`/`2413e194`/`2f8f8e0e`）：

| 指标 | 同配置三点 | 极差 |
|---|---|---:|
| NLL | 3.171527 / 3.144401 / 3.159857 | 0.0271 |
| KL mean | 0.007495 / 0.007290 / 0.007049 | 0.000446 |
| KL P95 | 0.031050 / 0.031709 / 0.030779 | 0.0009 |
| **KL max** | **0.172176 / 0.263567 / 0.274386** | **0.1022（59%）** |
| same_top | 96.0% / 96.6% / 97.4% | 1.4pp |

**用途（硬性纪律）**：

1. **含校准搜索的臂（PTQ4ViT/GPTQ 系）任何单点结论不可用**：尾部（max）与 same_top 差异小于上表量级的跨臂比较无效；需要结论时 ≥3 次同配置重跑取中位。basic-quantization 系无校准搜索（amax 确定），不受此漂移影响。
2. **配对 bootstrap CI（§5）只覆盖评测样本方差，不含校准方差**——跨臂显著性判断必须叠加本节漂移量级。
3. 教训（0917）：对非确定管线做单点消融后按结果排序，容易在噪声上拼出伪单调。

## 8. Finite ratio

**介绍**：逐题 NLL 为有限值的样本占比。

**用途**：数值健全性门禁（logits 饱和/NaN 污染会导致 PPL=词表大小级别的假值），要求 100%。

---

*联合解读原则：NLL/PPL 反映对金标的拟合；KL/same-top 反映相对参考的分布保真；acc 反映任务级无损。选型优先级：KL max（跨口径稳健）> same_top > KL mean > NLL/acc（噪声量级，仅作方向性参考）——但 KL max 与 same_top 的跨臂比较必须先过 §7 校准方差门（差异 < 漂移量级则无效）。*
