# PTQ4ViT 算法与实现说明

## 1. 实现边界

`vision_quant` 里有三层不要混读：

| 层 | 位置 | 实际能力 |
|---|---|---|
| 原论文 W8A8 | [PTQ4ViT](https://arxiv.org/abs/2111.12293) | 权重、激活和 Attention MatMul 都量化；用 Twin / SoS 处理偏态激活 |
| 参考实现 | `vision_quant/ptq4vit/` | 论文算法的 fake-quant 复现，默认面向 timm 分类 ViT |
| 当前部署链路 | `vision_quant/` 顶层 | 只校准 Qwen3.5 视觉塔权重，导出 llama.cpp `mmproj` 的 GGUF Q8_0 或 Q8_0_64 |

当前可部署目标是 **weight-only Q8_0 / Q8_0_64**。`mtmd` 运行时的激活和 Attention MatMul 仍是浮点；Twin Uniform 和 Split-of-Softmax 只存在于参考实现，不会进入 GGUF。

部署层只量化：

- `blocks.*.attn.qkv`
- `blocks.*.attn.proj`
- `blocks.*.mlp.linear_fc1`
- `merger.linear_fc1` / `merger.linear_fc2`

`mlp.linear_fc2` 的输入宽度为 4304，不能被 32 或 64 整除，因此保持 F16。Patch embedding、position embedding、norm 和 bias 延续 converter 的 F32 策略。Q8_0 → Q8_0_64 的对照见 `docs/aimet_rx/technical/designs/ptq4vit-q8-0-64-migration.md`。leftover 改 BF16、Q8_0_64 scale 改 BF16 的目标口径见 `docs/aimet_rx/technical/designs/qwen35-vision-mmproj-bf16-leftover.md`。

## 2. 原论文原理

ViT 的 PTQ 精度掉点，主要来自三类非典型激活：

| 位置 | 分布 | 均匀对称量化的问题 |
|---|---|---|
| post-GELU（MLP `fc2` 输入） | 严重右偏，负值很窄 | 负区间浪费大量码字 |
| post-Softmax（`scores @ V` 的 A） | 落在 `(0, 1)`，长尾 | 单一 scale 无法同时照顾大量小值和少数大值 |
| 常规 Linear / Q@K | 近似对称 | MinMax 可用，但 scale 仍可再搜 |

PTQ4ViT 用三项技术处理这些问题：Twin Uniform、Split-of-Softmax，以及 PTQSL + Hessian 引导的 scale 搜索。

### 2.1 对称均匀量化

设位宽为 \(n\)，\(q = 2^{n-1}\)：

\[
\Delta = \frac{\max|x|}{q - 0.5}, \qquad
\hat{x} = \operatorname{clip}\!\left(\left\lfloor \frac{x}{\Delta} \right\rceil,\,-q,\,q-1\right)\cdot\Delta
\]

参考实现对应 `ptq4vit/quantizers.py` 的 `uniform_quantize` 和 `minmax_interval`。W8A8 时 \(n=8\)，\(q=128\)。

### 2.2 Twin Uniform（post-GELU）

正半轴搜索 \(\Delta_+\)，负半轴固定为 GELU 负侧渐近上界：

\[
\hat{x}_+ = \operatorname{clip}\!\left(\left\lfloor x/\Delta_+ \right\rceil,\,0,\,q-1\right)\cdot\Delta_+
\]

\[
\Delta_- = \frac{x_{\mathrm{GELU\_neg\_max}}}{q}, \qquad
\hat{x}_- = \operatorname{clip}\!\left(\left\lfloor x/\Delta_- \right\rceil,\,-q,\,0\right)\cdot\Delta_-
\]

\[
\hat{x} = \hat{x}_+ + \hat{x}_-
\]

实现中 \(x_{\mathrm{GELU\_neg\_max}} = 0.169971\ldots\)，见 `GELU_NEG_MAX`。该量化器只用于参考实现的 `TwinQuantLinear`，对应原论文的 `fc2`。

### 2.3 Split-of-Softmax（post-Softmax）

以 split 点 \(\tau \in (0,1)\) 分段，\(s_{\mathrm{low}} = \tau/(q-1)\)：

\[
\hat{x}_{\mathrm{high}} = \frac{1}{q-1}\,\operatorname{clip}\!\left(\left\lfloor \operatorname{clip}(x,\tau,1)\cdot(q-1) \right\rceil,\,0,\,q-1\right)
\]

\[
\hat{x}_{\mathrm{low}} = \operatorname{clip}\!\left(\left\lfloor \frac{\operatorname{clip}(x,0,\tau)}{s_{\mathrm{low}}} \right\rceil,\,0,\,q-1\right)\cdot s_{\mathrm{low}}
\]

\[
\hat{x} = \hat{x}_{\mathrm{high}} + \hat{x}_{\mathrm{low}}
\]

\(\tau\) 在 \(\{2^{-i}\}_{i=0}^{19}\) 上搜索。该量化器只用于参考实现的 `SoSQuantMatMul`。

### 2.4 PTQSL 与 Hessian 度量

PTQSL（Post-Training Quantization with Scale Learning）先用 MinMax 得到基准 scale \(\Delta\)，再在倍率网格上搜索：

\[
\lambda_k = \alpha + k\cdot\frac{\beta-\alpha}{N}, \qquad
\Delta^{(k)} = \lambda_k\cdot\Delta_{\mathrm{minmax}}
\]

默认 \(\alpha=0.01\)、\(\beta=1.2\)、\(N=100\)。原论文对权重 interval 和激活 interval 交替搜索，默认 3 轮。

候选评价默认用 Hessian 引导的输出相似度：

\[
\mathcal{M}_{\mathrm{hess}}(\hat{y}) = -\mathbb{E}\big[(g\cdot(\hat{y}-y_{\mathrm{fp}}))^2\big], \qquad
g = \frac{\partial\mathcal{L}}{\partial\hat{y}}
\]

分类任务的损失是浮点 teacher 与当前预测之间的 KL：

\[
\mathcal{L} = \mathrm{KL}\big(\log\mathrm{softmax}(\hat{y}) \,\|\, \mathrm{softmax}(y_{\mathrm{fp}})\big)
\]

### 2.5 Parallel 校准

原实现校准时其余层保持浮点直通（`mode="raw"`），当前层单独收集输入、输出和梯度后再搜 scale。这样每个模块看到的是原始浮点激活，反向梯度也不会被 `round()` 截断。小校准集（论文用 32 张 ImageNet 图）下，这比 sequential 量化更稳。

## 3. 数据输入

### 3.1 原论文

- 数据集：ImageNet-1k 训练集随机抽 32 张
- 预处理：timm 模型对应的 test transform，无增强
- Teacher：分类 logits 的 softmax
- 评估：ImageNet val Top-1

### 3.2 当前 Qwen3.5 链路

校准输入是 JSONL manifest，每行一张图：

```json
{"id":"sample-0001","image":"/absolute/path/image.jpg","sha256":"..."}
```

`load_calibration_manifest` 会检查：

- `id` 非空且唯一
- 图片文件存在；相对路径相对 manifest 所在目录解析
- 若提供 `sha256`，则校验文件哈希

`Qwen35ImagePreprocessor` 用 checkpoint 自带的 `AutoImageProcessor` 做动态分辨率预处理，输出：

| 字段 | 含义 |
|---|---|
| `pixel_values` | processor 后的图像张量 |
| `image_grid_thw` | `(N, 3)` 的 `grid_thw`，对应时间/高/宽网格 |
| `original_size` | 原图宽高 |
| `vision_tokens` | \(\sum t\cdot h\cdot w\) |

视觉前向契约：

```python
model(hidden_states=batch["pixel_values"], grid_thw=batch["image_grid_thw"])
```

只加载 `model.visual.*`，不加载文本 decoder。Teacher 取 merger 后的 `pooler_output`，见 `extract_vision_features`。

默认 `max_samples=32`，与论文校准规模一致，但样本必须覆盖多种分辨率；sidecar 会记录每张图实际生成的 `grid_thw` 和 token 数。

## 4. 当前量化步骤

```text
python -m vision_quant.cli calibrate
  -> load_calibration_manifest()
  -> prepare_calibration_batches()
  -> load_qwen35_vision_model()          # 仅 model.visual.*
  -> FeatureCalibrationRunner.calibrate()
      -> collect_teachers()             # FP merger 特征
      -> for each Q8_0 Linear:
          -> _collect_moments()         # 当前层临时换成 RTN Q8_0
          -> PTQ4ViTWeightMethod.quantize()
              -> search_q8_0_scales()
      -> 一次性写回全部已搜权重，评估 FeatureMetrics
  -> write_vision_sidecar()
```

关键文件：

| 文件 | 职责 |
|---|---|
| `qwen3vl.py` | 视觉塔加载、动态分辨率预处理 |
| `calibration.py` | manifest、teacher、Hessian 矩、逐层校准 |
| `objectives.py` | 特征重建损失、Decoder KL、语言损失 |
| `methods/ptq4vit.py` | 张量白名单和 Q8_0 搜索入口 |
| `q8_0.py` | GGUF 对齐的 fake-quant、pack 和 PTQSL |
| `ptq4vit/` | 原论文 W8A8 参考实现，主链路不调用 |
| `sidecar.py` | 三文件产物和完整性校验 |
| `gguf_adapter.py` | converter overlay |

### 4.1 张量策略

`classify_qwen_weight` 按 mmproj 合同分类：

| 条件 | 结果 | 原因 |
|---|---|---|
| bias 或一维向量 | 不量化，F32 | `bias_or_vector` |
| `norm` / `pos_embed` / `patch_embed` | 不量化，F32 | `protected_visual_tensor` |
| `mlp.linear_fc2.weight` | 不量化，F16 | `input_width_not_q8_0_aligned` |
| 不在白名单 | 不量化 | `not_in_weight_only_scope` |
| 最后一维不能被 `block_size` 整除 | 不量化，F16 | `input_width_not_q8_0_aligned` |
| 其余白名单 Linear | Q8_0 或 Q8_0_64 | `ptq4vit_weight_target` |

白名单匹配 `blocks.*.attn.{qkv,proj}`、`blocks.*.mlp.linear_fc1` 和 `merger.linear_fc{1,2}`。

### 4.2 阶段 1：逐模块 parallel 校准

对每个目标 Linear，其余层保持浮点：

1. **Teacher**：全 FP 前向，缓存每张图的 `pooler_output`。
2. **Moment 收集**：把当前层权重临时换成对应 block 的 RTN Q8（`method.fake_quantize`），挂 forward hook，对特征重建损失反传。
3. **累计统计**：
   - `input_second_moment`：\(E[x_j^2]\)
   - `output_grad_second_moment`：\(E[(dL/dy_i)^2]\)
   - `weight_hessian`：\(E[(dL/dy_i)^2 x_j^2]\)
4. **Scale 搜索**：每个 `block_size` 元素 Q8 block 独立搜索 clipping scale。
5. **全局评估**：全部目标权重写回后，再算 Cosine / RelL2 / MSE。

`max_tokens_per_module` 默认 131072，超过后停止累计。Moment 收集时当前层是 RTN 基线，不是最终 PTQ scale；这与最终权重存在二阶误差。

### 4.3 GGUF Q8 与 PTQSL 搜索

部署格式对齐 ggml Q8_0 或 Q8_0_64：

- block 大小 32 或 64（CLI `--block-size`）
- 有符号码字范围 \([-127, 127]\)
- 每个 block 一个 FP16 scale
- 舍入对齐 C `roundf`（远离零的 half-away）

MinMax 基线：

\[
\Delta = \frac{\max|w_{\mathrm{block}}|}{127}
\]

候选倍率仍用 PTQSL 网格 \([\alpha,\beta]\)，并**始终包含** \(\lambda=1.0\)，保证优化误差不差于 RTN 基线。

Hessian 搜索最小化每个 block 的加权平方误差。若有逐权重量测 Hessian，优先使用：

\[
H_{ij} \approx E\!\left[\left(\frac{\partial L}{\partial y_i}\right)^2 x_j^2\right]
\]

否则回退因子分解：

\[
\mathcal{E} = \sum_{i,j} E[x_j^2]\,E\!\left[\left(\frac{\partial L}{\partial y_i}\right)^2\right](w_{ij}^{\mathrm{q}}-w_{ij})^2
\]

`metric="mse"` 时权重为 1。搜索只改权重 scale，不搜激活 interval，也不做 bias correction。

## 5. 特征重建

阶段 1 的 teacher 是浮点 merger 输出，不是分类 logits。`FeatureReconstructionObjective` 把 token 特征展平后计算：

\[
\mathcal{L}_{\mathrm{feat}} =
w_{\mathrm{cos}}\,(1-\overline{\mathrm{CosSim}})
+ w_{\mathrm{rel}}\,\frac{\mathrm{MSE}(\hat{z},z)}{E[z^2]+\varepsilon}
\]

默认 \(w_{\mathrm{cos}}=w_{\mathrm{rel}}=1\)。最终 sidecar 记录的是评估指标，不是训练损失：

| 指标 | 定义 |
|---|---|
| Cosine | token 维余弦相似度的均值 |
| RelL2 | \(\|z_q-z_{\mathrm{fp}}\|_2 / \|z_{\mathrm{fp}}\|_2\) |
| MSE | 元素均方误差 |

特征 MSE 只能说明数值变化。下游视觉语言任务还需要 decoder logits 或真实 `llama-mtmd-cli` 输出。

## 6. 阶段 2：Decoder 目标

`DecoderCalibrationRunner` 复用同一套视觉张量策略，但把前向接到冻结 decoder：

```text
vision features -> decoder_forward(features, batch) -> logits
```

`DecoderKLObjective` 计算温度缩放后的 teacher-to-student KL：

\[
\mathcal{L}_{\mathrm{KL}} = T^2\cdot
\mathrm{KL}\big(\mathrm{softmax}(\hat{y}/T) \,\|\, \mathrm{softmax}(y_{\mathrm{fp}}/T)\big)
\]

`LanguageModelObjective` 提供可选的带标签交叉熵。阶段 2 不改变 GGUF 格式或运行时格式，只换敏感度来源。CLI 已暴露 `calibrate --objective decoder`。

## 7. Sidecar 与 GGUF 导出

产物固定为三个文件：

```text
vision_quant_manifest.json
vision_weights.safetensors
vision_scales.safetensors
```

manifest 格式为 `vision-ptq4vit-q8_0` 或 `vision-ptq4vit-q8_0_64`，`version=1`，method 对应 `ptq4vit-q8_0-weight-only` / `ptq4vit-q8_0_64-weight-only`。其中记录：

- 源 checkpoint 身份（`source_digest`）
- 校准样本哈希、`grid_thw`、token 数
- 逐 tensor 的 baseline / optimized error
- 跳过的 tensor 及原因
- 最终 `feature_metrics`
- 权重和 scale 文件的 SHA256

权重 key 形如 `model.visual.blocks.{i}.attn.qkv.weight`，与 HF checkpoint 一致。

导出：

```bash
python convert_hf_to_gguf.py /path/to/Qwen3.5-35B-A3B \
  --mmproj --outtype q8_0 \
  --vision-quant-sidecar /path/to/vision-sidecar \
  --outfile /path/to/mmproj-q8_0.gguf

python convert_hf_to_gguf.py /path/to/Qwen3.5-35B-A3B \
  --mmproj --outtype q8_0_64 \
  --vision-quant-sidecar /path/to/vision-sidecar-64 \
  --outfile /path/to/mmproj-q8_0_64.gguf
```

`VisionQuantGGUFAdapter` 会：

1. 校验 sidecar 的 `source_digest` 与 converter 输入一致
2. 用 sidecar 权重替换对应 HF tensor
3. 用 sidecar scales 验证该权重可被对应 block 的 Q8 精确再现
4. 校验 sidecar format 与 `--outtype` 一致
5. `finish()` 确认 sidecar 中的每个 tensor 都被消费

以下情况 converter 直接拒绝：未同时使用 `--mmproj`、`--outtype` 不是 `q8_0`/`q8_0_64`、format 与 outtype 错配、使用 `--remote`、源模型不匹配、shape 不匹配、sidecar 权重不能被其 scales 再现，或 sidecar tensor 未被完整消费。

## 8. 原版与当前适配的差异

| 维度 | 原论文 / `ptq4vit/` | 当前 Qwen Q8 链路 |
|---|---|---|
| 量化范围 | W8A8：权重 + 激活 + Attn MatMul | 仅权重；激活和 MatMul 仍 FP |
| 特殊量化器 | Twin、SoS 在推理路径生效 | 部署不使用 |
| 权重粒度 | per-(V,H) 子层 / per-head MatMul | 固定 32 或 64 元素 Q8 block |
| Scale | FP32 interval | FP16 scale + int8 codes |
| 舍入 | PyTorch `round` | ggml `roundf` |
| 校准目标 | ImageNet 分类 KL | merger 特征重建 |
| 校准数据 | ImageNet 32 张，固定分辨率 | JSONL，动态 `grid_thw` |
| Hessian | 层输出 \(g\cdot(\hat{y}-y)\) | 逐权重对角 \(E[(dL/dy_i)^2 x_j^2]\) |
| PTQSL | W/A 交替多轮 | 只搜权重 scale 一次 |
| Bias | 可选 bias correction | 不改 bias |
| 产物 | 内存中 fake-quant 模块 | sidecar + GGUF overlay |

继承的是 PTQSL 网格、parallel 校准和“用任务损失梯度给 scale 排序”这三件事，不是完整 W8A8。

## 9. 限制与验证口径

报告结果时必须区分三层：

1. **PyTorch fake-quant**：校准和 `compare` 使用的反量化浮点计算
2. **packed Q8**：sidecar / GGUF 中的 FP16 scale + int8 codes（32 或 64）
3. **真实整数执行**：`llama-mtmd-cli` 走 GGML kernel

`compare` 给出的耗时是 fake-quant 诊断，不代表部署延迟。`CalibrationConfig.seed` 已定义，但校准循环尚未用它做采样打乱。

验证：

```bash
python -m pytest vision_quant/tests/test_vision_quant.py -v
python -m pytest vision_quant/tests/test_ptq4vit_core.py -v
```

真实产物再用 `gguf-py/examples/reader.py` 检查 tensor 类型，把视觉 embedding 与 F16 对比，并用同一套文本 GGUF 和 prompt 跑 `llama-mtmd-cli`。
