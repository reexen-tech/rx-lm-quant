# PTQ4ViT 视觉量化算法与 plan-driven 部署说明

## 1. 实现边界

当前实现借用了 PTQ4ViT/PTQSL 的候选 scale 搜索和任务目标敏感度，但不是论文完整复现：

- calibration/sidecar 只量化视觉 Linear 权重。
- Q8_0_64/Q4_0_64 runtime 对 Linear 激活动态量化为 A8。
- Attention QK/PV、Softmax、Norm 和 Conv 不由本模块量化。
- 不使用论文的 Twin Uniform、SoS 或完整 W/A 交替搜索。
- calibration producer 当前适配 Qwen3VL；converter 有 Qwen3VL/YoutuVL adapter；
  GGUF plan 和 mtmd consumer 不包含 Qwen 固定结构。

公开配置：

```text
--vision-quant-mode {w8a8,w8w4a8}
--vision-scale-dtype {fp16,bf16}
--vision-fallback-dtype {f16,bf16,f32}
--vision-quant-pad
```

默认是 block size 64、FP16 scale、W8A8、BF16 fallback、no-padding。block size 固定为
64，没有公开参数；也没有 `--vision-compute-dtype`。

## 2. 量化格式

对每个 64 元素权重 block，Q8 使用对称 INT8 code，Q4 使用 signed INT4 code：

\[
q_i = \operatorname{clip}\left(\operatorname{round}(w_i / \Delta),
q_{\min}, q_{\max}\right),\qquad \hat{w}_i=q_i\Delta
\]

Q8 的 minmax 初值为：

\[
\Delta = \frac{\max_i |w_i|}{127}
\]

候选倍率来自 PTQSL 网格 \([\alpha,\beta]\)，并始终包含 1.0，保证候选集合包含 RTN
基线。scale 以 FP16 或 BF16 存储，舍入与 ggml pack 实现保持一致。

W8W4A8 不是 A4：`mlp_expand` 权重为 Q4，其余被选 Linear 为 Q8，二者都与动态 A8
相乘。

## 3. 视觉 Linear 选择与 padding

calibrator 遍历视觉模型中的 `nn.Linear`，架构 adapter 为每个 Linear 提供 semantic role。
当前 Qwen adapter 使用：

| role | W8A8 | W8W4A8 |
| --- | --- | --- |
| `mlp_expand` | Q8_0_64 | Q4_0_64 |
| `attention` / `mlp_reduce` / `projection` / 其他目标 Linear | Q8_0_64 | Q8_0_64 |
| 非目标 tensor | fallback dtype | fallback dtype |

对输入宽度 \(K\) 未按 64 对齐的目标 Linear：

- no-padding：该 tensor 不做 Q64，使用 fallback dtype；
- `--vision-quant-pad`：权重输入列补到
  \(K_{stored}=\lceil K/64\rceil\cdot64\)，新增列严格为 0。

padding 不改变输出维度。moment/Hessian 的输入维同步补零；临时写回 PyTorch 模型做
feature 评估时裁回 logical K。GGUF 保存 stored K，mtmd 在具体 MatMul 前根据 plan 把
激活从 logical K 补到 stored K。

实现不判断某个固定 operator 名或固定 4304/4352。该 Qwen 模型的 27 个
`mlp_reduce` 恰好是唯一未对齐集合，只是实际 plan 结果，不是共享协议规则。

## 4. Calibration 数据流

```text
load_calibration_manifest()
  -> prepare_calibration_batches()
  -> load_qwen35_vision_model()
  -> collect_teachers()
  -> for each selected nn.Linear:
       collect moments with RTN baseline
       search Q8/Q4 weight scale
  -> temporarily evaluate all calibrated weights
  -> write vision-quant-plan sidecar
```

视觉前向契约：

```python
model(hidden_states=batch["pixel_values"], grid_thw=batch["image_grid_thw"])
```

teacher 是浮点 merger feature。`FeatureReconstructionObjective` 为：

\[
\mathcal{L}_{feat} =
w_{cos}(1-\overline{\operatorname{CosSim}})
+w_{rel}\frac{\operatorname{MSE}(\hat{z},z)}{E[z^2]+\varepsilon}
\]

最终记录 Cosine、relative L2 和 MSE。

### Hessian 代理

对 Linear 的输入 \(x_j\) 和输出梯度 \(g_i=\partial L/\partial y_i\)，优先累计逐权重
对角代理：

\[
H_{ij}\approx E[g_i^2x_j^2]
\]

候选 scale 最小化：

\[
\mathcal{E}=\sum_{i,j}H_{ij}(\hat{w}_{ij}-w_{ij})^2
\]

没有逐权重矩阵时可退化为输入/输出二阶矩的因子分解；`metric=mse` 时权重为 1。

### Decoder 目标

`DecoderCalibrationRunner` 可把 feature 接到冻结 decoder，使用温度缩放 KL：

\[
\mathcal{L}_{KL}=T^2\operatorname{KL}
(\operatorname{softmax}(\hat{y}/T)\|\operatorname{softmax}(y/T))
\]

它只改变敏感度来源，不改变 sidecar、GGUF 或 runtime 协议。

## 5. Sidecar Source Plan

部署 sidecar format 固定为 `vision-quant-plan`，包含：

```text
vision_quant_manifest.json
vision_weights.safetensors
vision_scales.safetensors
```

`vision_policy` 保存 mode、scale dtype、fallback dtype、pad、算法来源和 block size。
`source_tensor_plan` 对每个 HF 视觉 weight/bias 记录：

```json
{
  "role": "mlp_reduce",
  "storage_type": "Q8_0_64",
  "logical_shape": [1152, 4304],
  "stored_shape": [1152, 4352]
}
```

量化 tensor 必须与 weights/scales descriptor 一一对应；其他 source tensor 必须是 policy
指定的 fallback dtype 且 logical/stored shape 相同。loader 还验证：

- policy 的顶层副本与 `quantization_config` 一致；
- source plan digest 与 coverage；
- W8A8 不包含 Q4；
- 量化 stored K 是 64 的倍数；
- stored K 不小于 logical K；
- 只有启用 padding 的量化 Linear 可以出现 logical/stored 差异。

旧 sidecar 可以作为历史分析数据读取，但 `VisionQuantGGUFAdapter` 只接受
`vision-quant-plan`，不做静默协议转换。

## 6. Converter 与 Resolved GGUF Plan

sidecar 导出时，sidecar 是 policy 唯一来源。adapter 校验 checkpoint identity、shape、
scale dtype 和 fixed-point 可重现性，直接写 Q8/Q4 packed bytes，并要求所有 source-plan
entry 被消费。

无 sidecar 的 RTN 只支持 W8A8；converter 根据 Qwen adapter 对每个输出 tensor 决定
Q8 或 fallback，并按需做通用输入列 padding。

HF source tensor 可以映射或拆分成多个 GGUF tensor，所以 GGUF 不复用 source plan。
converter 对最终写出的每个 GGUF tensor 重新记录 `VisionTensorPlan`，并写入：

```text
reex.vision.quant.schema_version
reex.vision.quant.mode
reex.vision.quant.block_size
reex.vision.quant.scale_dtype
reex.vision.quant.fallback_dtype
reex.vision.quant.pad
reex.vision.quant.weight_quantization
reex.vision.quant.tensor_names[]
reex.vision.quant.tensor_roles[]
reex.vision.quant.tensor_types[]
reex.vision.quant.logical_input_dims[]
reex.vision.quant.stored_input_dims[]
reex.vision.quant.plan_sha256
```

数组长度等于最终 GGUF tensor 数；没有固定 count、固定 tensor 名或架构 shape。

## 7. Runtime

mtmd loader 验证：

1. schema/policy/scale build；
2. plan 数组覆盖实际 GGUF tensor set；
3. 每个 plan storage type 与实际 tensor type 一致；
4. fallback tensor 全部符合 policy；
5. stored K 与实际 `ne[0]` 一致；
6. Q4/Q8 的 mode、block alignment 与 padding 合法。

验证后的 Q4/Q8 weight 在实际 `ggml_tensor` 上设置
`GGML_TENSOR_FLAG_REEX_VISION_Q64`。CUDA strict path 按 flag 分流，禁止 silent fallback；
不再维护全局 name registry，也不按 Qwen tensor 名分类。

`build_mm()` 只查询 `(logical K, stored K)` map。若两者不同且 activation 是 logical K，
局部调用 `ggml_pad`；否则不改图。

FP16-scale plan 必须使用 `GGML_REEX_BF16_SCALE=OFF` build，BF16-scale plan 必须使用
`ON` build，错配会在加载时拒绝。

## 8. GPTQ 与 A/B 工具

GPTQ Q8 可写部署 plan。GPTQ Q4 仍是 analysis-only BF16-scale artifact；显式拒绝
FP16 scale，也不能由 Vision converter 导出。

`derive_paired_sidecar.py` 按 source plan semantic role 把选中量化 tensor 移到 fallback，
重新计算 policy、coverage 和 digest。`check_ab_identity.py` 从两个 sidecar/GGUF plan 推导
允许差异，不依赖 fixed contract、层数或 operator regex。实验 expected count 由命令显式给出。

## 9. 验证口径与限制

报告必须区分：

1. PyTorch fake-quant feature；
2. sidecar/GGUF packed code + scale；
3. GGML/CUDA 真实整数执行。

`vision_quant.cli compare` 的时间是 PyTorch 诊断，不代表部署 kernel latency。正式质量结论
需要多样本 calibration、下游任务和真实 runtime benchmark。

当前 calibration loader 只有 Qwen3VL；converter 已有 Qwen3VL/YoutuVL adapter。扩展
其他视觉编码器时增加其 Linear/role adapter，不能把结构知识写回共享 sidecar、converter
base 或 mtmd loader。

真实 build、artifact、GPU trace 和负例证据见
[2026-09-11 实施与验证记录](2026-09-11_vision_quant接口简化与验证记录.md)。
