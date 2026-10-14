# PTQ4ViT 视觉量化算法说明

## 1. 实现边界

当前实现借用了 PTQ4ViT/PTQSL 的候选 scale 搜索和任务目标敏感度，但不是论文完整复现：

- calibration/sidecar 只量化视觉 Linear 权重。
- Q8_0_64/Q4_0_64 runtime 对 Linear 激活动态量化为 A8。
- Attention QK/PV、Softmax、Norm 和 Conv 不由本模块量化。
- 不使用论文的 Twin Uniform、SoS 或完整 W/A 交替搜索。
- calibration producer 按 checkpoint 实例化 Qwen3.5 dense 或 MoE 视觉塔；converter 有 Qwen3VL/YoutuVL adapter；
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


q_i = \operatorname{clip}\left(\operatorname{round}(w_i / \Delta),
q_{\min}, q_{\max}\right),\qquad \hat{w}_i=q_i\Delta


Q8 的 minmax 初值为：


\Delta = \frac{\max_i |w_i|}{127}


候选倍率来自 PTQSL 网格 [\alpha,\beta]，并始终包含 1.0，保证候选集合包含 basic-quantization
基线。scale 以 FP16 或 BF16 存储，舍入与 ggml pack 实现保持一致。

W8W4A8 不是 A4：`mlp_expand` 权重为 Q4，其余被选 Linear 为 Q8，二者都与动态 A8
相乘。

### Codes 生成算术（终点用 fp32 除数，2026-09-16 修复）

量化终点的 codes 生成与 scale 存储使用**不同精度**，这是有意设计：


q_i = \operatorname{round}\left(w_i / \Delta_{fp32}\right),\qquad
\Delta_{stored}=\operatorname{bf16}(\Delta_{fp32}),\qquad \hat{w}_i = q_i \cdot \Delta_{stored}


要点：

- **除数用全精度，存储用部署精度**：终点 codes 按 fp32 候选 scale 舍入，与
  C converter 参考路径 `roundf(w * (1/d_fp32))`（`ggml-reex-q64.c` 的
  quantize_row_q8_0_64_ref）逐位同口径；scale 落盘仍按合同 dtype 存储。
- **为什么不能用存储化除数**：部署 kernel 的反量化只有一次乘法
  （codes × scale），不存在除法——“模拟部署”应约束存储值而非中间除法；
  把除数先舍到 bf16 会引入 ~0.1-0.2% 偏移，将约 4.55% 的 code 元素推过
  round 边界翻转 ±1（1 code = 1 步长，比 scale 存储误差大约 3 个数量级）。
  MMStar500 实测：尾部 KL max 0.294749（bf16 除数）→ 0.156181（fp32 除数），
  消融数据见实验侧独立文档《2026-09-16-PTQ4ViT-codes除数消融-MMStar500.md》。
- **fp16 scale 下影响可忽略**：fp16 偏移低一个数量级，旧算术在 fp16 臂
  （D/G）实测无伤。
- **实现位置**：`q8_0.py` 的 `search_q8_0_scales` 终点传入 fp32
  `best_scales`（commit `6e8141d`）；搜索网格打分算术（stored-dtype 化除数，
  L253-256 分支）保持不变——打分只影响候选选择，codes 只在终点生成一次。
- **语义锁定**：`tests/test_vision_quant.py::
  test_q8_0_64_bf16_search_scores_the_stored_scale_grid` 断言终点重建 =
  fp32 除数 codes × bf16 存储 scale。

## 3. 视觉 Linear 选择与 padding

calibrator 遍历视觉模型中的 `nn.Linear`，架构 adapter 为每个 Linear 提供 semantic role。
当前 Qwen adapter 使用：


| role                                                    | W8A8           | W8W4A8         |
| ------------------------------------------------------- | -------------- | -------------- |
| `mlp_expand`                                            | Q8_0_64        | Q4_0_64        |
| `attention` / `mlp_reduce` / `projection` / 其他目标 Linear | Q8_0_64        | Q8_0_64        |
| 非目标 tensor                                              | fallback dtype | fallback dtype |


对输入宽度 K 未按 64 对齐的目标 Linear：

- no-padding：该 tensor 不做 Q64，使用 fallback dtype；
- `--vision-quant-pad`：权重输入列补到
K_{stored}=\lceil K/64\rceil\cdot64，新增列严格为 0。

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
       collect moments with basic-quantization baseline
       search Q8/Q4 weight scale
  -> temporarily evaluate all calibrated weights
  -> write vision-quant-plan sidecar
```

视觉前向契约：

```python
model(hidden_states=batch["pixel_values"], grid_thw=batch["image_grid_thw"])
```

teacher 是浮点 merger feature。`FeatureReconstructionObjective` 为：


\mathcal{L}*{feat} =
w*{cos}(1-\overline{\operatorname{CosSim}})
+w_{rel}\frac{\operatorname{MSE}(\hat{z},z)}{E[z^2]+\varepsilon}


最终记录 Cosine、relative L2 和 MSE。

### Hessian 代理

对 Linear 的输入 x_j 和输出梯度 g_i=\partial L/\partial y_i，优先累计逐权重
对角代理：


H_{ij}\approx E[g_i^2x_j^2]


候选 scale 最小化：


\mathcal{E}=\sum_{i,j}H_{ij}(\hat{w}_{ij}-w_{ij})^2


没有逐权重矩阵时可退化为输入/输出二阶矩的因子分解；`metric=mse` 时权重为 1。

### 增强形态：动态 A8 激活模拟 (dA8) 与 Joint 协方差重构目标

作为 PTQ4ViT 的优化特例（已在 `vision_quant.cli` 中正式暴露），支持通过 `--simulate-dynamic-act` 与 `--metric joint` 开启端到端高保真量化：

1. **动态 A8 激活模拟 (`simulate_dynamic_act=True`)**：
   - **机制**：在 Calibration 前向传播中，对所有 Linear 的输入激活执行动态 Group 64 INT8 伪量化（`fake_quantize_dynamic_a8`），使前向特征和 Hessian 统计完全贴合推理环境的激活分布。
   - **代码位置**：`vision_quant/calibration.py` 中的 pre-forward hook。

2. **Block 协方差重构目标 (`metric="joint"`)**：
   - **机制**：抛弃对角 Hessian 假设，直接最小化由输入激活协方差矩阵 $C = \frac{1}{T} X^T X$ 加权的 Block 级重构误差：
     $$\mathcal{E}_{\text{joint}} = \operatorname{Tr}\left( (\hat{W} - W) C (\hat{W} - W)^T \right) = \frac{1}{T} \|(\hat{W} - W) X^T\|_F^2$$
   - **代码位置**：`vision_quant/q8_0.py` 与 `vision_quant/q4_0.py` 中的候选 scale 搜索循环。

3. **确定性校准保证 (`--seed 0` + cuBLAS 固定)**：
   - 校准入口显式调用 `_seed_everything()` 注入种子，并在环境中设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 和 `torch.use_deterministic_algorithms(True)`，确保产出的 sidecar 权重与 scales 100% Bit-for-Bit 逐字节一致。

### Decoder 目标

`DecoderCalibrationRunner` 可把 feature 接到冻结 decoder，使用温度缩放 KL：


\mathcal{L}_{KL}=T^2\operatorname{KL}
(\operatorname{softmax}(\hat{y}/T)\operatorname{softmax}(y/T))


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

无 sidecar 的 basic-quantization 只支持 W8A8；converter 根据 Qwen adapter 对每个输出 tensor 决定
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

当前 calibration loader 覆盖 Qwen3.5 dense 与 MoE 视觉塔；converter 已有 Qwen3VL/YoutuVL adapter。扩展
其他视觉编码器时增加其 Linear/role adapter，不能把结构知识写回共享 sidecar、converter
base 或 mtmd loader。