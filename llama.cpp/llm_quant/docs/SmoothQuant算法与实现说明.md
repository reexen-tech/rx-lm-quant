# SmoothQuant 算法与实现说明

## 1. 实现边界

当前 SmoothQuant 实现完成 Step 1：通过校准收集激活统计，并用等价变换将激活 outlier 部分迁移到归一化层和后续 Linear 权重。Step 2 不在 Python 代码中实现，继续使用 `convert_hf_to_gguf.py` 和 `llama-quantize`。

```text
HF model
  -> calibration hooks collect activation scales
  -> smooth_lm() applies equivalent transforms
  -> save float HF
  -> convert_hf_to_gguf.py
  -> llama-quantize
```

## 2. SmoothQuant 基本原理

对前置归一化层输出和后续 Linear 权重使用互相抵消的 channel-wise 变换，使激活范围和权重范围更适合后续量化。实现中的基本 scale 形式为：

```text
scale = act_scale^alpha / weight_scale^(1-alpha)
```

其中 `alpha` 控制激活 outlier 向权重侧迁移的程度。变换包含：

```text
归一化层输出 / scale
后续 Linear 权重 * scale
```

理想情况下，浮点模型的 logits 保持等价，而量化前的数值分布发生变化。

## 3. 代码调用链

```text
export_smoothquant_hf.py
  -> load outer/text config
  -> resolve model adapter
  -> load text model
  -> smoothquant.runner.run_smoothquant()
      -> resolve calibration policy
      -> load or collect activation scales
      -> verify coverage and target structure
      -> smoothquant.smooth.smooth_lm()
  -> save float HF and smoothquant_export_meta.json
```

关键文件：

| 文件 | 职责 |
|---|---|
| `smoothquant/calibration.py` | 校准数据、Linear hook 和 activation scale |
| `smoothquant/smooth.py` | norm/Linear 等价变换和 layer 遍历 |
| `smoothquant/adapters.py` | dense、Qwen3.5 attention 和 MoE 结构适配 |
| `smoothquant/defaults.py` | 按模型类型提供默认 alpha |
| `smoothquant/loading.py` | Qwen3.5 文本塔加载和结构校验 |
| `smoothquant/runner.py` | policy、cache、coverage 和 smoothing 编排 |
| `smoothquant/scripts/export_smoothquant_hf.py` | HF 导出 CLI |
| `smoothquant/scripts/run_smoothquant_experiment.py` | 可选端到端实验编排 |

## 4. 激活校准

`calibration.py` 通过 forward hook 统计每个目标 Linear 的输入激活。校准流程包括：

1. 读取 `pileval` 或本地 JSONL；
2. tokenize、截断并构造固定长度样本；
3. 按 seed 进行样本顺序处理；
4. 对目标 Linear 注册 hook；
5. 统计输入最后一维的 FP32 absmax；
6. 对 Qwen3.5 MoE 记录 router 命中和 expert coverage；
7. 生成 activation scales 和校准状态。

校准目标由模型结构和 SmoothQuant adapter 决定。未知层或缺失 scale 不会静默跳过，`smooth_lm()` 会报告结构错误。

## 5. Dense 模型平滑

Dense Llama/Qwen2/Qwen3 通常分为两组：

```text
input_layernorm        -> q_proj, k_proj, v_proj
post_attention_layernorm -> gate_proj, up_proj
```

`SmoothQuantAdapter` 根据 decoder layer 的结构定位归一化层和目标 Linear，并检查权重、激活 scale 的形状。Qwen3.5 dense 还区分 full attention 和 linear attention 的投影集合。

## 6. Qwen3.5 MoE 平滑

Qwen3.5 MoE 包含 attention、shared expert 和 routed experts。MoE adapter 对不同结构分组处理：

- attention 投影组；
- shared expert gate/up/down 组；
- routed expert 的 gate/up/down 参数；
- router 和 shared expert gate 的补偿逻辑。

expert 权重可能是三维参数，需要按 expert 维度计算和应用 scale。router/expert 的处理还必须保持路由行为和形状契约。coverage 摘要会写入导出 metadata；formal policy 可要求完整 expert coverage。

## 7. 校准模式和 cache

导出 CLI 支持：

- `fixed`：使用 `--n_samples` 和 `--seqlen`；
- `smoke`：使用较小的固定校准规模进行快速检查；
- `formal`：使用更严格的样本范围和 MoE coverage policy。

`runner.py` 为 activation-scale cache 写入 schema、源模型 fingerprint、校准文件 fingerprint、样本/序列参数和 coverage policy 等 metadata。

```bash
# 生成或保存 cache
--act_scales_cache /path/to/act_scales.pt

# 只复用完整且匹配的 cache
--reuse_act_scales

# 恢复匹配的 partial cache
--resume_act_scales
```

`alpha` 不参与 activation-scale cache identity，因此可以在同一匹配 cache 上扫描多个 alpha；每个 alpha 都必须从原始模型重新加载再应用平滑。

## 8. 使用方法

查看参数：

```bash
python llm_quant/smoothquant/scripts/export_smoothquant_hf.py --help
```

基本命令：

```bash
python llm_quant/smoothquant/scripts/export_smoothquant_hf.py \
  --model_path /path/to/model \
  --output_dir /path/to/smoothquant-hf \
  --alpha 0.85 \
  --n_samples 512 \
  --seqlen 512 \
  --calib_data /path/to/calib.jsonl \
  --act_scales_cache /path/to/act_scales.pt
```

输出是普通 FP16/BF16 浮点 HF checkpoint，不是最终量化权重。后续转换：

```bash
python convert_hf_to_gguf.py /path/to/smoothquant-hf \
  --outtype f16 --outfile /path/to/model-smooth-f16.gguf
./build_cuda_q64_noreex/bin/llama-quantize \
  --token-embedding-type f16 --output-tensor-type f16 \
  --leave-output-tensor /path/to/model-smooth-f16.gguf \
  /path/to/model-smooth-Q4_K_64.gguf Q4_K_64
```

## 9. 当前限制

- 当前 Python 侧只实现平滑 Step 1；
- SmoothQuant 的收益依赖最终量化格式，alpha 不能跨格式直接外推；
- Qwen3.5 MoE 需要满足对应文本塔、expert shape 和 coverage policy；
- formal coverage 失败时不能把 smoke 或 partial 结果当作正式完整结果；
- cache 只能复用与 metadata 匹配的模型、校准数据和 policy。
