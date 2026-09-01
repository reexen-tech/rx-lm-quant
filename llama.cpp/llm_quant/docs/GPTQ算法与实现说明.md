# GPTQ 算法与实现说明

## 1. 实现边界

当前 GPTQ 实现面向支持的 Qwen 文本模型，执行逐层、逐 Linear 的 Hessian 感知权重量化，并将物理 Q64 packed blocks 保存到 sidecar。HF 输出目录中的权重是 dequantized staging；真正的量化结果在 sidecar 和由 sidecar 写出的 GGUF 中。

当前 exporter 支持：

- `Q4_0_64`
- `Q4_1_64`
- `Q8_0_64`

当前固定 group size 为 64。`export_gptq_hf.py` 不支持 G32、act-order、static-groups 和 true-sequential 参数。

校准规模可配置：`--n_samples`（默认 128）和 `--seq_len`（默认 512）控制校准集大小；两者会写入 sidecar 的 resume 指纹，换规模后不能复用旧 shard 续跑。

## 2. GPTQ 基本原理

对一个 Linear 权重矩阵进行逐列量化时，GPTQ 使用校准输入建立二阶误差信息。输入样本为 `X` 时，近似 Hessian 与输入协方差相关：

```text
H ≈ X Xᵀ
```

量化某一列产生的误差会通过 Hessian 的逆矩阵传播到尚未处理的列，以降低整个 Linear 输出的误差。实现中对 Hessian 做 damping，并使用 Cholesky 分解得到稳定的求解形式。

与 RTN 只根据权重值独立舍入不同，GPTQ 的 code、scale 和补偿结果依赖校准激活。

## 3. 代码调用链

```text
export_gptq_hf.py
  -> resolve_model_adapter()
  -> load tokenizer/model
  -> gptq.layer_runner.run_gptq()
      -> adapter.layers(model)
      -> capture first-layer inputs
      -> for each decoder layer:
          -> select target Linear modules
          -> register input hooks
          -> collect Hessian observations
          -> GPTQQuantizer.fasterquant()
          -> quantize routed experts when present
          -> propagate dequantized outputs to next layer
          -> write sidecar layer shard
  -> save HF staging and export metadata
```

关键文件：

| 文件 | 职责 |
|---|---|
| `gptq/layer_runner.py` | 逐层校准、量化和层间传播 |
| `gptq/hessian.py` | Hessian 累积、damping、Cholesky 和 GPTQ 求解 |
| `gptq/formats.py` | Q64 格式统一接口 |
| `gptq/q4_0_64.py` | Q4_0_64 code、scale、pack 和 dequant |
| `gptq/q4_1_64.py` | Q4_1_64 code、scale、pack 和 dequant |
| `gptq/q8_0_64.py` | Q8_0_64 code、scale、pack 和 dequant |
| `gptq/expert_quant.py` | routed expert 三维参数量化 |
| `gptq/sidecar.py` | manifest、layer shard 和 source 校验 |
| `gptq/gguf_adapter.py` | sidecar 到 converter/GGUF 的接入 |

## 4. 逐层校准

`run_gptq()` 不要求将完整模型的所有层同时放在 GPU 上，而是按 decoder layer 处理：

1. 运行 embedding，捕获第一层输入和 forward 参数；
2. 将当前 layer 移到量化设备；
3. 为目标 Linear 注册输入 hook；
4. 用校准序列运行当前 layer，收集每个 Linear 的输入；
5. 用输入建立或更新 Hessian；
6. 对目标 Linear 执行 GPTQ；
7. 将当前层的 dequantized 输出继续传给下一层；
8. 释放当前 layer 的设备内存。

如果当前层没有有效校准观察，代码可以使用显式的 RTN fallback；这与正常的 Hessian 感知 GPTQ 路径不同，导出统计会区分两者。

Hessian 接近奇异导致 Cholesky 分解失败时（大校准集下偶发），先以 10 倍步进加大 damping 重试至多 3 次；仍失败则抛出 `GPTQCholeskyFailed`，调用方对该张量回退 RTN，`gptq_export_meta.json` 中的 `method` 记为 `rtn`、`fallback_reason` 记为 `cholesky_failed`。routed expert 路径有相同的兜底。

## 5. Q64 格式

`Q64Format` 抽象统一了：

- 按 64 个权重元素分组；
- scale 计算；
- code 量化和反量化；
- packed byte 布局；
- fixed-point 检查。

量化结果的 packed bytes 保存在 sidecar。converter 会在 HF 输出目录中自动发现唯一的 sidecar manifest，并将对应 blocks 写入 GGUF。验证时，`validate_gptq_gguf.py --sidecar` 应指向 manifest，不应指向单个 layer shard。

## 6. Routed expert 量化

MoE routed expert 参数通常是三维张量：

```text
[num_experts, out_features, in_features]
```

`gptq/expert_quant.py` 根据路由捕获结果选择各 expert 的校准输入，再对 expert 的 gate/up 和 down 投影分别执行量化。`route_squared` 会使用路由权重平方参与 Hessian weighting；`none` 用于不使用该路由加权的对照路径。

routed expert 不是普通 `nn.Linear` 集合，因此由独立的 expert quantization 逻辑处理，并由 `targets.py` 校验专家集合。

## 7. Sidecar 和 HF staging

GPTQ 导出目录通常包含：

```text
model.safetensors                 # dequantized HF staging
gptq_q4_0_64.pt                   # manifest
gptq_q4_0_64.layerNNN.pt          # packed layer shard
gptq_export_meta.json             # 配置和统计
```

sidecar shard 保存 packed blocks、tensor/layer metadata 和来源校验信息。Q64 block
中的 scale 参数使用独立的 16 位存储精度，默认 BF16，也可通过 `--scale-dtype fp16`
选择兼容格式；manifest 和 shard 会记录该值。HF staging 主要用于提供标准 HF 输入、
转换和检查，不应作为普通浮点模型重新量化后替代 sidecar。

staging 落盘 dtype 与模型适配器请求 dtype 一致（transformers 部分版本会静默忽略
加载时的 `dtype=` 参数，exporter 会在加载后强制校正）。staging dtype 与 Q64 scale
存储 dtype 是两个独立概念；从 staging 再执行 RTN 可能改变未命中 `fixed_point` 的
blocks，因此生产路径应直接使用 sidecar。

`fixed_point` 固定检查 packed block 经 dequantize → FP16 staging → 同一 Q64 格式
RTN 后的逐字节稳定性；该 FP16 staging 语义与 scale 使用 BF16 或 FP16 存储无关。

## 8. 两种使用方式

同一个 GPTQ 导出目录支持两条到 GGUF 的路径：

### 8.1 路径 A：sidecar 直写（推荐）

sidecar 与 staging 同目录时，converter 自动发现唯一的 manifest，把 GPTQ 的
packed bytes 原样写入 GGUF：

```bash
python convert_hf_to_gguf.py "$OUT" --outtype f16 --outfile model.gguf
```

`--outtype f16` 只影响非量化张量；sidecar 命中的 Linear 直接以 Q64 格式写入。
产物即最终量化模型，GPTQ 补偿结果 100% 保留，**不能再对它执行 `llama-quantize`**。

### 8.2 路径 B：staging → F16 GGUF → `llama-quantize` RTN

不使用 sidecar（例如 staging 需要单独分发）时，先把 staging 转 F16 GGUF，
再用 `llama-quantize` 做 RTN 重量化：

```bash
python convert_hf_to_gguf.py "$OUT_staging_only" --outtype f16 --outfile model_f16.gguf
./bin/llama-quantize --leave-output-tensor model_f16.gguf model_q4.gguf Q4_0_64
```

该路径是对 dequantized 权重的重新 RTN：绝大多数 block 会还原出与 GPTQ 相同的
codes/scales，但 `fixed_point` 未命中的 block（约 0.002%-0.007%）会退回最近邻
取整，丢失这部分 block 的 Hessian 补偿。两条路径的产物在 wiki KLD 上统计等价；
追求逐 bit 一致或量化收益最大化时用路径 A。

实测参考（Qwen3.5-9B，R1 旋转 + GPTQ Q4_0_64，wiki c4096×32）：

| 路径 | block 差异 | Mean KLD | Same top p |
|---|---|---|---|
| A：sidecar 直写 | —（基准） | 0.0156 | 97.71% |
| B：RTN 重量化 | 0.0018% | 0.0148 | 97.74% |

## 9. 使用和限制

```bash
python export_gptq_hf.py --help
```

常用选项：

- `--bits {4,8}`；
- `--format {Q4_0_64,Q4_1_64,Q8_0_64}`；
- `--n_samples`、`--seq_len`（校准规模，默认 128×512）；
- `--resume`；
- `--max_layers`；
- `--expert-hessian-weighting {none,route_squared}`。

同一输出目录不要放置多个 Q4/Q8 manifest。SpinQuant 之后的 GPTQ 由
`export_spinquant_hf.py` 驱动（先旋转再走同一套 `run_gptq`），校准规模参数同名；
但注意 SpinQuant 的 R2 需要 runtime 支持，仅 R1 旋转的产物可直接走 GGUF 部署
（详见 README 的 SpinQuant 章节）。
