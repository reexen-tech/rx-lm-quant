# GPTQ 算法与实现说明

## 1. 实现边界

当前 GPTQ 实现面向支持的 Qwen 文本模型，执行逐层、逐 Linear 的 Hessian 感知权重量化，并将物理 Q64 packed blocks 保存到 sidecar。HF 输出目录中的权重是 dequantized staging；真正的量化结果在 sidecar 和由 sidecar 写出的 GGUF 中。

当前 exporter 支持：

- `Q4_0_64`
- `Q4_1_64`
- `Q8_0_64`

当前固定 group size 为 64。`export_gptq_hf.py` 不支持 G32、act-order、static-groups 和 true-sequential 参数。

校准规模可配置：`--n_samples`（默认 128）和 `--seq_len`（默认 512）控制校准集大小；两者会写入 sidecar 的 resume 指纹，换规模后不能复用旧 shard 续跑。

策略是权重量化、优先数值正确：层间必须等本层量化完再前向，因此比 basic-quantization 慢。激活只在构造 Hessian 时升到 FP32；推理图里 leftover BF16 的计算仍走 C1（见第 8.3 节），不是激活 BF16 bus。

### 1.1 量化范围

目标层由 `llm_quant/targets.py` 白名单校验，未识别层不会静默量化。

Qwen3.5 MoE（`qwen3_5_moe`）量化：

- full-attention 层：`self_attn.{q,k,v,o}_proj` 与 `mlp.shared_expert.{gate,up,down}_proj`；
- linear-attention 层：`linear_attn.in_proj_*`、`linear_attn.out_proj` 与同一套 shared expert；
- routed experts：`mlp.experts` 的三维 `gate_up` / `down`；
- 显式排除：`mlp.shared_expert_gate`。

下列张量**不进入 GPTQ**：`token_embd`、`lm_head`（GGUF 名多为 `output`）、norm、router、SSM（`A_log`/`ssm_a`、`dt_bias`/`ssm_dt`）以及 bias。`linear_attn.conv1d` / `ssm_conv1d.weight` 也不走 GPTQ，但量化 GGUF 写出时由 converter / `llama-quantize` 打成 **`Q8_0_64`**（沿 channel 维）。其余 leftover 的落盘 dtype 由 converter 的 `--outtype` 决定；配合 `--reex-outtype-all` 可把原先强制 F32 的类别一并写成 `--outtype`。

## 2. GPTQ 基本原理

对一个 Linear 权重矩阵进行逐列量化时，GPTQ 使用校准输入建立二阶误差信息。输入样本为 `X` 时，近似 Hessian 与输入协方差相关：

```text
H ≈ X Xᵀ
```

量化某一列产生的误差会通过 Hessian 的逆矩阵传播到尚未处理的列，以降低整个 Linear 输出的误差。实现中对 Hessian 做 damping，并使用 Cholesky 分解得到稳定的求解形式。

与 basic-quantization 只根据权重值独立舍入不同，GPTQ 的 code、scale 和补偿结果依赖校准激活。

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
| `gptq/scale.py` | Q64 block scale 存储 dtype（默认 BF16） |
| `gptq/expert_quant.py` | routed expert 三维参数量化 |
| `gptq/sidecar.py` | manifest、layer shard 和 source 校验 |
| `gptq/gguf_adapter.py` | sidecar 到 converter/GGUF 的接入 |
| `llm_quant/targets.py` | Linear / expert 白名单 |
| `convert_hf_to_gguf.py` | `--outtype`、`--reex-outtype-all`、`--no-mtp` |
| `conversion/base.py` | sidecar 优先写出；leftover 跟 `_gptq_requested_ftype` |
| `src/llama-graph.cpp` | leftover norm/bias C1：非 F32 则 `ggml_cast` 到 F32 |
| `src/models/qwen35.cpp` / `qwen35moe.cpp` | leftover SSM 权重 C1 cast |

### 3.1 端到端改动地图

| 阶段 | 行为 |
|---|---|
| 校准 | 权重 GPTQ；Hessian 在 FP32 构造；逐层、逐 Linear、逐 expert；sidecar 记录 `scale_dtype` |
| 转换 | sidecar 命中的 tensor 原样写 Q64；未命中 tensor 用 `--outtype`；`--reex-outtype-all` 跳过强制 F32 |
| 运行时 | `GGML_REEX_BF16_SCALE` 解释 Q64 block 内的 BF16 scale；leftover BF16 经 C1 cast 后仍按 F32 MUL/ADD |

`conversion/base.py` 用 `_gptq_requested_ftype` 记住 CLI 的 `--outtype`。有 sidecar 时 leftover 跟该值，而不是 sidecar 的 `MOSTLY_Q8_0_64` 文件类型，避免把 `token_embd` / `lm_head` 误做成 basic-quantization Q8。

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

校准 forward 可以仍是模型权重的 BF16；`gptq/hessian.py` 把观察升到 FP32：`H_sum` 为 `float32`，`add_batch` 将 `inp` `.to(float32)` 再 `addmm_`，权重克隆为 `float32` 后求解。`H = H_sum * (2 / n_tokens)`，damping 默认 1%，lazy block 128。层内先量化已 hook 的 Linear，再量化 routed experts；任一时刻只保留当前算子/expert 的 Hessian。

如果当前层没有有效校准观察，代码可以使用显式的 basic-quantization fallback；这与正常的 Hessian 感知 GPTQ 路径不同，导出统计会区分两者。

Hessian 接近奇异导致 Cholesky 分解失败时（大校准集下偶发），先以 10 倍步进加大 damping 重试至多 3 次；仍失败则抛出 `GPTQCholeskyFailed`，调用方对该张量回退 basic-quantization，`gptq_export_meta.json` 中的 `method` 记为 `basic-quantization`、`fallback_reason` 记为 `cholesky_failed`。routed expert 路径有相同的兜底。

## 5. Q64 格式

`Q64Format` 抽象统一了：

- 按 64 个权重元素分组；
- scale 计算；
- code 量化和反量化；
- packed byte 布局；
- fixed-point 检查。

量化结果的 packed bytes 保存在 sidecar。converter 会在 HF 输出目录中自动发现唯一的 sidecar manifest，并将对应 blocks 写入 GGUF。验证时，`validate_gptq_gguf.py --sidecar` 应指向 manifest，不应指向单个 layer shard。

Q64 block 内的 16 位 scale 由 `--scale-dtype` 控制，默认 BF16（`gptq/scale.py` 的 `DEFAULT_SCALE_DTYPE`）。相对 FP16，BF16 能表示更小的非零 scale，减少「权重很小、scale 在 FP16 下下溢成 0」的情况。该 dtype 与 leftover 的 `--outtype` 无关。

`Q8_0_64` 在 `q8_0_64.py` 的 `_project_to_quant_grid` 中按三档投影（避免极小 scale 的 FP32 reciprocal 溢出）：

| 条件 | 行为 |
|---|---|
| `scale == 0` | 投影为 0（权重保持零） |
| `0 < \|s\| ≤ 1 / max_f32` | `values / s`（直接除法） |
| 其余非零 | `values * (1 / s)`（与参考实现相同的 reciprocal 路径） |

`Q4_0_64` / `Q4_1_64` 当前仍用 `reciprocal` 路径，没有这套除法分支。

## 6. Routed expert 量化

MoE routed expert 参数通常是三维张量：

```text
[num_experts, out_features, in_features]
```

`gptq/expert_quant.py` 根据路由捕获结果选择各 expert 的校准输入，再对 expert 的 gate/up 和 down 投影分别执行量化。默认 `route_squared` 会使用路由权重平方参与 Hessian weighting；`none` 用于不使用该路由加权的对照路径。一次只活一个 expert 的 Hessian。

当前 `export_gptq_hf.py` **没有 `--expert-devices`**：routed expert 在 `--device` 上串行。旧树里的多卡专家并行已去掉；需要加速时只能把整个校准任务放到更大显存的单卡，或自行拆层 `--max_layers` / `--resume`。

routed expert 不是普通 `nn.Linear` 集合，因此由独立的 expert quantization 逻辑处理，并由 `targets.py` 校验专家集合。

## 7. Sidecar 和 HF staging

GPTQ 导出目录通常包含：

```text
model.safetensors                 # dequantized HF staging
gptq_q8_0_64.pt                   # manifest
gptq_q8_0_64.layerNNN.pt          # packed layer shard
gptq_export_meta.json             # 配置和统计
```

sidecar shard 保存 packed blocks、tensor/layer metadata 和来源校验信息。Q64 block
中的 scale 参数使用独立的 16 位存储精度，默认 BF16，也可通过 `--scale-dtype fp16`
选择兼容格式；manifest 和 shard 会记录该值。HF staging 主要用于提供标准 HF 输入、
转换和检查，不应作为普通浮点模型重新量化后替代 sidecar。

GPTQ 混合 GGUF 导出涉及三个相互独立的 dtype 概念：

| 概念 | 控制参数/来源 | 作用对象 |
|---|---|---|
| packed GPTQ 格式 | sidecar 的 `format` | GPTQ 命中的权重，例如 `Q8_0_64` |
| Q64 scale dtype | exporter 的 `--scale-dtype` | 每个 Q64 block 内的 16 位 scale，默认 BF16 |
| 未量化 fallback dtype | converter 的 `--outtype` | sidecar 未命中的 tensor |

sidecar 会把 GGUF file type metadata 设为对应的 Q64 类型，但不会覆盖保存下来的
fallback outtype。转换时，sidecar 命中的 tensor 在普通 dtype 选择前直接写出 packed
bytes；因此切换未量化 tensor 的 F16/BF16 保存方式不会改变 GPTQ packed bytes。

leftover 写成 BF16 只改变**存储**。C1 路径在 `build_norm` 和 Qwen3.5 SSM 图里把非 F32 权重 `ggml_cast` 到 F32 再 MUL/ADD，计算仍是 F32。C2（kernel 内 `F32×BF16→F32`）尚未实现。`GGML_REEX_BF16_PIPELINE` 是另一条激活截 BF16 实验，不是 leftover `--outtype bf16` 的必要条件。

staging 落盘 dtype 与模型适配器请求 dtype 一致（transformers 部分版本会静默忽略
加载时的 `dtype=` 参数，exporter 会在加载后强制校正）。staging dtype 与 Q64 scale
存储 dtype 是两个独立概念；从 staging 再执行 basic-quantization 可能改变未命中 `fixed_point` 的
blocks，因此生产路径应直接使用 sidecar。

`fixed_point` 固定检查 packed block 经 dequantize → FP16 staging → 同一 Q64 格式
basic-quantization 后的逐字节稳定性；该 FP16 staging 语义与 scale 使用 BF16 或 FP16 存储无关。

## 8. 两种使用方式

同一个 GPTQ 导出目录支持两条到 GGUF 的路径：

### 8.1 路径 A：sidecar 直写（推荐）

sidecar 与 staging 同目录时，converter 自动发现唯一的 manifest，把 GPTQ 的
packed bytes 原样写入 GGUF：

```bash
python convert_hf_to_gguf.py "$OUT" \
  --outtype bf16 \
  --reex-outtype-all \
  --no-mtp \
  --outfile model-gptq-Q8_0_64-bf16.gguf
```

`--no-nextn` 仍是 `--no-mtp` 的别名。

这是 Qwen3.5-35B-A3B 当前推荐的 `Q8_0_64 + BF16` 路径。对于
`Q8_0_64` sidecar，结果满足：

- GPTQ 命中的 tensor 保持 sidecar 中的 `Q8_0_64` packed bytes；
- embedding、lm_head、norm、router、shared router、SSM conv、A_log、dt_bias 和
  其他 sidecar 未命中的 tensor 全部写为 BF16；
- GGUF file type metadata 仍为 `MOSTLY_Q8_0_64`。

`--reex-outtype-all` 用于跳过 converter 对一维 tensor、norm、router、SSM、bias
等类别的强制 F32 规则。只指定 `--outtype bf16` 时，普通二维 fallback tensor 会
使用 BF16，但上述类别仍保持 F32。`--outtype auto` 在 GPTQ sidecar 路径中暂时
保留 legacy F16 fallback；需要全 BF16 时必须显式给出上面的两个参数。

`--reex-outtype-all` 是 converter 的全局 override，不表示保留源 checkpoint dtype。
与 `--outtype bf16` 配合时，原本为 F32 的 A_log、dt_bias、SSM conv、norm、router
等未量化 tensor 也会转换为 BF16。这是当前 Qwen3.5-35B-A3B 目标组合的显式选择；
用于其他模型前需要单独确认 runtime 支持和数值影响。

`--no-mtp` 排除辅助的 MTP/NextN speculative draft tensor，只导出主模型；它不
控制 tensor 的量化类型。当前 Qwen3.5-35B-A3B checkpoint 有 1 个 MTP 层，但 GPTQ
sidecar 只量化 40 层主模型。省略 `--no-mtp` 时，该 MTP 层会随主模型写入，并在
当前 `--outtype bf16 --reex-outtype-all` 组合下保存为 BF16。若需要 speculative
decoding，应先用 `--no-mtp` 导出 target，再通过单独一次 `--mtp` 转换导出 draft。

不要用 `--outtype q8_0_64`（那是 converter basic-quantization，不是 GPTQ sidecar）。

兼容旧导出行为时仍可使用：

```bash
python convert_hf_to_gguf.py "$OUT" \
  --outtype f16 \
  --no-mtp \
  --outfile model-gptq-legacy.gguf
```

该兼容命令将普通 fallback tensor 写为 F16，并保留 converter 强制 F32 的类别。
无论选择哪种 fallback，sidecar 命中的 Linear 都直接以 Q64 格式写入。产物即最终
量化模型，GPTQ 补偿结果 100% 保留，**不能再对它执行 `llama-quantize`**。

F16 和 BF16 都占 2 bytes；这里选择 BF16 的主要目的，是保留 BF16 checkpoint
的动态范围和数值语义，而不是缩小 GGUF 文件。使用 BF16 scale 的 Q64 模型需要
匹配的 runtime；当前工作区验证构建为
`build_cuda_scale_bf16/bin/llama-perplexity`。

### 8.2 路径 B：staging → F16 GGUF → `llama-quantize` basic-quantization

不使用 sidecar（例如 staging 需要单独分发）时，先把 staging 转 F16 GGUF，
再用 `llama-quantize` 做 basic-quantization 重量化：

```bash
python convert_hf_to_gguf.py "$OUT_staging_only" --outtype f16 --outfile model_f16.gguf
./bin/llama-quantize --leave-output-tensor model_f16.gguf model_q4.gguf Q4_0_64
```

该路径是对 dequantized 权重的重新 basic-quantization：绝大多数 block 会还原出与 GPTQ 相同的
codes/scales，但 `fixed_point` 未命中的 block（约 0.002%-0.007%）会退回最近邻
取整，丢失这部分 block 的 Hessian 补偿。两条路径的产物在 wiki KLD 上统计等价；
追求逐 bit 一致或量化收益最大化时用路径 A。

实测参考（Qwen3.5-9B，R1 旋转 + GPTQ Q4_0_64，wiki c4096×32）：

| 路径 | block 差异 | Mean KLD | Same top p |
|---|---|---|---|
| A：sidecar 直写 | —（基准） | 0.0156 | 97.71% |
| B：basic-quantization 重量化 | 0.0018% | 0.0148 | 97.74% |

### 8.3 编译与 leftover C1

读 **BF16 Q64 scale** 需要 `GGML_REEX_BF16_SCALE=ON`。加载 **leftover BF16** 还需要带 C1 `ggml_cast` 的二进制（CPU `binary-ops` 没有 `src0=F32, src1=BF16`）。完整 cmake 矩阵见 [REEX_Q64_USAGE.md](../../docs/reex/REEX_Q64_USAGE.md)；推荐评测构建：

```bash
cmake -B build_cuda_scale_bf16 -DGGML_CUDA=ON \
  -DGGML_USE_REEX_Q64=ON \
  -DGGML_REEX_BF16_SCALE=ON \
  -DLLAMA_BUILD_TOOLS=ON
cmake --build build_cuda_scale_bf16 --config Release --target llama-perplexity -j
```

默认不要开 `GGML_REEX_BF16_PIPELINE`：那是层间激活截 BF16，和 leftover 存 BF16 不是同一条实验。C1 改动之后必须重编再评测。

```bash
./build_cuda_scale_bf16/bin/llama-perplexity \
  -m model-gptq-Q8_0_64-bf16.gguf -f "$WT103" \
  -ngl 99 -c 4096 --chunks 32
```

KL 对照应使用同一二进制打出的 F16 logits。GPTQ sidecar 不含 MTP 时，转换必须 `--no-mtp`。

## 9. 使用和限制

```bash
python export_gptq_hf.py --help
```

推荐 Qwen3.5-35B-A3B 的 Q8 校准：

```bash
CUDA_VISIBLE_DEVICES=0 python export_gptq_hf.py \
  --model_path /path/to/Qwen3.5-35B-A3B \
  --output_dir /path/to/hf \
  --device cuda \
  --bits 8 --format Q8_0_64 \
  --scale-dtype bf16 \
  --expert-hessian-weighting route_squared \
  --n_samples 128 --seq_len 512
```

`--scale-dtype bf16` 可省略（已是默认）。导出结束后 CLI 会提示下一步
`--outtype bf16 --reex-outtype-all --no-mtp`。

常用选项：

- `--bits {4,8}`；
- `--format {Q4_0_64,Q4_1_64,Q8_0_64}`；
- `--scale-dtype {bf16,fp16}`（Q64 block scale，默认 BF16）；
- `--n_samples`、`--seq_len`（校准规模，默认 128×512）；
- `--resume`；
- `--max_layers`；
- `--expert-hessian-weighting {none,route_squared}`。

当前没有 `--expert-devices`。同一输出目录不要放置多个 Q4/Q8 manifest。SpinQuant 之后的 GPTQ 由
`export_spinquant_hf.py` 驱动（先旋转再走同一套 `run_gptq`），校准规模参数同名；
但注意 SpinQuant 的 R2 需要 runtime 支持，仅 R1 旋转的产物可直接走 GGUF 部署
（详见 README 的 SpinQuant 章节）。
