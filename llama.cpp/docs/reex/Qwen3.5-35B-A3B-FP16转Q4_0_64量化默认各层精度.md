# Qwen3.5-35B-A3B FP16 转 Q4_0_64 量化默认各层精度

## 1. 结论

本次量化以以下 F16 GGUF 为输入：

```text
/mnt/data1/share/models/Qwen/Qwen3.5-35B-A3B/GGUF/Qwen3.5-35B-A3B-F16.gguf
```

量化命令使用了 `--pure`，目标类型为 `Q4_0_64`。量化结果如下：

- 原来的 432 个 F16 张量全部转换为 `Q4_0_64`。
- 原来的 301 个 F32 张量全部保持 F32。
- 量化后的 GGUF 中没有残留 F16，也没有 Q5、Q6 等混合精度张量。
- `token_embd.weight` 和 `output.weight` 也被量化为 `Q4_0_64`。
- 不存在“提高精度量化”的层，只有 `F16 -> Q4_0_64` 和 `F32 -> F32` 两种变化。

## 2. 整体精度变化

| 类型 | 原 F16 GGUF | Q4_0_64 GGUF | 变化 |
|---|---:|---:|---|
| F16 | 432 | 0 | 全部量化为 Q4_0_64 |
| Q4_0_64 | 0 | 432 | 每 64 个权重一组，约 4.25 BPW |
| F32 | 301 | 301 | 保持原精度 |
| 总张量 | 733 | 733 | 张量数量不变 |

模型张量大小变化：

| 项目 | 大小 |
|---|---:|
| 量化前 | 66152.24 MiB，16.01 BPW |
| 量化后 | 17633.92 MiB，4.27 BPW |
| 量化后占原大小 | 约 26.66% |
| 大小减少 | 约 73.34% |

虽然 F32 张量有 301 个，占张量数量的 41.1%，但它们主要是 norm、bias、SSM 状态参数和路由器等较小张量，不能按张量数量推断它们占用了 41.1% 的模型容量。模型的大型权重矩阵基本都已转换为 `Q4_0_64`。

## 3. 40 层的结构划分

GGUF 中层号从 0 开始。模型包含 40 层，其中有 30 个 SSM/Gated-DeltaNet 层和 10 个全注意力层。

| 层类型 | 层号 | 每层张量精度构成 |
|---|---|---|
| SSM 层 | `0-2, 4-6, 8-10, 12-14, 16-18, 20-22, 24-26, 28-30, 32-34, 36-38` | 11 个 Q4_0_64，8 个 F32 |
| 全注意力层 | `3, 7, 11, 15, 19, 23, 27, 31, 35, 39` | 10 个 Q4_0_64，6 个 F32 |

等价规律：每四层中，前三层是 SSM 层，第四层是全注意力层，即全注意力层满足 `layer_id % 4 == 3`。

## 4. 所有 40 层共有的 MoE 部分

以下张量出现在全部 40 层中。

| 张量名称 | 原精度 | 量化后精度 | 差异 |
|---|---|---|---|
| `attn_norm.weight` | F32 | F32 | 不变 |
| `post_attention_norm.weight` | F32 | F32 | 不变 |
| `ffn_gate_inp.weight` | F32 | F32 | 专家路由器保持 F32 |
| `ffn_gate_inp_shexp.weight` | F32 | F32 | 共享专家路由参数保持 F32 |
| `ffn_down_exps.weight` | F16 | Q4_0_64 | 量化 |
| `ffn_gate_exps.weight` | F16 | Q4_0_64 | 量化 |
| `ffn_up_exps.weight` | F16 | Q4_0_64 | 量化 |
| `ffn_down_shexp.weight` | F16 | Q4_0_64 | 量化 |
| `ffn_gate_shexp.weight` | F16 | Q4_0_64 | 量化 |
| `ffn_up_shexp.weight` | F16 | Q4_0_64 | 量化 |

`*_exps.weight` 张量包含全部 256 个专家。因此，所有专家的 down、gate 和 up 矩阵都进行了 `Q4_0_64` 量化，并没有为专家权重单独保留 F16。

## 5. SSM 层特有部分

以下张量出现在 30 个 SSM 层中。

| 张量名称 | 原精度 | 量化后精度 | 差异 |
|---|---|---|---|
| `attn_gate.weight` | F16 | Q4_0_64 | 量化 |
| `attn_qkv.weight` | F16 | Q4_0_64 | 量化 |
| `ssm_alpha.weight` | F16 | Q4_0_64 | 量化 |
| `ssm_beta.weight` | F16 | Q4_0_64 | 量化 |
| `ssm_out.weight` | F16 | Q4_0_64 | 量化 |
| `ssm_a` | F32 | F32 | 不变 |
| `ssm_conv1d.weight` | F32 | Q8_0_64 | 沿 channel 维打包 `{C, d_conv}` |
| `ssm_dt.bias` | F32 | F32 | 不变 |
| `ssm_norm.weight` | F32 | F32 | 不变 |

将这 9 个 SSM 特有张量与每层共有的 10 个张量相加，每个 SSM 层共有 19 个张量：

- 11 个张量由 F16 转换为 `Q4_0_64`。
- 1 个张量（`ssm_conv1d.weight`）转换为 `Q8_0_64`。
- 7 个张量保持 F32。

## 6. 全注意力层特有部分

以下张量出现在 10 个全注意力层中。

| 张量名称 | 原精度 | 量化后精度 | 差异 |
|---|---|---|---|
| `attn_q.weight` | F16 | Q4_0_64 | 量化 |
| `attn_k.weight` | F16 | Q4_0_64 | 量化 |
| `attn_v.weight` | F16 | Q4_0_64 | 量化 |
| `attn_output.weight` | F16 | Q4_0_64 | 量化 |
| `attn_q_norm.weight` | F32 | F32 | 不变 |
| `attn_k_norm.weight` | F32 | F32 | 不变 |

将这 6 个全注意力特有张量与每层共有的 10 个张量相加，每个全注意力层共有 16 个张量：

- 10 个张量由 F16 转换为 `Q4_0_64`。
- 6 个张量保持 F32。

## 7. 模型首尾张量

| 张量名称 | 原精度 | 量化后精度 | 差异 |
|---|---|---|---|
| `token_embd.weight` | F16 | Q4_0_64 | 词嵌入权重也被量化 |
| `output.weight` | F16 | Q4_0_64 | 输出权重也被量化 |
| `output_norm.weight` | F32 | F32 | 不变 |

由于使用了 `--pure`，量化器没有为词嵌入层、输出层或其他大型权重矩阵保留 F16/Q6 等更高精度类型。

需要注意：`--pure` 并不表示 GGUF 内每一个张量都必须是 Q4。F32 的 norm、bias、路由器和部分 SSM 张量不属于适合 `Q4_0_64` 块量化的大型矩阵，因此仍按原来的 F32 类型保存。

## 8. 与原模型的差异边界

本文中的“原模型”是量化器实际读取的 F16 GGUF，而不是 Hugging Face 目录中的 BF16 权重。因此，本文可以精确说明的是：

```text
Hugging Face BF16
    -> convert_hf_to_gguf.py
F16 GGUF：432 个 F16 + 301 个 F32
    -> llama-quantize --pure ... Q4_0_64
Q4 GGUF：432 个 Q4_0_64 + 301 个 F32
```

BF16 转换为 F16 是否产生数值变化，属于前一个转换阶段；本次量化日志只能直接证明 F16 GGUF 到 Q4 GGUF 的变化。

## 9. 文件和验证依据

量化后模型：

```text
/mnt/data1/share/models/Qwen/Qwen3.5-35B-A3B/GGUF/Qwen3.5-35B-A3B-Q4_0_64.gguf
```

完整逐张量量化日志：

```text
/mnt/data1/share/models/Qwen/Qwen3.5-35B-A3B/GGUF/Qwen3.5-35B-A3B-Q4_0_64.gguf.quantize.log
```

日志记录的量化器版本和结果：

```text
build = 178 (bc338ab)
target = Q4_0_64
option = --pure
input tensors = 733
input types = 432 F16 + 301 F32
output types = 432 Q4_0_64 + 301 F32
COMMAND_EXIT_CODE = 0
```

日期: 2026-08-11
