# Qwen3.5-35B-A3B Hugging Face 转 BF16 GGUF 默认各层精度

## 1. 结论

本次转换以以下 Hugging Face 目录为输入：

```text
/mnt/data2/models/Qwen3.5-35B-A3B/
```

转换命令使用了 `--outtype bf16`。转换结果如下：

- Hugging Face 权重共 733 个张量：673 个 `torch.bfloat16`，60 个 `torch.float32`。
- 写出的 GGUF 仍是 733 个张量：432 个 `BF16`，301 个 `F32`。
- 所有大型权重矩阵都写成了 `BF16`，包括 MoE 专家权重、`token_embd.weight` 和 `output.weight`。
- 没有残留 F16，也没有 Q4、Q8 等量化类型。
- `--outtype bf16` 对应 `MOSTLY_BF16`：1D 张量、`*_norm.weight`、路由器、`ssm_conv1d`、`ssm_dt.bias` 等会强制写成 F32。
- 因此存在两类变化：`torch.bfloat16 -> BF16`、`torch.bfloat16 -> F32`；另外 60 个本来就是 `torch.float32` 的张量保持 `F32`。

## 2. 整体精度变化


| 类型             | Hugging Face | BF16 GGUF | 变化                          |
| -------------- | ------------ | --------- | --------------------------- |
| torch.bfloat16 | 673          | —         | 432 个写成 BF16，241 个写成 F32    |
| torch.float32  | 60           | —         | 全部保持 F32                    |
| BF16           | 0            | 432       | 大型权重矩阵                      |
| F32            | 0            | 301       | 1D / norm / 路由器 / 部分 SSM 参数 |
| 总张量            | 733          | 733       | 张量数量不变                      |


模型文件大小：


| 项目          | 大小                                       |
| ----------- | ---------------------------------------- |
| 转换后文件       | 66162.72 MiB（69376637504 字节，约 64.61 GiB） |
| 转换器记录的张量总大小 | 69.4G（SI，与 69.376 GB 一致）                 |
| 张量数量        | 733                                      |


虽然 F32 张量有 301 个，占张量数量的 41.1%，但它们主要是 norm、bias、SSM 状态参数和路由器等较小张量，不能按张量数量推断它们占用了 41.1% 的模型容量。模型的大型权重矩阵基本都已写成 `BF16`。

## 3. 40 层的结构划分

GGUF 中层号从 0 开始。模型包含 40 层，其中有 30 个 SSM/Gated-DeltaNet 层和 10 个全注意力层。


| 层类型   | 层号                                                                | 每层张量精度构成          |
| ----- | ----------------------------------------------------------------- | ----------------- |
| SSM 层 | `0-2, 4-6, 8-10, 12-14, 16-18, 20-22, 24-26, 28-30, 32-34, 36-38` | 11 个 BF16，8 个 F32 |
| 全注意力层 | `3, 7, 11, 15, 19, 23, 27, 31, 35, 39`                            | 10 个 BF16，6 个 F32 |


等价规律：每四层中，前三层是 SSM 层，第四层是全注意力层，即全注意力层满足 `layer_id % 4 == 3`。

## 4. 所有 40 层共有的 MoE 部分

以下张量出现在全部 40 层中。


| 张量名称                         | Hugging Face 精度 | GGUF 精度 | 差异                      |
| ---------------------------- | --------------- | ------- | ----------------------- |
| `attn_norm.weight`           | torch.bfloat16  | F32     | 强制 F32（`*_norm.weight`） |
| `post_attention_norm.weight` | torch.bfloat16  | F32     | 强制 F32（`*_norm.weight`） |
| `ffn_gate_inp.weight`        | torch.bfloat16  | F32     | 专家路由器强制 F32             |
| `ffn_gate_inp_shexp.weight`  | torch.bfloat16  | F32     | 共享专家路由参数强制 F32          |
| `ffn_down_exps.weight`       | torch.bfloat16  | BF16    | 同精度保存                   |
| `ffn_gate_exps.weight`       | torch.bfloat16  | BF16    | 同精度保存                   |
| `ffn_up_exps.weight`         | torch.bfloat16  | BF16    | 同精度保存                   |
| `ffn_down_shexp.weight`      | torch.bfloat16  | BF16    | 同精度保存                   |
| `ffn_gate_shexp.weight`      | torch.bfloat16  | BF16    | 同精度保存                   |
| `ffn_up_shexp.weight`        | torch.bfloat16  | BF16    | 同精度保存                   |


`*_exps.weight` 张量包含全部 256 个专家。因此，所有专家的 down、gate 和 up 矩阵都按 `BF16` 写入，并没有为专家权重单独改成 F16 或量化类型。

## 5. SSM 层特有部分

以下张量出现在 30 个 SSM 层中。


| 张量名称                | Hugging Face 精度 | GGUF 精度 | 差异                       |
| ------------------- | --------------- | ------- | ------------------------ |
| `attn_gate.weight`  | torch.bfloat16  | BF16    | 同精度保存                    |
| `attn_qkv.weight`   | torch.bfloat16  | BF16    | 同精度保存                    |
| `ssm_alpha.weight`  | torch.bfloat16  | BF16    | 同精度保存                    |
| `ssm_beta.weight`   | torch.bfloat16  | BF16    | 同精度保存                    |
| `ssm_out.weight`    | torch.bfloat16  | BF16    | 同精度保存                    |
| `ssm_a`             | torch.float32   | F32     | 不变                       |
| `ssm_conv1d.weight` | torch.bfloat16  | F32     | 强制 F32（`SSM_CONV1D`）     |
| `ssm_dt.bias`       | torch.bfloat16  | F32     | 强制 F32（非 `.weight` / 1D） |
| `ssm_norm.weight`   | torch.float32   | F32     | 不变                       |


将这 9 个 SSM 特有张量与每层共有的 10 个张量相加，每个 SSM 层共有 19 个张量：

- 11 个张量由 `torch.bfloat16` 写成 `BF16`。
- 6 个张量由 `torch.bfloat16` 写成 `F32`。
- 2 个张量由 `torch.float32` 保持 `F32`（`ssm_a`、`ssm_norm.weight`）。

30 个 SSM 层里的 `ssm_a` 和 `ssm_norm.weight` 正好对应 Hugging Face 中全部 60 个 `torch.float32` 张量。

## 6. 全注意力层特有部分

以下张量出现在 10 个全注意力层中。


| 张量名称                 | Hugging Face 精度 | GGUF 精度 | 差异                      |
| -------------------- | --------------- | ------- | ----------------------- |
| `attn_q.weight`      | torch.bfloat16  | BF16    | 同精度保存                   |
| `attn_k.weight`      | torch.bfloat16  | BF16    | 同精度保存                   |
| `attn_v.weight`      | torch.bfloat16  | BF16    | 同精度保存                   |
| `attn_output.weight` | torch.bfloat16  | BF16    | 同精度保存                   |
| `attn_q_norm.weight` | torch.bfloat16  | F32     | 强制 F32（`*_norm.weight`） |
| `attn_k_norm.weight` | torch.bfloat16  | F32     | 强制 F32（`*_norm.weight`） |


将这 6 个全注意力特有张量与每层共有的 10 个张量相加，每个全注意力层共有 16 个张量：

- 10 个张量由 `torch.bfloat16` 写成 `BF16`。
- 6 个张量由 `torch.bfloat16` 写成 `F32`。



## 7. 模型首尾张量


| 张量名称                 | Hugging Face 精度 | GGUF 精度 | 差异                      |
| -------------------- | --------------- | ------- | ----------------------- |
| `token_embd.weight`  | torch.bfloat16  | BF16    | 词嵌入权重按 BF16 保存          |
| `output.weight`      | torch.bfloat16  | BF16    | 输出权重按 BF16 保存           |
| `output_norm.weight` | torch.bfloat16  | F32     | 强制 F32（`*_norm.weight`） |


需要注意：`--outtype bf16` 并不表示 GGUF 内每一个张量都必须是 BF16。1D 张量、norm、路由器和部分 SSM 张量在转换脚本里会被强制写成 F32，即使 Hugging Face 里它们存成 `torch.bfloat16`。

## 8. 与原模型的差异边界

本文中的“原模型”是转换器实际读取的 Hugging Face safetensors，而不是后续再量化得到的 Q4 GGUF。因此，本文可以精确说明的是：

```text
Hugging Face：673 个 torch.bfloat16 + 60 个 torch.float32
    -> convert_hf_to_gguf.py --outtype bf16
BF16 GGUF：432 个 BF16 + 301 个 F32
```

强制写成 F32 的规则来自 `convert_hf_to_gguf.py`：`n_dims <= 1`、名称以 `_norm.weight` 结尾、以及 `FFN_GATE_INP` / `FFN_GATE_INP_SHEXP` / `SSM_CONV1D` 等张量类型。本次转换日志只能直接证明 Hugging Face 到 BF16 GGUF 的变化；后续若再量化到 Q4，属于下一个阶段。

## 9. 文件和验证依据

Hugging Face 输入：

```text
/mnt/data2/models/Qwen3.5-35B-A3B/
```

转换后模型：

```text
/mnt/data2/models/Qwen3.5-35B-A3B/GGUF/Qwen3.5-35B-A3B-bf16.gguf
```

完整逐张量转换日志：

```text
/mnt/data2/models/Qwen3.5-35B-A3B/GGUF/Qwen3.5-35B-A3B-bf16.quantize.log
```

日志记录的转换结果：

```text
architecture = Qwen3_5MoeForConditionalGeneration
outtype = bf16
input tensors = 733
input types = 673 torch.bfloat16 + 60 torch.float32
output types = 432 BF16 + 301 F32
n_tensors = 733
total_size = 69.4G
export = Model successfully exported
```

日期: 2026-08-20