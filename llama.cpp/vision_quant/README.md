# Qwen3.5 视觉量化

中文 | [English](README_en.md)

`vision_quant` 面向 llama.cpp 现有的 weight-only Q8_0 运行时，对 Qwen3.5
视觉塔执行校准量化。它复用了 PTQ4ViT 的 PTQSL/Hessian 思路，但不宣称复现
论文中的完整 W8A8：`mtmd` 中的激活和 Attention MatMul 仍保持浮点计算。

原理、数据输入、量化步骤和特征重建见
[PTQ4ViT 算法与实现说明](docs/PTQ4ViT算法与实现说明.md)。

## 模块边界

- `vision_quant/ptq4vit/`：PTQ4ViT fake-quant 原语和原有分类校准器。
- `vision_quant/`：Qwen 加载、动态分辨率数据、特征/decoder 目标、
  GGUF 对齐的 Q8_0 搜索、sidecar 产物和 CLI。
- `convert_hf_to_gguf.py`：导出 `--mmproj` 时消费可选的视觉 sidecar。
- `tools/mtmd/` 和 GGML kernel：保持不变。

首版可部署目标为 `attn.qkv`、`attn.proj`、`mlp.linear_fc1` 以及 merger
的两个线性层。`mlp.linear_fc2` 的输入宽度为 4304，不能被 Q8_0 block
大小 32 整除，因此保持 F16。Patch embedding、position embedding、norm
和 bias 延续 converter 的 F32 策略。

## 校准 manifest

输入格式为 JSONL，每行记录一张图片：

```json
{"id":"sample-0001","image":"/absolute/path/image.jpg","sha256":"..."}
```

使用以下命令创建：

```bash
python -m vision_quant.cli make-manifest \
  --output /path/to/calibration.jsonl \
  /path/to/a.jpg /path/to/b.png
```

manifest 中应包含多种图片尺寸。Sidecar 会记录 Qwen processor 为每个样本
实际生成的 `grid_thw` 和视觉 token 数量。

## 阶段 1：特征校准

```bash
python -m vision_quant.cli calibrate \
  --model /mnt/data2/models/Qwen3.5-35B-A3B \
  --manifest /path/to/calibration.jsonl \
  --output /path/to/vision-sidecar \
  --device cuda --dtype bf16
```

校准器只加载 `model.visual.*`，以浮点 merger 输出作为 teacher，并在其他层
保持浮点的条件下独立校准每个目标。Hessian 代理直接累计逐权重对角项
`E[(dL/dy_i)^2 x_j^2]`，使特征损失梯度能够影响每个 Q8_0 block 内的候选排序。
输出产物为：

```text
vision_quant_manifest.json
vision_weights.safetensors
vision_scales.safetensors
```

manifest 包含源 checkpoint 身份、图片哈希和 grid、逐 tensor 搜索误差、
跳过的 tensor，以及最终特征的 Cosine、RelL2 和 MSE。

## 导出

```bash
python convert_hf_to_gguf.py /mnt/data2/models/Qwen3.5-35B-A3B \
  --mmproj --outtype q8_0 \
  --vision-quant-sidecar /path/to/vision-sidecar \
  --outfile /path/to/mmproj-{ftype}.gguf
```

以下情况 converter 会直接拒绝：源模型不匹配、tensor shape 不匹配、
sidecar tensor 未被完整消费、未同时使用 `--mmproj`，或输出类型不是 Q8_0。

导出前可比较特征重建结果：

```bash
python -m vision_quant.cli compare \
  --model /mnt/data2/models/Qwen3.5-35B-A3B \
  --manifest /path/to/calibration.jsonl \
  --sidecar /path/to/vision-sidecar
```

该命令报告 FP、RTN Q8_0 和 PTQ Q8_0 的特征指标。其耗时是 PyTorch
fake-quant 诊断数据，不代表 GGUF 整数 kernel 延迟；部署延迟应使用
`llama-mtmd-cli` 测量。

## 阶段 2：Decoder 目标

`calibrate --objective decoder` 用冻结 decoder 的 KL 提供 Hessian。默认
prompt 为 `Describe this image briefly.`，也可在 manifest 里写每张图的
`prompt`。该阶段不改变 GGUF 格式或运行时格式。

## 验证

运行离线测试：

```bash
python -m pytest vision_quant/tests/test_vision_quant.py -v
python -m pytest vision_quant/tests/test_ptq4vit_core.py -v
```

对于真实产物，使用 `gguf-py/examples/reader.py` 检查 tensor 类型，将最终
视觉 embedding 与 F16 对比，并使用相同的文本 GGUF 和 prompt 运行
`llama-mtmd-cli`。报告结果时必须明确区分 fake-quant、已打包 Q8_0 和真实
整数执行。
