# Qwen3.5 视觉量化

中文 | [English](README_en.md)

`vision_quant` 面向 llama.cpp 现有的 weight-only Q8_0 运行时，对 Qwen3.5
视觉塔执行校准量化。它复用了 PTQ4ViT 的 PTQSL/Hessian 思路，但不宣称复现
论文中的完整 W8A8：`mtmd` 中的激活和 Attention MatMul 仍保持浮点计算。

原理、数据输入、量化步骤和特征重建见
[PTQ4ViT 算法与实现说明](docs/PTQ4ViT算法与实现说明.md)。
原始 / 现状 / 目标 dtype 与 clip 算子精度由本文的 strict contract 章节说明。

## 模块边界

- `vision_quant/ptq4vit/`：PTQ4ViT fake-quant 原语和原有分类校准器。
- `vision_quant/`：Qwen 加载、动态分辨率数据、特征/decoder 目标、
  GGUF 对齐的 Q8_0 搜索、sidecar 产物和 CLI。
- `convert_hf_to_gguf.py`：导出 `--mmproj` 时消费可选的视觉 sidecar。
- `tools/mtmd/` 和 GGML kernel：实现 strict W8A8/BF16 loader contract、BF16
  精度边界及对应运行时路径。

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

### 从 Arrow 导出校准图片

`generate_image_data.py` 是 Vision quant calibration image exporter：它从
Hugging Face Arrow 数据集导出固定 JPEG 子集，并生成包含每个 JPEG SHA256 的
`calibration.jsonl`。它不是 vision-perplexity dataset producer。

```bash
python vision_quant/scripts/generate_image_data.py \
  --data-files dataset/train-*.arrow \
  --output-dir calibration-images \
  --start 0 --count 256 --seed 0
```

脚本拒绝覆盖已有输出目录。`generate_image_data()` 严格按传入 dataset 的现有顺序
导出；CLI 则在加载 Arrow 文件后先执行 `shuffle(seed=...)`，再选择
`[start, start + count)`。相同输入、顺序、参数和图像编码环境会得到相同文件名与
manifest；JPEG 字节及其 SHA256 不保证跨 Pillow 版本完全一致。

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

## GPTQ W8A8/BF16 校准

GPTQ 路径量化同一组 83 个可部署 Linear，物理格式固定为 group-64
`Q8_0_64`，权重 scale 为 BF16。校准按 Transformer block 顺序传播已经量化的
上游权重，一次只保留当前 block 目标 Linear 的完整 Hessian。默认 Hessian 使用动态 A8
quantize/dequantize 后的输入；每张图最多采样固定数量的 token，并按图归一化，
避免高分辨率图片仅因 token 更多而主导校准。

```bash
python -m vision_quant.cli gptq-calibrate \
  --model /mnt/data2/models/Qwen3.5-35B-A3B \
  --manifest /path/to/calibration.jsonl \
  --output /path/to/vision-gptq-sidecar \
  --device cuda --dtype bf16 \
  --max-samples 32 --max-tokens-per-image 4096
```

严格 GGUF 导出会直接写入 sidecar 可重现的 packed blocks，其余 251 个 tensor
保存为 BF16。算法由 sidecar format 自动推导（PTQ/GPTQ BF16 Q8_0_64 sidecar
对应 PTQ4ViT/GPTQ；无 sidecar 则 RTN）：

```bash
python convert_hf_to_gguf.py /mnt/data2/models/Qwen3.5-35B-A3B \
  --mmproj --outtype q8_0_64 \
  --vision-quant-contract w8a8-bf16-v1 \
  --vision-quant-sidecar /path/to/vision-gptq-sidecar \
  --outfile /path/to/mmproj-vision-GPTQ-W8A8-BF16.gguf
```

RTN 导出无需 sidecar：

```bash
python convert_hf_to_gguf.py /mnt/data2/models/Qwen3.5-35B-A3B \
  --mmproj --outtype q8_0_64 \
  --vision-quant-contract w8a8-bf16-v1 \
  --outfile /path/to/mmproj-vision-RTN-W8A8-BF16.gguf
```

PTQ4ViT 导出示例：

```bash
python convert_hf_to_gguf.py /mnt/data2/models/Qwen3.5-35B-A3B \
  --mmproj --outtype q8_0_64 \
  --vision-quant-contract w8a8-bf16-v1 \
  --vision-quant-sidecar /path/to/vision-ptq4vit-sidecar \
  --outfile /path/to/mmproj-vision-PTQ4ViT-W8A8-BF16.gguf
```

**向后兼容说明：**
- 旧 CLI `--vision-rtn-w8a8-bf16` / `--vision-ptq4vit-w8a8-bf16` /
  `--vision-gptq-w8a8-bf16` 已删除。请改用 `--vision-quant-contract w8a8-bf16-v1`。
- 旧三种 GGUF contract `rtn-w8a8-bf16-v1` / `ptq4vit-w8a8-bf16-v1` /
  `gptq-w8a8-bf16-v1` 不再被 runtime 接受。必须从 HF checkpoint / sidecar 用
  `--vision-quant-contract w8a8-bf16-v1` 重新导出。所有导出均写入统一的
  `w8a8-bf16-v1` contract，`reex.vision.weight_quantization` 保留算法 provenance
  信息。

该路径只改变离线权重 code/scale，不改变动态 A8 kernel，也不替代 Sage
Attention 内部的 Q/K/V 动态量化。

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
python -m pytest vision_quant/tests/test_vision_gptq.py -v
python -m pytest vision_quant/tests/test_generate_image_data.py -v
```

对于真实产物，使用 `gguf-py/examples/reader.py` 检查 tensor 类型，将最终
视觉 embedding 与 F16 对比，并使用相同的文本 GGUF 和 prompt 运行
`llama-mtmd-cli`。报告结果时必须明确区分 fake-quant、已打包 Q8_0 和真实
整数执行。
