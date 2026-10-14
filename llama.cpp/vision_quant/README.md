# Vision Quantization

`vision_quant` 为视觉编码器生成可验证的 Q64 权重 sidecar，并由
`convert_hf_to_gguf.py` 写入带逐 tensor precision plan 的 mmproj GGUF。

当前公开模式：

- `w8a8`：目标视觉 Linear 使用 Q8_0_64，runtime 动态量化 A8。
- `w8w4a8`：`mlp_expand` 使用 Q4_0_64，其余目标 Linear 使用 Q8_0_64，runtime
  仍动态量化 A8。

calibration 默认是 block size 64、FP16 scale、W8A8、BF16 fallback、no-padding。
block size 固定，不是 CLI 参数。没有 `--vision-compute-dtype`。

## 模块边界

- calibration/sidecar 只量化权重，不量化 Attention QK/PV。
- Q64 Linear runtime 对激活按 group 64 动态量化到 INT8。
- `--vision-quant-pad` 只对架构 adapter 选中的未对齐 Linear 补输入列；对应
  MatMul 激活由 mtmd 根据 GGUF plan 局部补零。
- 非目标 tensor 按 `--vision-fallback-dtype` 保存。
- 共享 sidecar、converter 和 runtime 不识别 Qwen 层数、tensor 名或固定 shape；
  当前 converter 有 Qwen3VL/YoutuVL adapter；calibration loader 按 checkpoint 的
  `model_type` / `architectures` 实例化 Qwen3.5 dense 或 MoE 视觉塔。

## Calibration Manifest

manifest 每行一个 JSON object：

```json
{"id":"image-0000","image":"images/image-0000.jpg","sha256":"..."}
```

相对图像路径以 manifest 所在目录解析。也可以生成确定性的 ImageNet 子集：

```bash
python vision_quant/scripts/generate_image_data.py \
  --dataset /path/to/arrow-or-dataset-dir \
  --output /path/to/calibration \
  --start 0 --count 256 --seed 0
```

脚本拒绝覆盖已有输出。

## PTQ4ViT Calibration

默认 W8A8 / FP16 scale / no-padding：

```bash
python -m vision_quant.cli calibrate \
  --model /path/to/Qwen3.5-35B-A3B \
  --manifest /path/to/calibration.jsonl \
  --output /path/to/new-sidecar \
  --device cuda:0 --dtype bf16
```

显式选择 BF16 scale、mixed mode 和通用 Linear padding：

```bash
python -m vision_quant.cli calibrate \
  --model /path/to/Qwen3.5-35B-A3B \
  --manifest /path/to/calibration.jsonl \
  --output /path/to/new-sidecar \
  --device cuda:0 --dtype bf16 \
  --vision-quant-mode w8w4a8 \
  --vision-scale-dtype bf16 \
  --vision-fallback-dtype bf16 \
  --vision-quant-pad
```

### 生产推荐：PTQ4ViT (dA8 + Joint) 增强形态

作为 PTQ4ViT 的优化特例（当前集成在 `vision_quant.cli` 中，后续将独立为子模块），推荐开启 **动态 A8 激活模拟 (`--simulate-dynamic-act`)** 与 **Block 协方差重构目标 (`--metric joint`)**。该组合完全消除了推理时 INT8 激活失配，在 MMStar500 上大幅削减尾部误差（KL max 从 0.274 降至 0.123，超越 basic-quantization 基准）：

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m vision_quant.cli calibrate \
  --model /path/to/Qwen3.5-35B-A3B \
  --manifest /path/to/calibration.jsonl \
  --output /path/to/da8-joint-sidecar \
  --device cuda:0 --dtype bf16 \
  --vision-scale-dtype bf16 \
  --vision-quant-pad \
  --metric joint \
  --simulate-dynamic-act \
  --seed 0
```

> **注**：指定 `--seed 0` 并设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 可确保校准过程 100% Bit-for-Bit 确定性复现。

公开量化与校准参数：

```text
--vision-quant-mode {w8a8,w8w4a8}
--vision-scale-dtype {fp16,bf16}
--vision-fallback-dtype {f16,bf16,f32}
--vision-quant-pad
--metric {hessian,mse,joint}
--simulate-dynamic-act
--seed <int>
```

calibrator 遍历视觉模型中的 `nn.Linear`。未对齐目标在 no-padding 模式下使用
fallback dtype；启用 padding 后补到下一个 64 倍数。W8W4A8 只把 semantic role 为
`mlp_expand` 的目标权重保存为 Q4，其余目标为 Q8。

Hessian 模式累计逐权重对角代理
`E[(dL/dy_i)^2 x_j^2]`，MSE 模式使用均匀权重。产物固定为：

```text
vision_quant_manifest.json
vision_weights.safetensors
vision_scales.safetensors
```

新部署 sidecar 的 format 为 `vision-quant-plan`。manifest 同时记录 checkpoint 和
calibration identity、逐 tensor format/role、logical/stored shape、fallback tensor、
feature metrics、文件 SHA256 与完整 source-plan digest。

## GPTQ

Q8 GPTQ 可写 `vision-quant-plan` 并直接导出：

```bash
python -m vision_quant.cli gptq-calibrate \
  --model /path/to/Qwen3.5-35B-A3B \
  --manifest /path/to/calibration.jsonl \
  --output /path/to/new-gptq-sidecar \
  --device cuda:0 --dtype bf16 \
  --format Q8_0_64 \
  --vision-scale-dtype fp16 \
  --vision-fallback-dtype bf16 \
  --vision-quant-pad
```

GPTQ 默认保持 no-padding；启用 --vision-quant-pad 后，选中的未对齐 Qwen Vision
Linear 输入会补到下一个 64 倍数，并在 deployable sidecar policy 中记录 pad: true。
Q4 GPTQ 仍是 analysis-only 格式，只允许 BF16 scale，Vision converter 不接受它。

## GGUF 导出

从 sidecar 导出时 policy 只来自 sidecar，不能重复传 mode/scale/fallback/pad：

```bash
python convert_hf_to_gguf.py /path/to/Qwen3.5-35B-A3B \
  --mmproj --outtype q8_0_64 \
  --vision-quant-sidecar /path/to/new-sidecar \
  --outfile /path/to/mmproj.gguf
```

无 sidecar 的 W8A8 basic-quantization：

```bash
python convert_hf_to_gguf.py /path/to/Qwen3.5-35B-A3B \
  --mmproj --outtype q8_0_64 \
  --vision-quant-mode w8a8 \
  --vision-scale-dtype fp16 \
  --vision-fallback-dtype bf16 \
  --outfile /path/to/mmproj.gguf
```

`--vision-scale-dtype`、`--vision-fallback-dtype` 和 `--vision-quant-pad` 只有在
无 sidecar 且显式传 `--vision-quant-mode` 时可用。W8W4A8 basic-quantization 不支持，必须提供
带逐 tensor Q4/Q8 决策的 sidecar。

旧 CLI 参数和旧 fixed-contract GGUF 不兼容；请重新 calibration/export。旧 sidecar
即使能用于历史分析，也不能通过 `VisionQuantGGUFAdapter` 导出新 GGUF。

## Runtime Build

FP16-scale plan：

```bash
cmake -S . -B cuda_fp16scale_vision_q64 \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DGGML_USE_REEX_Q64=ON -DGGML_REEX_BF16_SCALE=OFF
```

BF16-scale plan：

```bash
cmake -S . -B cuda_bf16scale_fa_vision_q64 \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DGGML_USE_REEX_Q64=ON -DGGML_REEX_BF16_SCALE=ON
```

可选的视觉专用 DSP SFU profile 只作用于 CLIP CUDA backend；文本 backend 保持
native。该能力默认不编译，与 `GGML_REEX_LUT` 互斥：

```bash
cmake -S . -B cuda_bf16scale_vision_sfu_q64 \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DGGML_USE_REEX_Q64=ON -DGGML_REEX_BF16_SCALE=ON \
  -DGGML_REEX_LUT=OFF -DGGML_REEX_LUT_SFU=ON \
  -DGGML_REEX_VISION_SFU=ON

LLAMA_REEX_VISION_SFU=1 \
  ./cuda_bf16scale_vision_sfu_q64/bin/llama-mtmd-cli ...
```

未设置 `LLAMA_REEX_VISION_SFU=1` 时，同一 binary 的 CLIP CUDA 数学保持 native；
CPU 不支持该 profile。覆盖和 native 保留项见
[`docs/reex/OUR_CHANGES.md`](../docs/reex/OUR_CHANGES.md#视觉专用-dsp-sfu-profile)。

loader 会拒绝 scale dtype 与 build 不匹配的 GGUF。它从 plan 数组验证实际 tensor
set/type/shape，并在具体 `ggml_tensor` 上设置 strict Q64 flag；CUDA 不按 tensor 名判断。

## 配对消融

按 semantic role 把一组量化 tensor 移到 fallback：

```bash
python vision_quant/scripts/derive_paired_sidecar.py \
  --source /path/to/padded-sidecar \
  --output /path/to/paired-sidecar \
  --drop-role mlp_reduce \
  --expected-drop 27 \
  --report /path/to/derive.json
```

检查 sidecar，以及可选 GGUF A/B identity：

```bash
python vision_quant/scripts/check_ab_identity.py \
  --sidecar-a /path/to/a --sidecar-b /path/to/b \
  --drop-role mlp_reduce --expected-drop 27 \
  --output /path/to/identity.json
```

工具从 plan 推导 role、dtype 和 shape，不包含固定 contract 映射；`expected-drop` 是实验
验收条件，必须显式传入。

## 验证

```bash
python -m pytest -q \
  vision_quant/tests/test_vision_plan.py \
  vision_quant/tests/test_vision_quant.py \
  vision_quant/tests/test_vision_gptq.py \
  vision_quant/tests/test_ablation_tools.py

python -m ruff check vision_quant conversion/base.py conversion/qwen3vl.py \
  convert_hf_to_gguf.py

ctest --test-dir cuda_fp16scale_vision_q64 \
  -R reex-q64-strict-dispatch --output-on-failure
```
