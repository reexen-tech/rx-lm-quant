# Vision Quantization

`vision_quant` calibrates Q64 vision-encoder weights, writes a verified sidecar,
and lets `convert_hf_to_gguf.py` emit an mmproj GGUF with a per-tensor precision
plan.

Public modes:

- `w8a8`: selected vision Linear weights use Q8_0_64; runtime activations are
  dynamically quantized to A8.
- `w8w4a8`: `mlp_expand` uses Q4_0_64 and the other selected Linear weights use
  Q8_0_64; runtime activations remain A8.

Calibration defaults are block size 64, FP16 scales, W8A8, BF16 fallback, and no
padding. Block size is fixed, not a CLI option. There is no
`--vision-compute-dtype`.

## Boundary

- Calibration and sidecars quantize weights only; Attention QK/PV stays floating
  point unless a separate attention feature is enabled.
- Q64 Linear kernels dynamically quantize activations in groups of 64.
- `--vision-quant-pad` pads every unaligned Linear selected by the architecture
  adapter. mtmd pads the matching MatMul activation from the GGUF plan.
- Non-target tensors use `--vision-fallback-dtype`.
- Shared sidecar, converter, and runtime code contain no Qwen layer count, tensor
  name, or fixed shape. Converter adapters exist for Qwen3VL and YoutuVL; the
  calibration loader instantiates the Qwen3.5 dense or MoE vision tower from the
  checkpoint `model_type` / `architectures`.

## Calibration

The manifest is JSONL; relative image paths resolve from the manifest directory:

```json
{"id":"image-0000","image":"images/image-0000.jpg","sha256":"..."}
```

Default W8A8/FP16/no-padding calibration:

```bash
python -m vision_quant.cli calibrate \
  --model /path/to/Qwen3.5-35B-A3B \
  --manifest /path/to/calibration.jsonl \
  --output /path/to/new-sidecar \
  --device cuda:0 --dtype bf16
```

Explicit BF16-scale padded W8W4A8 calibration:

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

The only public quantization controls are:

```text
--vision-quant-mode {w8a8,w8w4a8}
--vision-scale-dtype {fp16,bf16}
--vision-fallback-dtype {f16,bf16,f32}
--vision-quant-pad
```

The calibrator visits vision `nn.Linear` modules. An unaligned selected Linear
uses fallback storage when padding is off; with padding enabled its input width is
zero-padded to the next multiple of 64. W8W4A8 maps only the `mlp_expand`
semantic role to Q4 and maps the remaining selected Linears to Q8.

The deployable sidecar format is `vision-quant-plan`. Its manifest records source
and calibration identity, per-tensor storage/role, logical and stored shapes,
fallback tensors, feature metrics, file hashes, and a complete source-plan digest.

## GPTQ

Q8 GPTQ can write a deployable plan sidecar. Q4 GPTQ remains analysis-only,
requires BF16 scales, and is rejected by the Vision GGUF adapter.

```bash
python -m vision_quant.cli gptq-calibrate \
  --model /path/to/Qwen3.5-35B-A3B \
  --manifest /path/to/calibration.jsonl \
  --output /path/to/new-gptq-sidecar \
  --device cuda:0 --dtype bf16 --format Q8_0_64 \
  --vision-scale-dtype fp16 \
  --vision-fallback-dtype bf16 \
  --vision-quant-pad
```

GPTQ uses no padding by default. With --vision-quant-pad, selected unaligned
Qwen Vision Linear inputs are padded to the next 64-wide block, and deployable
sidecars record pad: true in their policy. Q4 GPTQ remains analysis-only and is
not accepted by the Vision GGUF adapter.

## Export

A sidecar is the sole policy source; do not repeat mode/scale/fallback/pad flags:

```bash
python convert_hf_to_gguf.py /path/to/Qwen3.5-35B-A3B \
  --mmproj --outtype q8_0_64 \
  --vision-quant-sidecar /path/to/new-sidecar \
  --outfile /path/to/mmproj.gguf
```

Sidecar-free W8A8 basic-quantization:

```bash
python convert_hf_to_gguf.py /path/to/Qwen3.5-35B-A3B \
  --mmproj --outtype q8_0_64 \
  --vision-quant-mode w8a8 \
  --vision-scale-dtype fp16 \
  --vision-fallback-dtype bf16 \
  --outfile /path/to/mmproj.gguf
```

Policy flags require `--vision-quant-mode` when no sidecar is used. W8W4A8
requires a sidecar because its Q4/Q8 choices are per tensor. Removed CLI options
and fixed-contract GGUFs are intentionally incompatible and must be recalibrated
or re-exported.

## Runtime

Build with `GGML_USE_REEX_Q64=ON`. Use `GGML_REEX_BF16_SCALE=OFF` for FP16-scale
plans and `ON` for BF16-scale plans. The loader rejects a mismatch, verifies the
complete tensor set/type/shape from the plan, and marks the selected concrete
`ggml_tensor` instances. CUDA strict dispatch does not classify tensor names.

## Paired Ablation

`derive_paired_sidecar.py` moves a requested semantic role from Q4/Q8 to policy
fallback storage. `check_ab_identity.py` derives allowed sidecar/GGUF differences
from both plans. The experiment count is explicit:

```bash
python vision_quant/scripts/derive_paired_sidecar.py \
  --source /path/to/source --output /path/to/paired \
  --drop-role mlp_reduce --expected-drop 27 \
  --report /path/to/derive.json
```

## Validation

```bash
python -m pytest -q \
  vision_quant/tests/test_vision_plan.py \
  vision_quant/tests/test_vision_quant.py \
  vision_quant/tests/test_vision_gptq.py \
  vision_quant/tests/test_ablation_tools.py

python -m ruff check vision_quant conversion/base.py conversion/qwen3vl.py \
  convert_hf_to_gguf.py
```
