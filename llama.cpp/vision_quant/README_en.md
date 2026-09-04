# Qwen3.5 vision quantization

[中文](README.md) | English

`vision_quant` calibrates the Qwen3.5 visual tower for llama.cpp's existing
weight-only Q8_0 runtime. It reuses PTQ4ViT's PTQSL/Hessian idea, but deliberately
does not claim paper-equivalent W8A8: activations and attention matmuls remain
floating point in `mtmd`.

The algorithm, inputs, calibration steps and feature reconstruction are
documented in [PTQ4ViT 算法与实现说明](docs/PTQ4ViT算法与实现说明.md)
(Chinese). The strict contract sections in this document describe the runtime
dtype allocation and clip operator precision.

## Boundary

- `vision_quant/ptq4vit/`: PTQ4ViT fake-quant primitives and the legacy
  classification calibrator.
- `vision_quant/`: Qwen loading, dynamic-resolution data, feature/decoder
  objectives, GGUF-aligned Q8_0 search, sidecar artifacts and CLI.
- `convert_hf_to_gguf.py`: consumes the optional visual sidecar when exporting
  `--mmproj`.
- `tools/mtmd/` and GGML kernels: implement the strict W8A8/BF16 loader
  contract, BF16 precision boundaries, and the corresponding runtime paths.

The deployable targets are `attn.qkv`, `attn.proj`, `mlp.linear_fc1` and both
merger linear weights. `mlp.linear_fc2` remains F16 because its input width 4304
is not divisible by the Q8_0 block size 32. Patch embedding, position embedding,
norms and biases retain the converter's F32 policy.

## Calibration manifest

The input is JSONL with one image per row:

```json
{"id":"sample-0001","image":"/absolute/path/image.jpg","sha256":"..."}
```

Create one with:

```bash
python -m vision_quant.cli make-manifest \
  --output /path/to/calibration.jsonl \
  /path/to/a.jpg /path/to/b.png
```

Keep multiple image sizes in the manifest. The sidecar records the Qwen
processor's actual `grid_thw` and visual token count for every sample.

## Stage 1: feature calibration

```bash
python -m vision_quant.cli calibrate \
  --model /mnt/data2/models/Qwen3.5-35B-A3B \
  --manifest /path/to/calibration.jsonl \
  --output /path/to/vision-sidecar \
  --device cuda --dtype bf16
```

The runner loads only `model.visual.*`, uses the floating-point merger output as
teacher, and independently calibrates every target while all other layers stay
floating point. The Hessian proxy directly accumulates the per-weight diagonal
`E[(dL/dy_i)^2 x_j^2]`, so the feature-loss gradient affects candidate ranking
inside each Q8_0 block. Artifacts are:

```text
vision_quant_manifest.json
vision_weights.safetensors
vision_scales.safetensors
```

The manifest includes source/checkpoint identity, image hashes and grids,
per-tensor search errors, skipped tensors and final feature cosine/RelL2/MSE.

## Export

```bash
python convert_hf_to_gguf.py /mnt/data2/models/Qwen3.5-35B-A3B \
  --mmproj --outtype q8_0 \
  --vision-quant-sidecar /path/to/vision-sidecar \
  --outfile /path/to/mmproj-{ftype}.gguf
```

The converter rejects a source mismatch, tensor shape mismatch, unconsumed
sidecar tensor, use without `--mmproj`, or an output type other than Q8_0.

Compare feature reconstruction before export:

```bash
python -m vision_quant.cli compare \
  --model /mnt/data2/models/Qwen3.5-35B-A3B \
  --manifest /path/to/calibration.jsonl \
  --sidecar /path/to/vision-sidecar
```

This reports FP, RTN Q8_0 and PTQ Q8_0 feature metrics. Its timing is a PyTorch
fake-quant diagnostic, not GGUF integer-kernel latency; use `llama-mtmd-cli` for
deployment latency.

## Stage 2: decoder objective

`DecoderKLObjective` and `LanguageModelObjective` provide the frozen-decoder
loss contract. Stage 2 uses the same calibrated visual tensor policy but obtains
sensitivity gradients from decoder logits or labelled language loss. It is an
accuracy iteration after the Stage-1 mmproj path is validated; it does not
change the GGUF or runtime format.

## Validation

Run offline tests:

```bash
python -m pytest vision_quant/tests/test_vision_quant.py -v
python -m pytest vision_quant/tests/test_ptq4vit_core.py -v
```

For a real artifact, inspect tensor types with
`gguf-py/examples/reader.py`, compare final visual embeddings against F16, and
run `llama-mtmd-cli` with the same text GGUF and prompts. Always report whether
the result is fake-quant, packed Q8_0 or real integer execution.
