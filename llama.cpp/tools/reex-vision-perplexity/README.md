# llama-vision-perplexity

`llama-vision-perplexity` evaluates multimodal distribution fidelity with a fixed text model and a replaceable vision projector. It follows the answer-span perplexity/KL conventions of `llama-perplexity`, while accepting image input and multi-turn image-text conversations through MTMD.

## Build

```bash
cmake -S . -B build -DGGML_CUDA=ON -DREEX_VISION_PERPLEXITY=ON
cmake --build build --target llama-vision-perplexity -j
```

## Input

Pass a JSONL manifest with `-f`. Relative media paths are resolved relative to the manifest. Only local image paths are accepted, and every sample must contain at least one image.

The preferred schema is OpenAI-style `messages`. The final message must be the assistant gold answer. All preceding turns form the frozen context; images can appear in any preceding user or assistant turn, so single-image, multi-image, multi-turn, and image-text-interleaved inputs are supported.

```json
{"id":"sample-1","dataset":"MMStar","metadata":{"category":"science_technology"},"messages":[{"role":"system","content":"Answer with only the option letter."},{"role":"user","content":[{"type":"image","path":"images/a.jpg"},{"type":"text","text":"What is shown?"}]},{"role":"assistant","content":"It looks like a machine. Which detail should I inspect?"},{"role":"user","content":[{"type":"text","text":"Compare it with this image:"},{"type":"image_url","image_url":{"url":"images/b.jpg"}},{"type":"text","text":"Choose A, B, C, or D."}]},{"role":"assistant","content":"B"}]}
```

Accepted image part types are `image`, `input_image`, and `image_url`. Text parts can use `text` or `input_text`. `image_url` still has to point to a local file; HTTP and data URLs are rejected.

A simplified single-turn form is also supported:

```json
{"id":"sample-2","images":["images/a.jpg","images/b.jpg"],"prompt":"Which image contains a cat? Answer A or B.","answer":"A","metadata":{"dataset":"private-vqa"}}
```

Optional per-record `chat_template_kwargs` override the command-line template kwargs for that sample.

## Dataset bundles

`prepare_dataset.py` builds reproducible `vlppl-dataset-v1` directories and fixed subsets. A bundle is model-independent: it freezes source rows, prompt text, gold answers, media order, and content hashes, but leaves tokenization and MTMD chunk construction to `llama-vision-perplexity`.

The MMStar adapter accepts the official TSV with embedded base64 images. It also accepts an exported XLSX when `--media-dir` points to files named by the source `index`.

```bash
python tools/reex-vision-perplexity/prepare_dataset.py build \
  --adapter mmstar \
  --source /path/to/MMStar/MMStar.tsv \
  --source-revision sha256:38a99f4a33743665e6990961a9a0072b07f7ac6a74d1555b43c4f82145377cb4 \
  --output /path/to/vlppl_raw/MMStar@val-v1

python tools/reex-vision-perplexity/prepare_dataset.py validate \
  /path/to/vlppl_raw/MMStar@val-v1

python tools/reex-vision-perplexity/prepare_dataset.py subset \
  /path/to/vlppl_raw/MMStar@val-v1 \
  --count 500 \
  --strategy stratified \
  --seed 0 \
  --output /path/to/vlppl_raw/MMStar@val-n500-stratified-seed0-v1

python tools/reex-vision-perplexity/prepare_dataset.py pack \
  /path/to/vlppl_raw/MMStar@val-v1 \
  --output /path/to/vlppl_raw/MMStar@val-v1.tar.zst
```

The package layout is:

```text
MMStar@val-v1/
├── dataset.json
├── samples.jsonl
├── media/
│   └── <image-sha256>.<extension>
└── checksums.sha256
```

`samples.jsonl` can be passed directly to `llama-vision-perplexity -f`. All media paths are package-relative, duplicate image content is stored once, and `validate` rejects checksum changes, duplicate sample IDs, missing/unreferenced media, absolute paths, malformed conversations, and package metadata mismatches.

For a temporary prefix-only run, use `llama-vision-perplexity --limit N`. For a formal reduced dataset, use `subset`: the default strategy applies deterministic proportional sampling over `metadata.category` and `metadata.l2_category`, records the source package hash and seed, copies only referenced media, and preserves the original order of selected samples. `random` and `head` strategies are also available.

XLSX input requires `openpyxl`; `.tar.zst` packing requires `zstandard`.

## Run

Create an exact reference from the high-precision vision projector:

```bash
build/bin/llama-vision-perplexity \
  -m text-F16.gguf \
  --mmproj mmproj-F16.gguf \
  -f eval.jsonl \
  --jinja \
  --save-all-logits reference.vlppl \
  -o reference.jsonl
```

Compare a quantized projector with the same text model, manifest, template, runtime settings, and image preprocessing controls:

```bash
build/bin/llama-vision-perplexity \
  -m text-F16.gguf \
  --mmproj mmproj-quant.gguf \
  -f eval.jsonl \
  --jinja \
  --kl-divergence \
  --kl-divergence-base reference.vlppl \
  -o quant.jsonl
```

Reasoning defaults to `off`, which is the required direct-answer distribution-fidelity protocol. Enabling `--reasoning on` is allowed for diagnostics but is reported as non-standard. Use `--limit N` for a small smoke run.

The reference file stores exact FP32 full-vocabulary logits. It does not use the 16-bit downcast from the original `llama-perplexity` KL file. File size is approximately:

```text
4 bytes × vocabulary size × number of T_post score positions
```

`T_post` is intentionally retained for diagnostics, so reference files can be larger than answer-only files.

`VLPPL002` stores integer and FP32 fields in native byte order. Reference generation and comparison are therefore limited to the same-endian platform; the format is not cross-endian portable.

## Scoring scopes

- `T_ans` is the primary scope. It scores every canonical gold-answer token by position, using teacher forcing for later answer tokens.
- `T_first` contains only the first answer decision position.
- `T_post` contains every text prediction position after the final image through the gold answer span. Image positions themselves are never language-model targets.

Per-sample JSONL contains:

- `token_metrics`: per-token `T_ans` metrics;
- `post_token_metrics`: every `T_post` position with token and decoder positions, source chunk, target token, and scope membership;
- `last_image_boundary`: the final image token/decoder boundary used to define `T_post`;
- `chunks`: ordered MTMD text/image chunks, token ranges, decoder-position ranges, media IDs, and the number of `T_post` score positions sourced from each chunk;
- `post_chunk_metrics`: diagnostics aggregated by source text chunk, plus a synthetic `teacher_forced_answer` source for later answer positions;
- `metrics`: the primary per-item `T_ans` result;
- `diagnostics.T_first` and `diagnostics.T_post`.

KL mode reports exact full-vocabulary `KL(reference || quant)`, Same-top, RMS/mean target-probability shift, base/quant gold probability, base/quant NLL, delta NLL, PPL, and PPL ratio.

The final summary uses the item as the statistical unit: positions are averaged within each item first, then items are averaged. Mean KL includes a deterministic item-bootstrap 95% confidence interval with 2000 resamples. Token-micro values are emitted only as explicitly named auxiliary fields. Chunk metrics are diagnostic and are not a replacement for item-level acceptance statistics.

The summary `run` object records the build, model/mmproj paths and sizes, manifest, context/batch/cache settings, image-token controls, and reference-logit format. Formal runs should also record SHA-256 hashes for the executable, text model, mmproj, and manifest snapshot.

## Consistency and validity checks

The candidate run must match the reference in sample order and ID, answer token IDs, prompt text token IDs, image content IDs, MTMD chunk order and sizes, decoder-position layout, and every score-row position and target. A mismatch aborts the run instead of silently comparing different inputs.

Any NaN or Inf in a scored full-vocabulary logit row also aborts the run. A successful result therefore has `finite_ratio = 1.0`.

For a measurement-floor check, run the high-precision projector against its own saved reference at least three times. Same-projector KL should be zero for deterministic kernels; any repeatable non-zero value belongs to the measurement chain and must be reported separately from quantization loss.
