# Complete Audio Logits Development Contract

This explicit module measures the frozen development selection only. It does not
read or select holdout data, define quality budgets, approve ASR risk, or produce a
release permit. The existing text and short-prefix audio protocols remain separate.

HF uses a complete native BF16 `GlmAsrForConditionalGeneration`, actual BF16 KV,
eager audio/text attention and the original internal reductions. Each sample starts
with an independent KV cache. Its complete ordinary greedy history supplies all
body targets plus the first natural EOG target. The terminal EOG is not fed back as
a teacher input. Original output logits are saved losslessly as little-endian F32.

```bash
python -m llm_quant.glmasr_nano.audio_logits.hf_reference \
  --model-dir HF_MODEL --model-sha256 SHA \
  --dataset DEV_JSON --dataset-sha256 SHA \
  --profile PROFILE_JSON --profile-sha256 SHA --output-dir NEW_HF_DIR
```

The profile is `audio-serving-structure-bf16kv-v1`, `execution=serving`, BF16 KV,
`max_new_tokens=500`, context at most8192, explicit positive integer batch/ubatch
and thread counts. `flash_attention`, `lut`, `bf16_pipeline`, `sage`, `tf32`,
`cuda_graphs`, and `a16w4` are false; `psum_bits` is null. Every input is a frozen
mono16k F32 canonical PCM with explicit sample/source identity and a permitted dev
or engineering probe split. Shared PCM does not establish independent HF file
decode parity. Input/output truncation is preserved and prevents completeness.

The existing native ASR probe selects the complete contract explicitly:

```bash
reex-glmasr-nano-asr-probe TEXT_GGUF AUDIO_GGUF DEV_JSON NEW_NATIVE_DIR gpu \
  --teacher-reference NEW_HF_DIR --input-mode pcm --kv-type bf16 \
  --n-ctx 8192 --max-new-tokens 500 --n-batch 512 --n-ubatch 512 \
  --threads 4 --group structure --audio-logits-profile PROFILE_JSON \
  --audio-logits-profile-sha256 SHA
```

Set TF32, Sage and A16W4 runtime flags to0, `GGML_CUDA_DISABLE_GRAPHS=1`, and
leave Psum truncation unset. `--check-audio-logits-input` validates frozen complete
input/prefix/target/mask identity before any model/backend initialization. Ordinary
and teacher phases execute their own audio graph, with separate reset/synchronized
strict statistics, actual tensor flags/types/shapes and frontend/projector payloads.

```bash
python -m llm_quant.glmasr_nano.audio_logits.metrics \
  REFERENCE_DIR CANDIDATE_DIR NEW_HF_DIR NEW_METRICS_DIR
```

For HF/native BF16 use HF as reference. All quantized candidates compare to the
same native BF16 reference. Full-vocabulary F64 KL uses reference||candidate in
natural nats, no epsilon/tail filtering/negative clipping. Top1 uses raw argmax
with smallest ID on exact ties. Metrics retain every target row, all mismatches,
body/EOG and language summaries, sample/block quantiles and signed negative-KL
cross-checks. Missing/extra samples, changed targets/masks/PCM/profile/vocabulary,
bad shapes, nonfinite rows and missing audio execution fail with planned coverage.
All completion statuses remain pending independent review.
