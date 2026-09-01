# === REEX_QOQ BEGIN ===

DeepCompressor 快照，供 `llm_quant/qoq` 一条命令跑 QoQ PTQ。

- 来源：本机 `/mnt/data1/llq/vendor/deepcompressor`（见 `deepcompressor/../UPSTREAM_COMMIT`）
- 未纳入 `examples/diffusion` / `assets/diffusion` / `__pycache__`
- 默认配方在仓库 `llm_quant/qoq/configs/qoq-g128.yaml`（`scale.0 = torch.bfloat16`）
- 上游同名 yaml 仍是 `torch.float16`，需要历史 fp16 时用
  `vendor/deepcompressor/examples/llm/configs/qoq-g128.yaml` 并加 `--s0-dtype fp16`

# === REEX_QOQ END ===
