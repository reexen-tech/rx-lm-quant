# quant_pipeline

JSON 驱动的大模型量化流水线。一份配置串起 `llama-imatrix` → `llama-quantize` → `llama-perplexity` → 可选 `reex-hw-convert`，并写出带指纹的 manifest 与 Markdown 报告。

## 用法

在仓库根目录：

```bash
rx-lm-quant --dry-run examples/config/llm_quant.json
rx-lm-quant examples/config/llm_quant.json
python -m quant_pipeline examples/config/llm_quant.json
python examples/llm_quick_start.py examples/config/llm_quant.json --dry-run
```

配置字段见 [examples/config/README.md](../examples/config/README.md)。
REEX Q64 说明见 [llama.cpp/docs/reex/REEX_Q64_USAGE.md](../llama.cpp/docs/reex/REEX_Q64_USAGE.md)。

二进制查找顺序：`$RX_LM_QUANT_HOME` → `/opt/rx-lm-quant` → `llama.cpp/build_cuda|build_cpu`。
