# quant_pipeline

JSON 驱动的大模型量化流水线。一份配置串起 `llama-imatrix` →
`llama-quantize` → `llama-perplexity`，并写出带指纹的 manifest 与 Markdown 报告。

## 用法

在仓库根目录：

```bash
# 安装后或 runtime 镜像内使用正式 CLI
rx-lm-quant --dry-run examples/config/llm_quant.json
rx-lm-quant examples/config/llm_quant.json
rx-lm-quant --force examples/config/llm_quant.json

# 源码开发时也可通过 Python 模块运行
python -m quant_pipeline examples/config/llm_quant.json
```

配置字段见 [examples/config/README.md](../examples/config/README.md)。
量化方法支持 RTN、GPTQ、AWQ、SmoothQuant 和安全的 SpinQuant R1+GPTQ preset。

二进制查找顺序：`$RX_LM_QUANT_HOME` → `/opt/rx-lm-quant` → `llama.cpp/build_cuda|build_cpu`。
