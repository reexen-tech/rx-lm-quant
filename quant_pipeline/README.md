# quant_pipeline

JSON 驱动的大模型量化流水线。用户通过 v1 配置描述模型、目标格式及可选校准和
评测数据；转换、imatrix、量化、缓存和报告由 pipeline 自动管理。

## 用法

在仓库根目录：

```bash
# 安装后或 runtime 镜像内使用正式 CLI
rx-lm-quant --dry-run examples/config/llm_quant.json
rx-lm-quant --dry-run --verbose examples/config/llm_quant.json
rx-lm-quant examples/config/llm_quant.json
rx-lm-quant --force examples/config/llm_quant.json

# 源码开发时也可通过 Python 模块运行
python -m quant_pipeline examples/config/llm_quant.json
```

配置字段见 [examples/config/README.md](../examples/config/README.md)。
量化方法支持 RTN、GPTQ、AWQ、SmoothQuant 和 SpinQuant R1 + GPTQ 固定流程。
GPTQ/SpinQuant 的 BF16 scale、resume 和 device 等硬件/实现参数不属于用户配置。

二进制查找顺序：`$RX_LM_QUANT_HOME` → `/opt/rx-lm-quant` → `llama.cpp/build_cuda|build_cpu`。
