# quant_pipeline

JSON 驱动的大模型量化流水线。用户通过 v1 配置描述模型、目标格式及可选校准和
评测数据；转换、imatrix、量化、基线对比、缓存和报告由 pipeline 自动管理。

## 用法

配置字段和完整容器流程分别见[配置说明](../examples/config/README.md)与
[用户指南](../docs/user-guide.md)。在源码仓库根目录安装项目、准备 native 工具并
修改示例路径后，可以执行：

```bash
rx-lm-quant --dry-run examples/config/llm_quant.json
rx-lm-quant --dry-run --verbose examples/config/llm_quant.json
rx-lm-quant examples/config/llm_quant.json
rx-lm-quant --force examples/config/llm_quant.json
```

预检成功时命令退出码为 `0`，并输出目标 GGUF 和阶段列表。启用评测时，pipeline
分别评测中间浮点 GGUF 和最终量化 GGUF，输出 PPL 的绝对变化与相对变化。执行成功
时任务目录通过 `gguf/`、`calibration/`、`staging/` 和 `executions/` 归整可复用产物
与单次执行记录。源码开发也可使用
`python3 -m quant_pipeline <config.json>` 调用相同入口。

量化方法支持 basic-quantization、GPTQ、AWQ、SmoothQuant 和 SpinQuant R1 + GPTQ 固定流程。
GPTQ/SpinQuant 的 BF16 scale、resume 和 device 等硬件/实现参数不属于用户配置。

二进制查找顺序：`$RX_LM_QUANT_HOME` → `/opt/rx-lm-quant` →
`llama.cpp/build_cuda`。
