# 变更记录

本文件记录用户可见的功能、行为变化、兼容性要求和已知限制。开发过程和临时实验
由 Git 历史保存。

## [Unreleased]

### 新增

- 提供 RTN、GPTQ、AWQ、SmoothQuant 和 SpinQuant R1 + GPTQ 的统一量化入口。
- 支持六种 REEX block-64 输出格式。
- 提供按版本、输入、配置和工具身份校验的阶段缓存。
- 提供 CPU、CUDA 11.8、CUDA 12.6 和 CUDA 13.0 runtime 镜像。

### 变更

- 用户配置收敛为严格的 v1 接口。
- GPTQ、AWQ、SmoothQuant 和 SpinQuant 使用内置硬件安全默认值。
- RTN imatrix 和算法校准统一通过 `quant.calibration` 配置。
- CLI 默认显示用户级计划和结果；`--verbose` 显示底层命令。

### 移除

- 移除 pipeline 的 `hw_export` 用户入口。
- 移除底层 prune、KV override、任意 extra args 和二进制路径透传。

### 兼容性

- 实验性配置格式和 `resolved_config.json` 不再作为用户输入。
- 最终 GGUF 只支持 REEX block-64 格式。

### 已知限制

- SpinQuant R2/R4 尚未纳入推理运行时合同。
- 最低 NVIDIA 驱动兼容性需要在对应最低驱动环境中单独验收。
