# 变更记录

本文件记录用户可见的功能、行为变化、兼容性要求和已知限制。开发过程和临时实验
由 Git 历史保存。

## [Unreleased]

### 新增

- 提供 MoE 专家重排采数、六字段参考产物、严格校验及模拟器交付包，支持 CUDA
  backend capture 和 graph callback 重建，兼容 Q64 与 BF16 采数路径。

- 提供 RTN、GPTQ、AWQ、SmoothQuant 和 SpinQuant R1 + GPTQ 的统一量化入口。
- 支持六种 REEX block-64 输出格式。
- 提供按版本、输入、配置和工具身份校验的阶段缓存。
- 提供 CUDA 11.8、12.6 和 13.0 runtime 镜像。

### 行为

- 公共构建环境使用带来源、许可证和校验清单的 ONNX Runtime 离线头文件。

- 应用 manifest 提供 GPU Sage 默认值，并将应用源码、native 内容与公共 runtime 身份纳入缓存校验。

- MoE 采数入口统一完成后处理、校验和交付打包；单 case/单层保持平铺交付格式，
  多 case/多层按 `case_XX/layer_LL/` 组织同格式子包，默认保留原始采数文件。

- 用户配置收敛为严格的 v1 接口。
- GPTQ、AWQ、SmoothQuant 和 SpinQuant 使用固定的硬件合同参数。
- RTN imatrix 和算法校准统一通过 `quant.calibration` 配置。
- CLI 默认显示用户级计划和结果；`--verbose` 显示底层命令。
- CUDA runtime 默认启用 SageAttention A8W8。
- 默认任务目录按模型、最终格式和命名量化流程分层；单次日志和报告保存在独立
  execution 目录中。

### 修复

- GPTQ GGUF 校验同时支持 Qwen3.5 纯文本和多模态前缀，保留精确量化字节一致性检查。

- MoE 全量采数支持多 case/多层打包；top4/4096-token 入口保持默认采集所有层。
- MoE 最终校验读取 manifest 声明的正式输出，核对兼容副本、稳定排序以及
  gate weight/hidden state 的逐位 gather 结果，拒绝不合法的 dispatch dtype。

- SmoothQuant 首次运行不再尝试恢复尚未生成的 activation scale cache；已有 cache
  时继续自动恢复，`--force` 时重新校准。

### 兼容性

- 最终 GGUF 只支持 REEX block-64 格式。

### 已知限制

- SpinQuant R2/R4 尚未纳入推理运行时合同。
- 最低 NVIDIA 驱动兼容性需要在对应最低驱动环境中单独验收。
