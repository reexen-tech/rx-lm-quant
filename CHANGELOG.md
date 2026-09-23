# 变更记录

本文件记录用户可见的功能、行为变化、兼容性要求和已知限制。开发过程和临时实验
由 Git 历史保存。

## [Unreleased]

### 新增

- 提供 RTN、GPTQ、AWQ、SmoothQuant 和 SpinQuant R1 + GPTQ 的统一量化入口。
- 支持六种 REEX block-64 输出格式。
- 提供按版本、输入、配置和工具身份校验的阶段缓存。
- 提供 CUDA 11.8、12.6 和 13.0 runtime 镜像。

### 删除

- 产品 CLI 不再提供 `--dry-run`。直接执行 `rx-lm-quant <config.json>`。

### 行为

- 用户配置收敛为严格的 v1 接口。
- GPTQ、AWQ、SmoothQuant 和 SpinQuant 使用固定的硬件合同参数。
- RTN imatrix 和算法校准统一通过 `quant.calibration` 配置。
- CLI 运行时显示阶段进度；`--verbose` 显示底层命令。
- CUDA runtime 默认启用 SageAttention A8W8。
- 运行产物按 `gguf/`、`calibration/`、`staging/`、`logs/` 和 `reports/` 分类保存。
- 文档写明量化覆盖、哪些目录是中间文件，以及默认 512×8 PPL 不能跨协议并列。

### 修复

- SmoothQuant 首次运行不再尝试恢复尚未生成的 activation scale cache；已有 cache
  时继续自动恢复，`--force` 时重新校准。

### 兼容性

- 最终 GGUF 只支持 REEX block-64 格式。

### 已知限制

- SpinQuant R2/R4 尚未纳入推理运行时合同。
- 最低 NVIDIA 驱动兼容性需要在对应最低驱动环境中单独验收。
