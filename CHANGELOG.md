# Changelog

本文档记录 rx-lm-quant 的公开版本和重要兼容性变化。格式遵循
[Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，正式版本遵循
[Semantic Versioning](https://semver.org/lang/zh-CN/)。

开发过程和临时实验由 Git 历史保存。

## [Unreleased]

### Changed

- 产品交付目录增加通用 README，说明应用归档及校验文件、已提供的 CPU/CUDA 变体、配套环境和安装步骤；分批发布时更新变体列表。
- 公共环境目录改用每个镜像归档的独立 `.sha256` 校验文件，取消外层聚合 `SHA256SUMS`；目录 README 补充镜像、校验文件和元数据的用途及加载方式。
- 公共环境验收增加 Torch、onnxsim 独立进程的常量折叠、ONNX/ORT 输出与退出泄漏检查，
  四个配置变体均须通过真实 GraphModule 的输出、FX 缓存释放和存活源码可用性检查，
  不依赖特定私有补丁类型，也不因 Torch 版本未知而跳过。

### Fixed

- 修复 GLM-ASR-Nano-2512 新版 `GlmAsrForConditionalGeneration` checkpoint 的语言解码器
  转换注册和 tokenizer 路由，支持基础 block-64 量化；音频编码器与 `mmproj` 不包含在该产物中。
- 公共 build/runtime 为任意数值 UID 提供可覆盖的用户名和临时 HOME 默认值，避免非 root 模型流程查询不存在的 passwd 用户时失败。
- 修复 Python 3.10 下发布、环境构建与验收、环境导出与加载入口省略变体时的参数解析错误，
  恢复默认处理 `cu118`、`cu126`、`cu130` 的行为。
- 同步 rx-met 的公共依赖 wheel 补丁：全部变体的 `onnxsim==0.7.0` 应用退出引用修复，
  四个变体的受覆盖 Torch 版本应用 FX 生成源码缓存生命周期修复，补齐 CPU 和 `cu118`；
  统一使用 `1rxmet` build tag 标识共享补丁，包版本和原生库保持不变。

### Upgrade notes

- onnxsim 与 Torch 修复仅应用于暂存 wheel，旧镜像需重建并验收后生效。Torch 修复覆盖
  `2.9.1`（含 `+cpu`）、`2.7.1`（含 `+cu118`）、`2.8.0`（含 `+cu126`）和
  `2.10.0`（含 `+cu130`），不升级 Torch、CUDA 或原生 ABI。
- Torch 自动补丁保留已审核版本的源码校验；其他版本警告且不自动修改，继续执行真实行为验收。
  兼容性按环境版本、ABI、实际依赖和行为判断，不永久绑定源码摘要或镜像 ID。
- 未交付的 `202610` 在本次内部更新后重新验收并冻结；须记录最终镜像 ID，完成产品流程
  及导出归档重载验证后才能交付。FX 修复保留显式文件名、profiler 内容哈希及 fork 继承缓存的
  原有边界，不代表所有 Torch 缓存均已消除。

## [1.0.0] - 2026-10-13

### Added

- 提供 MoE 专家重排采数、六字段参考产物、严格校验及模拟器交付包，支持 CUDA
  backend capture 和 graph callback 重建，兼容 Q64 与 BF16 采数路径。
- 提供 basic-quantization、GPTQ、AWQ、SmoothQuant 和 SpinQuant R1 + GPTQ 的统一量化入口。
- 支持六种 REEX block-64 输出格式。
- 提供按版本、输入、配置和工具身份校验的阶段缓存。
- 提供 CUDA 11.8、12.6 和 13.0 runtime 镜像。

### Changed

- 环境维护和应用发布统一通过通用脚本显式选择 `cpu` 或 CUDA 变体，移除单独的 CPU Shell 入口。
- CPU/GPU 环境统一为公共 `rx-quant-env` 的固定月份版本 `202610`；重复或跨月构建保持版本，环境定义调整后再更新月份。Docker 镜像归档统一使用 `.docker.tar.gz`，产品应用包保留 `.tar.gz`；build/runtime 支持按角色导出和加载，构建时间、源码提交和镜像 ID 独立记录。
- 公共 CPU 环境使用 PyTorch `2.9.1+cpu`、torchvision `0.24.1+cpu`、torchaudio `2.9.1+cpu` 和 ONNX Runtime `1.23.2`，保留 Qwen3.5 MoE 所需的 CPU grouped matrix multiplication 支持。

- 公共环境按版本标签复用兼容镜像，源码摘要和镜像 ID 仅供追踪；移除仓库身份记录依赖。ORT 构建材料统一迁入 `docker/environment/third_party/`。

- CPU 发布对齐 GPU：固定 CPU build/runtime 环境，默认交付 wheel 与 native 应用包，统一 install.sh、环境归档复用和当前版本日志提取；移除旧日志模板。
- 执行目录使用 UTC 微秒时间戳，移除固定随机 UUID 后缀；重名时通过独占创建目录依次追加序号，避免覆盖已有运行记录。
- 基础量化统一命名为 `basic-quantization`，用于配置、默认目录、流程标识及回退报告；不再接受旧方法名，不迁移旧产物目录。
- Vision 权重量化元数据同步使用 `basic-quantization`，生产端和读取器均拒绝旧名称；旧标识的 vision 产物需重新导出。
- 发布包启动命令使用对应 CUDA 变体的可读 runtime 标签；安装器校验环境版本、角色、变体和平台并补齐标签。
- 安装器指定镜像文件的参数由 `--runtime-archive` 更名为 `--runtime-image`。
- 公共构建环境使用带来源、许可证和校验清单的 ONNX Runtime 离线头文件。
- 应用 manifest 提供 GPU Sage 默认值，并将应用源码、native 内容与公共 runtime 身份纳入缓存校验。
- 应用包独立安装和更新，兼容的产品版本复用固定的 `rx-quant-env` 202610 runtime 镜像。
- 发布构建支持 `--build-env-dir` 复用离线 build 镜像归档，`--runtime-dir` 更名为 `--runtime-env-dir`；本地缺少环境时校验并导入对应归档。
- 默认发布只生成三个 CUDA 应用包，CPU 必须显式指定 `cpu`；运行环境附件使用 `--with-env`，缺少归档时从本机固定 runtime 自动导出。CPU/GPU 环境均位于产品目录平级的 `rx-quant-env-202610/`；不再使用 `--with-images`、`--with-runtime` 或产品内 `images/`。
- CPU/CUDA 应用归档可分批追加到同一产品目录；构建前按本次目标归档名一次性检查冲突，同名归档才要求 `--replace`。本次全部目标在暂存区完成安装验收后再发布，替换仅作用于选中的归档及独立 `.sha256`；保留其他变体、已解压目录及其他内容，失败保留或恢复原有产物。
- 每个应用归档配独立 `.tar.gz.sha256`，产品外层不再生成 README、CHANGELOG、`release.json` 或聚合 `SHA256SUMS`。向旧目录成功发布时清理这些旧文件，并为保留的旧归档补齐缺少的独立校验文件；补齐时先核对旧聚合清单中的对应摘要。包内 README、当前版本 CHANGELOG、manifest、`SHA256SUMS`、wheel 和 native 完整保留，CPU/GPU 环境目录的说明、元数据及校验机制不变。
- 应用包声明 runtime 版本标签，归档文件 SHA256 独立校验；同一镜像重新导出的归档可跨应用包复用。归档独立提供 `.sha256` 文件校验。
- 安装器核对本次实际导入的镜像和归档内容，避免本机已有正确镜像时误接受错误归档；下载验证通过后才写入缓存，宿主机无需 Python。
- 独立环境导出、加载入口统一支持相同镜像的不同归档 SHA256，保留首次发布的环境身份记录。
- 安装器负责离线安装和自检，README 说明 Docker 挂载运行。
- MoE 采数入口统一完成后处理、校验和交付打包；单 case/单层保持平铺交付格式，
  多 case/多层按 `case_XX/layer_LL/` 组织同格式子包，默认保留原始采数文件。
- 用户配置收敛为严格的 v1 接口。
- GPTQ、AWQ、SmoothQuant 和 SpinQuant 使用固定的硬件合同参数。
- basic-quantization imatrix 和算法校准统一通过 `quant.calibration` 配置。
- CLI 默认显示用户级计划和结果；`--verbose` 显示底层命令。
- CUDA runtime 默认启用 SageAttention A8W8。
- 默认任务目录按模型、最终格式和命名量化流程分层；单次日志和报告保存在独立
  execution 目录中。

### Fixed

- 安装器生成 `docker.env`，Docker 启动时自动配置命令路径，恢复直接使用 `rx-lm-quant`；安装自检验证该命令入口。
- SpinQuant 在融合和 R1 旋转前解除共享的 embedding/lm_head 权重，并保存独立权重配置，修复小模型输出与 PPL 严重退化。
- 真实模型验收增加灾难性 PPL 退化检查，避免把正常退出误判为数值验收通过。
- GPTQ GGUF 校验同时支持 Qwen3.5 纯文本和多模态前缀，保留精确量化字节一致性检查。
- MoE 全量采数支持多 case/多层打包；top4/4096-token 入口保持默认采集所有层。
- MoE 最终校验读取 manifest 声明的正式输出，核对兼容副本、稳定排序以及
  gate weight/hidden state 的逐位 gather 结果，拒绝不合法的 dispatch dtype。
- SmoothQuant 首次运行不再尝试恢复尚未生成的 activation scale cache；已有 cache
  时继续自动恢复，`--force` 时重新校准。

### Compatibility

- 最终 GGUF 只支持 REEX block-64 格式。

### Known limitations

- SpinQuant R2/R4 尚未纳入推理运行时合同。
- 最低 NVIDIA 驱动兼容性需要在对应最低驱动环境中单独验收。

### Upgrade notes

- SpinQuant 旧检查点与修正后的共享权重预处理不兼容；已有 SpinQuant 输出使用 `--force` 重建。
- CPU/GPU 应用包需要公共 rx-quant-env 202610；旧 v1 公共环境、deps-v2 私有 CPU 镜像及归档保留。新 CPU 发布采用应用包安装方式，不能直接给旧镜像改标签作为新版本。
- 安装目录按产品、环境和 CUDA 变体区分，升级或回滚选择相应目录及固定 runtime。
