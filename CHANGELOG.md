# Changelog

本文档记录 rx-lm-quant 的公开版本和重要兼容性变化。格式遵循
[Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，正式版本遵循
[Semantic Versioning](https://semver.org/lang/zh-CN/)。

开发过程和临时实验由 Git 历史保存。

## [Unreleased]

### Added

- 原始文本/音频 logits 评测增加显式产品数值组，开启 LUT/SFU、BF16 pipeline 和 Sage full-attention；
  区分 native 产品计算合同与 HF 实际原生 BF16 参考，不伪称 HF 执行 REEX 算子。
  记录 Sage 主 KV 类型、逐层图观察与真实 CUDA 路径证据；沿用既有定点 KV 实现，不新增 BF16 兼容桥接或改动 kernel。
- 音频量化增加显式 basic Q4_0_64 导出、v2/w4a8 plan 与完整读回，保留原 v1/w8a8 Q8 入口和摘要；
  默认关闭的音频适配支持 BF16/Q8/Q4 文本与音频配对，并核验实际文本张量类型、形状和完整词表顺序。
  新增变长音频完整 HF BF16 prefix、原始 F32 目标行和全词表 KL/Top-1 dev 入口，
  普通生成与 teacher forcing 分别记录音频 strict 执行和资源；工程结果仍待独立审查，质量预算未批准。
- 新增默认关闭的独立 `llama-text-logits` 工具及文本数据/HF BF16/离线指标入口，
  严格绑定完整 token 块、BOS、评分位置、词表和 profile，保存原始 F32 logits，
  报告全词表 F64 KL 与 Top-1 的逐位置及 micro 统计；旧近似 perplexity 格式保持。
  文本测量不等于音频条件 ASR、完整量化组合或质量阈值通过。
- 新增独立音频 Q8_0_64 导出与读回入口，从冻结 BF16 配对生成描述驱动 plan，显式使用
  BF16 scale；默认关闭的通用音频适配核验完整量化 payload、模态、构建和源配对，
  标记实际 Linear 并沿用既有 strict 动态 A8/MMVQ，保留非目标 BF16 与旧视觉/音频路径。
  实际图命中集合和同步计数可通过独立探针核验；工程冒烟不代表 ASR 质量或产品发布通过。
- ASR离线评测增加显式v4规范文本与真实字符/词/MER计数层，数字书写等价在预处理完成后再按固定单位最小编辑；
  逐条对齐及语料micro保留比率/百分数、完整单位/来源/编辑及旧结果，新formal/关键span按新合同冻结。
  现有单语集不扩充，MER仅合成规则验证，预算/姓名风险与正式运行仍须独立审查及真实授权。
- ASR离线评测增加显式数值等价v3，精确解析有限数字/单位语法，统一人工参考、HF/native一致性及关键span；
  独立保留v2和原文，按新typed单位重算分母并记录全部差异/解析依据，正式消费者须绑定新候选和完整实现身份。
  数值等价原则已确认，预算/一致率阈值/关键范围/姓名风险及正式运行仍须后续独立审查与授权。
- ASR验收准备增加独立授权合同、无加载计划、正式HF/native输入及计分/关键内容消费者；
  实际运行须绑定预算、政策、真实人工裁决/风险、独立审查、确认来源和确切数据/模型/代码/构建。
  生产模板保持未批准，旧dev/probe默认限制保持；准备及离线自检不表示正式holdout或质量通过。
- 通用音频适配增加独立BF16 ASR开发工具，支持冻结规范PCM/文件身份校验、显式greedy
  多步decode、受上下文限制的输出预算、同前缀logits/检查点及资源记录，预加载拒绝holdout。
  该开发入口受既有默认关闭能力控制，不代表正式ASR质量或产品交付已验收。
- 通用原生音频适配增加现代GLM-ASR的波形分窗与Whisper前端、有效投影前缀、文本/音频
  配对及模板span处理、上下文预检和输入验证探针；沿用默认关闭的能力选项。
  标准MTMD CLI使用源默认转写请求和typed音频模板，并遵守实际decoder batch容量。
  该输入接入不代表完整转写或CER/WER质量已验收。
- 新增默认关闭的通用原生音频适配模块 `REEX_AUDIO_ADAPTERS`，接入现代 GLM-ASR
  音频 loader、encoder/projector 图及固定 mel 数值探针；独立兼容探针使用
  `REEX_AUDIO_ADAPTER_TESTS`。本项不表示完整 ASR 或 CER/WER 验收通过。
- 通用音频适配增加显式准确三角函数、源运算顺序的旋转频率、CUDA F32 softmax 和
  仿射 LayerNorm；仅显式标记节点选择这些路径，普通节点继续使用既有实现。
  自有 CUDA 规约文件保留 BSD 许可证并独立设置精度，不更改全局 fast-math 选项。
- 新增现代 GLM-ASR-Nano 的音频 BF16 转换、文本/音频配对导出和独立结构校验，
  检查完整张量覆盖、形状、dtype、源到目标字节和配对身份；离线结构结果不代表原生图数值或 ASR 精度通过。

### Changed

- 产品交付目录增加通用 README，说明应用归档及校验文件、已提供的 CPU/CUDA 变体、配套环境和安装步骤；分批发布时更新变体列表。
- 公共环境目录改用每个镜像归档的独立 `.sha256` 校验文件，取消外层聚合 `SHA256SUMS`；目录 README 补充镜像、校验文件和元数据的用途及加载方式。
- 公共环境验收增加 Torch、onnxsim 独立进程的常量折叠、ONNX/ORT 输出与退出泄漏检查，
  四个配置变体均须通过真实 GraphModule 的输出、FX 缓存释放和存活源码可用性检查，
  不依赖特定私有补丁类型，也不因 Torch 版本未知而跳过。

### Fixed

- 修复产品版本更新后发布预检报 Bake 配置过期的问题。只更新产品版本时，无需重新生成
  Bake 配置或依赖锁文件。
- 修复启用 Sage 的文本 full-mm TC 在带 padding 的 KV 缓存上复用过期打包数据的问题。
  物理长度不变时按 mask 的有效前缀更新 K/V，单步追加会重新打包受影响的 V 块，CUDA Graph 重放按当次输入完整打包。
- ASR v4 MER修正中英文数量候选重叠导致合法文本异常的问题；同span语义去重、兼容包含需完整系数/倍率证明，
  真冲突局部保留字面与来源，单位/符号及计数坐标不丢失。修订v4-r1重绑新闭包/候选，旧v4产物保留，不沿用旧accepted。
- ASR离线数值等价修正中文词内单位误判，以及带符号列表/畸形小数在句读清理时丢失语义的问题；
  新修订`glmasr-engineering-text-v3-numeric-r1`统一主指标、HF一致性和关键内容规则，保留合法数字写法、原v2及旧结果。
  受影响源码身份使旧候选不能直接重执行，须绑定新候选并独立审查；不改变模型/运行时数学或批准质量预算。
- 正式ASR入口封闭后续backend来源，仅使用冻结的已链接实现并在模型前复核闭包；
  host计分核验实际解释器、Python/Unicode及平台身份，observer/scorer使用核验后的冻结解释器。
  原dev/probe行为保持，修复和离线自检不表示正式holdout或质量通过。
- Sage运行时关闭后不再给普通attention矩阵乘写Sage标签，避免编译支持开启但运行禁用时
  误入严格Sage分发；运行启用时标签行为保持，补充实际helper和完整decode回归。
- ASR人工标签计分增加有限规范化v2及原样辅助结果，保护数字并明确句读/连接符规则；
  补强序列化source类型和必需实现身份，报告配对新增/减少错误及可能大于1的CER/WER。
  旧规范/结果保留，实际实现待独立审查，质量预算未批准。
- 现代音频 loader 校验实际 payload 文件范围并检查每次读取，拒绝末个张量截断，
  保留合法张量重排和纯 metadata 校验。修复 delayed MoE 融合遗漏中间显式 F32
  softmax 选择的问题；未选择该精度的原有融合路径保持不变。
- 修复 GLM-ASR 计分及比较的数据身份绑定，核验 manifest、来源/版本、顺序、划分、
  原音频/规范 PCM 和人工参考来源；schema v2 按 split/语言/子集分别汇总，拒绝旧未绑定结果。
  数字标点规范及 ASR 精度预算未因本次修复批准。
- 修复现代 GLM-ASR 显式 BF16 配对导出的 BPE pre 与第三停止 token 标记；独立验证器
  核验实际 tokenizer/template 内容和计算语义，拒绝源摘要不变的语义字段篡改。
  既有配对须重新验证；此项不表示原生音频推理或 ASR 精度通过。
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
