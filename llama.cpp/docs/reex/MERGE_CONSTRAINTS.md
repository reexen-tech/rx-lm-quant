# 合官方：已审核约束

更新日期：2026-09-16。改本文时改这一行。

来源：首次合入审核的「已确认的审核决策」与「外部兼容合同」。那一次目标冻结为 `ece963f`；以后每次自己冻结目标 SHA，政策不变。

怎么做三方快照见 [sync.md](sync.md)。接缝和类型号见 [OUR_CHANGES.md](OUR_CHANGES.md)。产品门禁评测见 [MERGE_QUALITY.md](MERGE_QUALITY.md)。

## 范围

- 完整同步官方源码树（含 `models`、tests、examples、docs、`.github/.devops`）。排除 `.git`、build、cache、输出、模型权重等非源码产物。
- 保留全部已跟踪且非生成物的内部能力；功能清理不夹带在同步里。
- 继续 vendor snapshot，不 graft 官方历史、不改成 git subtree。以官方 SHA + manifest 做后续基线。
- 仓库内只跟踪精简来源 manifest、内部 overlay 清单和同步说明；大体积逐文件 diff / 临时报告留仓库外。
- 首次导入不是纯官方快照；最近旧官方参照不能当绝对 merge-base。

## 官方等价与开关

- 关闭全部 REEX 开关时，行为与目标官方 SHA 等价；内部行为必须受开关隔离。
- 保持产品默认 ON：`GGML_USE_REEX_Q64`、`GGML_REEX_LUT`、`GGML_REEX_LUT_SFU`、`GGML_REEX_LUT_SFU_TANH`、`GGML_REEX_LUT_DIV_HIGH_PRECISION`、`GGML_REEX_BF16_PIPELINE`、`GGML_REEX_GDN_STEP_BF16`、`GGML_REEX_BF16_SCALE`、`REEX_SAGE_A8W8`。「官方等价」门禁必须显式关掉它们以及所有其他 REEX/TurboQuant 开关。普通默认构建 ≠ 官方构建。
- REEX 开启时保留内部功能意图和既有质量门限；允许按新官方架构重写并重新建立数值基线，不强行保留旧实现或逐 bit 输出。
- FATTN、MMQ、KV cache 等高风险区域以新版官方架构为底，REEX 抽成适配层和薄钩子；删除旧 WMMA/MMQ/KV 双轨。
- 16/31/63 段 LUT 都是正式支持能力；同步时修订任何「production 只允许 16 段」的文档或编译限制。

## 类型、ABI、硬件合同

- 官方 ggml/GGUF 类型 ID 优先。与 REEX Q64 冲突则重编号 REEX 类型并重生成 GGUF：保持类型名和硬件位流语义，不屏蔽官方类型，也不兼容旧数字 ID。
- 不承诺旧版 `libllama`/`libggml` C/C++ ABI。公共 API 跟随目标官方，只迁移内部工具实际需要的 REEX 扩展。
- 不承诺旧 REEX GGUF 继续兼容，必要时重生成。
- 保留已文档化的 Q64 补码语义、HW tiled layout、dump/bin/CSV 等硬件交换协议。允许重生成 GGUF 容器，不能借同步改变硬件数值/位流合同。
- 活号段以 [OUR_CHANGES.md](OUR_CHANGES.md) 为准：官方类型不得改号；TurboQuant `500–504`；Q64 `516–529`；`Q16_0=530`；`GGML_TYPE_COUNT=531`。公开 `include/llama.h` 的 `llama_ftype` 不加 Q64。

## 用户兼容面

- 保持 `rx_met_llm` 配置和 CLI 调用兼容：`rx-met`、`python -m rx_met_llm`、`examples/llm_quick_start.py`、v1/v2 JSON、`REEX_Q64_PSUM_BITS`。
- `rx_met_llm` 继续自行解析二进制并覆盖 JSON `binaries.*`，不恢复用户 JSON 路径覆盖。允许 native 包布局、安装接口和 resolver 一起迁移，只要求 `rx-met`/JSON 用户接口保持。
- 发布产物必须继续让 pipeline 拿到 `llama-quantize`、`llama-imatrix`、`llama-perplexity`、`reex-hw-convert`、`convert_hf_to_gguf.py`。native 包目录/库名/安装环境变量/tarball 布局可以变，但 resolver、Docker/安装脚本、验证与文档必须一起改。
- `llama-quantize` 保持 `flags... <input> <output> <type> <threads>` 和现有 `*_64` / `*_64S` 类型名。
- `llama-perplexity` 保持可解析的 `Final estimate: PPL = X +/- Y`。
- `reex-hw-convert` 保持 `--in-gguf`、`--out`、pattern/tensor/dump 参数及退出码：`0` 成功、`1` 无可转换 tensor、`2` 硬错误。
- `convert_hf_to_gguf.py` CLI 保留；实现以官方 `conversion/` 为底迁移内部 Qwen/REEX 支持，不保留旧单文件双轨。
- Python 兼容范围 = 仓库内脚本、CLI、配置入口。内部模块路径和可导入函数不是契约。
- v1/v2 JSON 与当前 stage 产物命名继续兼容。修正文档里与代码不一致的 `aimet_llama`、手写 `binaries.*`、`hw_export.patterns`。

## 门禁

以下是完整产品矩阵。用户已将 `reex-upstream-sync` 的默认范围收窄为一个小模型、一份数据、F16/BF16 与 `Q8_0_64 --pure`；该流程采用 [sync.md](sync.md) 与 skill 的小模型回归口径，要求同步前基线全部成功，优先于下列历史“已有失败可继续”的规则。完整矩阵未执行时不得声称全部功能已验证。

- 分层：构建、单测、官方等价、核心 REEX 必须过。所有 REEX runtime 相关的文档化/用户可调用功能、构建开关、输出协议、量化工作流必须有对应 E2E。与 REEX runtime 无关的纯研究工作流保留源码，不作为本次放行门禁。
- 「需 E2E 的内部能力」按每个 REEX runtime 相关的文档化/用户可调用功能、构建开关和输出协议定义。内部 helper 由这些入口的调用链覆盖，不逐 helper 建门禁。
- 全部已跟踪构建选项进端到端矩阵，包括 `GGML_REEX_KV_EXPERIMENTAL`、31/63 段 LUT、BF16 scale 和各 `GGML_REEX_LUT_NATIVE_*` 组合；不能以「实验/非默认」跳过。
- 构建选项：每项 ON/OFF + pairwise，再补产品默认和高风险组合。不跑除互斥项外的完整笛卡尔积。
- 每个构建选项至少在一个适用模型完成 E2E；产品默认及高风险组合覆盖全部三模型。
- 代表模型固定：Qwen2.5-7B（普通 dense）、Qwen3.5-9B（hybrid dense）、Qwen3.5-35B-A3B（MoE）。
- 全部 REEX Q64/Q64S 量化类型在三模型完成 GPU E2E。CPU：Qwen2.5-7B 覆盖全类型/选项；9B/35B 只补关键路径 CPU/GPU 对照。
- 产品默认、高风险、协议组合：三模型完整 WikiText + CCI2，完整 PPL/KLD/层 dump。其余 pairwise：固定短输入确定性 smoke。
- 性能：只覆盖产品默认和性能敏感高风险组合；固定预热，至少 3 次取中位数；独占或稳定低负载时段。
- 修改源码前必须在当前合入分支采集同机、同输入的同步前基线；同步后按相同口径 A/B。
- 允许重生成的 REEX GGUF：同一 HF/F16 输入分别用同步前后工具生成，再比质量、类型布局和硬件协议。
- 「官方等价」用同一工具链分别构建官方目标 SHA 和内部全关版，对同一测试和模型输入做行为对照，不以源码审计代替运行验证。
- 同步前既有失败不阻止开始，必须记录；同步后不得新增或恶化，最终未解决项单列。
- 缺少硬阈值的 Q8 E2E、CUDA A/B、层 dump 等：协议/输出类别必须精确一致；PPL/精度/性能做同步前后同口径对比并经人工审核放行，不能只看退出码。
- 同步前基线、代码同步、同步后验证都在当前机器执行。共享盘只放大型产物，不当代码执行环境。
- 功能/质量测试与同步前使用相同 GPU 拓扑。每次运行前估算显存、读现有占用、留安全余量；够就可以共存。其他声明支持的 CUDA arch 至少交叉编译和链接。
- 为全部构建选项准备机器可读矩阵和统一入口，逐项记命令、环境、输入、结果和未通过原因。

本 run 明确收窄到「产品门禁 Q4/Q8 --pure」时，按 [MERGE_QUALITY.md](MERGE_QUALITY.md) 执行，并在 merge log 写明收窄。未收窄则按本节矩阵。

## 存储、停审、停止条件

- 本地盘：高频构建、临时日志、批次暂存。共享盘：归档基线、报告、代表 GGUF、golden、日志、验证结果。禁止在共享盘编译、Git checkout 或持续高频写日志。每批本地校验后以 `.partial` 上传，核对大小与 SHA-256 再原子改名。
- `ARTIFACT_ROOT` 必须有任务 README（含预计清理日期）；大型文件提供 `SHA256SUMS`。路径用环境变量或显式参数，不写死失效的 `/mnt/data8t`。
- 删除必须读单独明确清单，不提供隐式删除。不依据关键词直接删除文件。
- 四个停审：同步前基线、全量分类、机械同步、手工迁移与验证。每次通过后，只有明确确认才阶段性提交。不自动 push。不修改官方仓库。
- 已承诺能力无法适配新官方架构 → 停止该功能域并单独评审。不得静默关闭、降级或保留旧官方子系统双轨。
- 语义无法从历史与调用关系确定 → 暂停该文件并确认。
