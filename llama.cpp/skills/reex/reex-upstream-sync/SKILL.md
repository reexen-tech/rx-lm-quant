---
name: reex-upstream-sync
description: 将官方 llama.cpp 的更新同步到 rx-lm-quant 的 REEX 定制源码，使用冻结快照、显式解决方案包和候选验证，处理或继续上游同步、冲突迁移及同步失败后的修订。用于 REEX vendor 同步，不用于一般 Git merge、单独修复业务 bug 或创建定时任务。
---

# REEX 上游同步

目标是保留 REEX 功能合同，迁移到指定官方版本，交付有完整修改依据及验证证据的候选。使用本 skill 自带的 [scripts/sync_official.py](scripts/sync_official.py)，同目录包含全部同步模块与测试；不要另写同步引擎或直接 merge 不相关的 Git 历史。定时调度不在本 skill 范围内。

## 定位与范围

优先使用用户给定的仓库、官方 URL、目标、run-dir、bundle 和验证配置；否则从工作目录定位含 `llama.cpp/docs/reex/official-merge-log/official-baseline.json` 的内部仓库，并检查相邻的 `llama.cpp-official` 和已有官方缓存。目录名不能证明来源；先核实本地对象，缺少所需对象或历史时才按下文获取，没有本地仓库时自动 clone，不因此要求用户先准备源码。skill 安装目录不是项目根，产品仓库也不必包含同步工具。

读取项目的 `AGENTS.md`（如有），以及内部 `llama.cpp/docs/reex/` 下的：

- `sync.md`：当前命令、文件格式、状态和限制；执行前以入口 `--help` 核对所需命令。
- `official-merge-log/official-baseline.json`、`OUR_CHANGES.md`、最近一期 `official-merge-log/`：已接纳版本、能力和接缝。不要把历史日志中的“尚未提交”当成当前 Git 状态。
- `MERGE_CONSTRAINTS.md`、`MERGE_QUALITY.md`：功能合同、同步前基线、开关矩阵和评测口径。

以请求范围决定终点：仅盘点/试合并就交付报告；要求迁移则推进候选与验证；要求继续则先读已有 plan、decisions、execution、state 和验证结果。不要因已有运行目录就重新 plan，也不要把创建/查看 skill 当成实际同步授权。

## 启动或恢复

实际使用本 skill 开始或继续同步（包括盘点/试合并）时，先检查内部仓库整个工作区：暂存、未暂存、未跟踪文件均须为空，也不能有未结束的 merge/rebase/cherry-pick 等操作。不干净时列出状态，提示用户先人工清理并停止；不得自动 stash、commit、reset、clean 或替用户中止 Git 操作。此规则不阻止仅查看报告或维护 skill 本身。

先区分新一轮与恢复已有轮次。新一轮必须切换内部 `main`、执行 `git pull --ff-only origin main`，再读取更新后的基线；拉取失败即停止，不跳过拉取或自动解决分叉。确定有上游增量后，才从更新后的 HEAD 创建并切换到 `auto-upstream-sync`、冻结 L。已有同名分支时分类处理：确认上轮已完成、旧 HEAD 已被更新后的 main 包含且无 worktree 占用，自动归档旧本地分支后新建；未完成且匹配的轮次走恢复；未合入、状态不明或证据矛盾时保留现场并报告，不重置、强删或强行覆盖。归档条件、命令及记录见 [references/workflow.md](references/workflow.md)。

新一轮执行前必读 [references/upstream.md](references/upstream.md)：未指定目标时，使用 [scripts/query_official.py](scripts/query_official.py) 查询官方远端默认分支并冻结查询时的最新提交，不能把未经核实的本地 HEAD 当成最新。查询默认最多尝试 3 次、每次限时 45 秒，明确的瞬时网络错误按 2/5 秒退避重试；认证、证书、来源、ref 解析或未知错误立即停止，重试耗尽后停止，逐次日志和结果保留在源码外的新目录。只在查询退出 0 且结果为 passed 后使用目标 SHA，不把该规则套用于 pull/clone/fetch。随后只读检查已核实来源的本地仓库：B/U commit、tree、所需 blob 齐全且祖先校验通过，就直接用作 `sync_upstream`，跳过 clone/fetch。浅仓库、工作区 HEAD 较旧或本轮没有 fetch 记录，都不等于缺少所需对象；不得仅凭这些状态决定下载。已有官方工作区保持只读，确有对象或历史缺口时才在源码外非 bare 管理缓存获取；没有本地仓库时自动从 `https://github.com/ggml-org/llama.cpp.git`（或用户指定来源）完整 clone。来源、权限、磁盘或 clone/fetch 错误必须报告并停止，不回退到旧快照。用户指定 SHA、离线模式或恢复已有轮次时遵循其目标，不调用查询脚本、不重新选择最新版本；不要假定官方分支叫 main。

冻结 B（已接纳官方 SHA）、U（目标官方 SHA）、L（内部提交）和源码子目录；记录来源 URL、目标 ref、查询时间和获取证据。基线来源不一致时先查历史，仍无法确定就报告具体分歧，不能猜基线。校验 B/U 对象完整且 U 是 B 的后代；U=B 时报告“无上游更新”并结束，不归档或创建同步分支、不跑模型评测，也不声称完成了新的同步验证。尚未交付时恢复原轮次须核实分支、L 与运行记录，沿用冻结 B/U/L，不重新 pull/rebase；官方缓存丢失只补齐原冻结对象。

脚本只读取提交内容，但不能利用这一点绕过上述干净工作区前置要求。工具从当前 skill 的 scripts 运行并记录版本；所有命令持续使用已选驱动路径，不在不同候选中切换工具版本。用户明确指定其他驱动版本时遵循该选择并核实接口。

开始同步前必须先编译并运行冻结 L，编译、量化、冒烟、PPL 和两份基线 logits 全部通过后才 plan/trial 或迁移源码；同步前不计算 KL。先在服务器搜索已下载的适用小模型和数据集，找不到就报告搜索范围并请人工提供，暂停同步。编译、推理、量化或评测失败也暂停，不以“已有失败”继续。使用 `baseline` 在独立冻结 worktree 执行，产物放源码外；使用 `regression-config` 从成功基线生成候选的 validate 配置。统一命令、配置和执行环境见 [references/lifecycle.md](references/lifecycle.md)。

本 skill 的用户指定默认门禁为一个小模型、一份固定数据、原始 F16/BF16 与唯一量化项 `Q8_0_64 --pure` 的同步前后回归，取代历史文档的三模型/全量量化矩阵作为本流程默认范围。完整执行前必读 [references/model-regression.md](references/model-regression.md)，其中规定资源发现、基线命令、对应模型的基线 logits、配置绑定及报告；只读取已有报告无需重跑基线。

调用方式和恢复路径见 [references/workflow.md](references/workflow.md)。它补充编排要点；完整 CLI 与 schema 以项目 `sync.md` 为准。

## 迁移决定

按功能域处理相关文件，而不是逐冲突块取 ours/theirs。读取三方原文、双方 diff、上游提交及调用者，确认新版官方的变化意图与 REEX 必须保持的行为。精确路径提交列表不覆盖跨文件依赖或重命名前历史，必要时继续查官方 Git 和内部历史。

- **text_clean 仍需审核。** 特别检查分发条件、supports_op、类型表/编号、KV 生命周期、计算图、转换器 sidecar、CMake 开关和调用参数。即使双方改在不同位置，也可能产生运行时错误。风险标签只辅助排序，不是安全证明。
- 用新版官方架构承载 REEX 能力，保留短接缝和独立实现。以项目当前合同判断类型、ABI、硬件位流和默认行为；不在 skill 固化易过时的类型号、默认开关或数值阈值。
- `resolve --action file` 登记原未决路径的完整修订文件，`adapt` 登记该子目录内其他必要修改。源文件放 run-dir 的编辑暂存区；登记后 sources 是按哈希保存的产物，不直接编辑。
- `keep`/`delete` 必须说明功能层面的保留/移除理由。内部删除、官方修改不自动等于恢复，也不自动等于继续删除。不得批量 keep 来清空 pending，不以关闭功能、降级门禁或删除测试绕过失败。
- 文件/目录形态迁移、子模块、子目录外修改等工具暂不支持的操作，列出具体缺口和所需操作；不直接改 candidate 或篡改计划绕过校验。只有任务包含工具扩展时才实现该扩展。

迁移涉及文档变更时，也通过 resolve/adapt 将 `OUR_CHANGES.md` 中接缝说明等纳入候选。正式 baseline manifest 仅在本轮验证与接纳完成后更新；与日志、精度表、索引和 OUR_CHANGES 一并纳入最终同步提交，不因文本合并或构建成功提前推进，也不留到合入 main 后再补。

## 验证与修订

所有 pending 都有依据之后 assemble；`candidate_complete_unvalidated` 只表示决定已应用。使用匹配本轮范围的显式验证配置，重新编译候选的 cli/perplexity/quantize，用同一原始模型和数据重新量化 Q8_0_64，运行两组冒烟及 PPL/KL。前后模型、数据、参数、后端与 GPU 拓扑相同，KL 只在同步后计算：BF16 候选对同步前 BF16 logits，Q8_0_64 候选对同步前 Q8_0_64 logits。不要求任何基线自身 KL；不可比则不通过。

原始与 Q8_0_64 两组均要求 PPL 相对增幅 ≤ 1%、候选对对应基线的 Mean KL ≤ 0.001（用户已确认；缓存近似负值按参考文档保留并检查数值容差）。使用 [scripts/compare_sync_metrics.py](scripts/compare_sync_metrics.py) 分别生成报告并作为 required 验证项；不能只看评测命令退出码。本轮编译、运行和数值门禁通过后可接纳；数值例外必须走下述显式授权路径，不能把自动验证改成 passed；不得声称这覆盖了未运行的官方等价或完整功能矩阵。

示例 [assets/sync-validation.example.json](assets/sync-validation.example.json) 刻意保留运行和数值必测项 skipped，不是完整质量配置；根据已发现资源及成功基线落实真实命令。项目旧文档与本流程已确认的范围和阈值冲突时遵循上述用户规则；其他开关或口径歧义需按当前代码核实。

验证命令使用 `{output}` 放构建和日志。`depends_on` 按检查成功状态阻断下游，`requires` 仅检查存在性；用 inputs SHA256 固定资源，用 artifacts 绑定生成的指标报告。检查逐项状态及整体状态，blocked/skipped/incomplete/timeout/error 不能当 passed；passed 仅覆盖该配置，不能代表未配置的功能门禁。

失败后先定位是代码、环境、输入还是口径问题。涉及上游数值修正时先分析其数学和行为意图，并用独立正确性证据判断；不要仅为降低 KL 恢复已知有错的旧实现。需要改源码或决定时用 revise 建新包，保留原失败证据，经 resolve/adapt 更新后重新 assemble/validate。只改检查配置或重试瞬时环境失败可对同一未变候选使用新的 validation output-name。验证重试须有新诊断或明确环境变化；重复失败且无新依据时停止盲重试该项，继续可独立完成的工作。此规则针对编译、模型运行与验证，不影响官方只读查询脚本按已分类瞬时错误执行的有限重试。

## 交付与接纳边界

报告冻结 SHA、run/bundle、候选/补丁、迁移理由、未决项、验证配置与结果，明确“仅盘点”“候选未验证”“配置检查通过”或“仍缺门禁”。对通过报告核对 candidate、decisions、execution、config 的摘要绑定；新修订不得沿用旧 passed。

结束时必须给出编译与冒烟状态、模型/数据/参数、原始和 Q8_0_64 两组的前后 PPL、PPL 变化值、候选相对对应基线的 KL、阈值及判定，并链接日志与报告；失败或资源缺失也报告已完成结果，不只写“测试通过”。

遵循已有授权及仓库真正适用的停审点，不为每条本地命令重复索要许可。若需要用户决定，先完成已授权且不依赖该决定的工作，提供具体路径、冲突和可审阅材料；引用实际约束来源，不把个人偏好写成审批规则。语义无法确定或已承诺能力无法适配时，停在相关功能域，不猜测合同。

要求完整同步且门禁通过或有用户明确批准的限定数值例外时，依次执行 `accept`、`deliver`，随后按 `finalize` 完成日志、文档与基线收尾。命令及例外 schema 见 [references/lifecycle.md](references/lifecycle.md)。`accept` 保留原始失败，例外绑定候选/配置/结果和依据，不能放行构建或运行失败。交付核实工作区干净、`auto-upstream-sync` 指向 L，并核对已验证树；不得在分支仍无同步改动时声称完成。没有提交授权时保留待提交改动，明确提示人工提交；不自动 push。

恢复时先运行只读 `status`，以实际 HEAD/index/工作区及交付回执为准，不用旧 progress.json 推断 Git 状态；已交付后的收尾不重跑分支准备。

成功交付并收尾后必须提示：同步结果位于 `auto-upstream-sync`，需要人工审核确认，再手动合并到 `main`。本流程不自动执行合入 `main`。上传和 PR 仅在用户明确要求时执行，核对现有 PR 以避免重复。未完成门禁时交付候选和缺失项，不提示已可合入。同步验证与接纳完成后，交付内容必须包含更新后的 manifest、完成状态的合并日志/精度表/索引及 OUR_CHANGES；不要在这些完成记录中写“待合入 main 后再更新”。本次提交应包含全部收尾内容。用户明确授权的单次质量例外须绑定候选与结果，保留原始失败证据，不永久改变默认阈值；未获接纳的候选不能只改 manifest 冒充同步完成。此 skill 不创建定时任务，也不向官方仓提交贡献。
