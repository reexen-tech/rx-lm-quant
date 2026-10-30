# 与官方 llama.cpp 同步

更新日期：2026-10-29。改本文时改这一行。

只讲**怎么把官方代码合进来**。当前树相对官方多了什么见 [OUR_CHANGES.md](OUR_CHANGES.md)；某一次合入发生了什么见 [official-merge-log/](official-merge-log/README.md)。已审核政策见 [MERGE_CONSTRAINTS.md](MERGE_CONSTRAINTS.md)；产品门禁评测见 [MERGE_QUALITY.md](MERGE_QUALITY.md)。专用 skill 源码见 [reex-upstream-sync/SKILL.md](../../skills/reex/reex-upstream-sync/SKILL.md)，安装后可用 `$reex-upstream-sync` 编排这些脚本，完成冲突迁移、验证及修订。skill 不包含定时调度，也不自动授权正式合入。

当前 `rx-lm-quant/llama.cpp` 没有独立官方 Git 历史，**不能** `git merge upstream/main`。必须用三方快照。

## Git 提交同步入口（阶段一、二）

使用 `reex-upstream-sync` skill 开始或继续同步时，先检查内部仓库整个工作区干净（包括暂存、未暂存、未跟踪文件），且没有未结束的 Git 操作。不满足时提示人工清理并停止，不自动 stash、提交或清理。

确认是新一轮后，先执行 `git switch main`、`git pull --ff-only origin main` 并重新读取更新后的 manifest，再查询官方远端目标分支并冻结最新提交，不能把未经查询核实的本地 HEAD 当成最新版本。随后先只读检查已有官方仓库和缓存的 B/U commit、快照 tree/blob 与祖先关系；齐全且校验通过就直接复用，浅仓库或工作区 HEAD 较旧不构成 clone/fetch 的理由。已有官方工作区保持只读，仅缺对象或所需历史时才通过源码之外的独立非 bare 管理缓存获取；没有本地仓库时，从 `https://github.com/ggml-org/llama.cpp.git` 或用户指定的 URL 自动 clone。记录来源、分支、查询时间、完整目标 SHA、本地预检和必要的获取结果；获取失败停止。显式 SHA、用户明确要求的离线模式及恢复已有轮次时，按 [官方源码与目标准备](../../skills/reex/reex-upstream-sync/references/upstream.md) 处理，恢复时保持冻结的 B/U/L。B 等于 U 时，在创建同步分支和运行基线评测之前报告“无上游更新”并结束。

在线目标查询统一使用 skill 的 `scripts/query_official.py --url "$sync_official_url" --output-dir "$sync_work/official-query"`，默认解析符号 HEAD，也可用精确 `--ref refs/heads/...` 或 `--ref refs/tags/...`（annotated tag 解引用）。明确的瞬时 TLS 中断、连接重置、超时、临时 DNS 及 HTTP 408/429/502/503/504 默认最多尝试 3 次，每次 45 秒，间隔 2/5 秒；认证、证书、来源、解析或未知错误立即停止，重试耗尽后也停止。必须确认退出 0 且 `result.json` 的 status 为 passed，再读取 target_commit；首次成功后固定 U，不因 ref 随后前进而换目标。源码外的新输出目录保存 schema_version=1 的 `result.json`、`report.md` 和每次 stdout/stderr 日志，不覆盖失败证据。完整命令见上述准备文档；显式 SHA、离线和恢复不调用查询，不将查询重试套用到 pull/clone/fetch 或模型验证，也不修改全局 Git 配置或切换来源。

确认有上游增量后，处理已有 `auto-upstream-sync` 分支：只有旧轮次已完成、旧 HEAD 已被更新后的 `main` 包含，且没有 worktree 占用或未完成轮次，才归档为 `archive/auto-upstream-sync/<UTC>-<SHA>`，再从更新后的 `main` 创建固定名分支。旧分支有未合入提交、记录不匹配或其他歧义时停止。未完成且与运行记录匹配的分支在上述新一轮拉取之前走恢复流程，不重新 pull 或改变冻结版本。新分支准备成功后冻结内部 L；具体检查、归档与恢复规则见 [skill 工作流](../../skills/reex/reex-upstream-sync/references/workflow.md)。

完整同步通过所需门禁后，将已验证候选交付到 `auto-upstream-sync` 并核对内容一致，提示人工审核确认、提交后手动合并到 `main`；不自动合入主分支或 push。未完成门禁只交付候选和缺失项。验证与接纳完成后，正式基线、合并日志、精度表、索引和 OUR_CHANGES 在同一次同步提交中配套更新，文档使用完成状态，不留合入 `main` 后的收尾待办。此分支流程由 skill 编排，新一轮分支准备由 skill 编排；deliver 另强制检查干净目录、分支和 L，CLI 不切分支或拉取远端。

本 skill 的默认运行门禁已按用户要求收窄为**一个本机已有小模型、一份固定数据、原始 F16/BF16 与唯一量化项 Q8_0_64（--pure）**。同步前先搜索模型/数据，缺失时请人工提供；先从冻结 L 全新编译 cli/perplexity/quantize，完成量化、冒烟、两组 PPL 及对应模型的参考 logits（不计算基线自身 KL），全部成功后才开始 plan/trial 与源码同步。同步后从同一原始模型重新量化并复跑，保持输入、参数和后端一致，KL 只在同步后计算：BF16 新版本对 BF16 基线 logits，Q8_0_64 新版本对 Q8_0_64 基线 logits。两组均须 PPL 相对增幅 ≤ 1%、候选对对应基线的 Mean KL ≤ 0.001；缓存近似产生的小负值保留原值并按回归文档检查容差，结束时报告前后 PPL、PPL 变化、候选对对应基线的 KL、编译/运行状态和日志。流程及比较器见 [小模型回归](../../skills/reex/reex-upstream-sync/references/model-regression.md)。这取代历史全量矩阵作为此 skill 的默认验收范围，也取代“已有失败仍可开始同步”的旧规则；不代表其他功能矩阵已验证。

当前交付见 [20261029 合并日志](official-merge-log/20261029-7df8b87.md)：19 项 required 检查全部通过，包含 12 个侧车回归用例，无质量例外。上一期 [20261009 合并日志](official-merge-log/20261009-5e1d740.md) 也无例外；更早 [20260916 合并日志](official-merge-log/20260916-e13469a.md) 的 GDN KL 单次例外仅适用于当期候选，后续同步不能复用。

`skills/reex/reex-upstream-sync/scripts/sync_official.py` 直接比较已提交的 Git blob 和文件模式，生成冻结计划，再在内部仓库的 detached worktree 中执行无歧义更新。依赖 Python 3.10+、Git 和 POSIX `flock`。已有官方工作区只读；由 skill 编排本地预检与必要的缓存 clone/fetch，驱动本身不 fetch、不创建提交、不 push。baseline/validate 显式运行检查；accept 记录接纳，deliver 交付已核验候选，finalize 在最终提交前更新正式基线和文档，status 读取当前 Git 与证据状态。统一执行器及交付 schema 见 [生命周期命令](../../skills/reex/reex-upstream-sync/references/lifecycle.md)。

同步工具随 skill 一起分发，仓库内源码在 `llama.cpp/skills/reex/reex-upstream-sync/`，安装后可独立运行。以下示例从 `rx-lm-quant` 根目录使用仓库中的 skill：

```bash
sync_skill_dir="$PWD/llama.cpp/skills/reex/reex-upstream-sync"
sync_driver="$sync_skill_dir/scripts/sync_official.py"
```

使用个人安装版本时，将 `sync_skill_dir` 指向实际安装目录，例如 `${CODEX_HOME:-$HOME/.codex}/skills/reex-upstream-sync`；仓库和运行目录仍用命令参数指定。一轮同步固定同一个工具版本。下面使用准备阶段核实的对象仓库 `sync_upstream`、目标完整 SHA `sync_target` 和分支冻结 L `sync_internal`；不得以未经远端查询核实的本地 HEAD 或移动 ref 替代冻结的目标 SHA。本地官方目录无需刷新 HEAD，只要能按这些 SHA 提供完整对象并通过祖先校验即可。同步前 baseline 成功后才执行 plan，三个版本以完整 SHA 冻结：

```bash
python3 "$sync_driver" plan \
  --upstream-repo "$sync_upstream" \
  --internal-repo . \
  --manifest llama.cpp/docs/reex/official-merge-log/official-baseline.json \
  --target "$sync_target" \
  --internal-ref "$sync_internal" \
  --run-dir ../sync-work/<本轮名称>

python3 "$sync_driver" apply \
  --run-dir ../sync-work/<本轮名称>
```

`--base <旧官方SHA>` 可以代替 `--manifest`；`--subdir` 默认 `llama.cpp`。manifest 的基线来源是既有同步日志，不表示本工具重新验证了那次移植。完整同步验证与接纳完成后，在最终同步提交中与日志一起更新 manifest。目标必须等于基线或是其后代；非祖先目标拒绝按普通增量处理。

运行目录必须是两个源码仓库之外的新目录。plan 不创建候选，不受源码工作区已修改、暂存或未跟踪文件影响。全部已提交文件均纳入，包括 `models/` 源码和被 `.gitignore` 匹配但已经跟踪的文件；本入口不隐式按名字过滤生成物。如果提交中含有不应跟踪的产物，应单独审核处理。

产物：

| 文件 | 内容 |
| --- | --- |
| `plan.json` | 可重复的逻辑计划：三方 SHA、路径、Git blob 指纹/模式、操作、原因 |
| `delete.json` | 独立删除清单，绑定计划摘要，执行时必须完整匹配 |
| `run.json` | 本机仓库路径、计划摘要和工具版本摘要 |
| `unresolved.json` | 双方修改、修改/删除、同路径新增及路径结构冲突 |
| `report.md` | 版本、操作计数和结果边界 |
| `state.json` | `planned`、`applying`、`failed`、`mechanical_complete` 及已处理路径 |
| `candidate/` | apply 创建的完整内部仓库 worktree，仅在目标子目录执行计划内更新 |
| `candidate.patch` | 执行完成后的机械更新补丁，含新增、删除、二进制和模式变化 |

路径结构冲突保守处理：例如一方是文件 `a`，另一方有 `a/b`，相关路径均进入待处理清单。apply 对双方修改文件保留内部版本；文本试合并使用下节的 trial 命令，尚不做重命名推断或语义迁移。符号链接按链接内容处理，不遍历目标。当前仅支持 SHA-1 Git 仓库、UTF-8 且无换行/首尾空白的路径；gitlink/submodule 和特殊条目明确报错。

apply 持有本轮独占锁，重新从冻结对象重建计划并核验删除清单。首次执行和恢复都检查整个候选仓库：计划内路径只能是原始值或预期结果，其他路径必须等于内部起始提交。复制为单文件原子替换，逐操作记录状态，最终核对完整文件树。审阅补丁使用独立临时 index，不污染候选 index；会向内部 Git 对象库写入补丁需要的 blob。

中断后重复相同 apply 命令即可。即使文件已经写完、状态尚未落盘，也会根据内容识别并跳过。候选被人工修改、新增未跟踪文件、HEAD 变化或 checkout 过滤器造成内容变化时，脚本拒绝覆盖。此时检查原因，必要时用新的运行目录重建，不直接修改计划绕过检查。人工开始迁移冲突之后，不再用 apply 重放机械阶段。构建和测试输出放到 candidate 之外。

退出码 `0` 表示本条命令完成；`2` 表示错误。`mechanical_complete` 仅表示机械计划执行完毕，即使 `unresolved > 0` 也可到达该状态，**不是整轮同步成功或质量验证通过**。硬中断可能留下 `applying`；下一次 apply 会重新校验内容。初始化未完成的运行目录应保留排查并换新目录重新 plan。当前不自动删除候选；清理 worktree 时使用 `git worktree remove <候选路径>` 并保留需要的证据。

测试（使用临时 Git 仓库，不运行模型）：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s "$sync_skill_dir/scripts" -p 'test_sync*.py'
```

实际同步仍按下文停审点与 `MERGE_CONSTRAINTS.md` 的基线、验证和正式接纳要求执行。

## 文本试合并与冲突报告

plan 之后即可运行，不要求先 apply：

```bash
python3 "$sync_driver" trial \
  --run-dir ../sync-work/<本轮名称>
```

trial 复核冻结计划和 Git 对象，只向运行目录的新 `trial/` 目录写报告，不修改 plan、删除清单、机械执行状态、候选、源码或已接纳基线。重复运行默认拒绝覆盖已有结果；用 `--output-name trial-2` 指定本轮下另一个新目录。运行时与 apply 共用独占锁。

对三方均为普通文件、双方都修改的路径，使用 `git merge-file --stdout --diff3` 试合并，关闭隐式 ours/theirs 选择。仅尝试无 NUL 且可解码为 UTF-8 的内容；识别到已有冲突标记或类似整行分隔符时保守跳过。文件模式按三方规则记录在结果中。所有结果均标记 `review_required=true`；CUDA、类型/ABI、KV、计算图、模型、转换器/视觉和构建路径另加风险域提示，不能把未命中提示理解为低风险。

| 状态 | 含义 |
| --- | --- |
| `text_clean` | 文本合并成功，原始字节保存为 `merged`；仍需语义审核与验证 |
| `text_conflict` | 存在重叠修改，`conflicted` 包含 INTERNAL / BASE / OFFICIAL 三方标记 |
| `structural_conflict` | 修改/删除、同路径新增、文件/目录结构等问题，不尝试文本合并 |
| `unsupported_type` | 涉及符号链接等非普通文件，不尝试文本合并 |
| `non_text` | 含 NUL 或非 UTF-8，不尝试文本合并 |
| `existing_markers` | 输入已有疑似冲突标记，保守留待审核 |
| `tool_error` | Git 执行失败、超时或退出状态与冲突标记不一致 |

`trial/report.md` 汇总路径、状态、冲突块数量、风险域与证据链接。`trial/result.json` 记录计划摘要、版本、工具摘要、逐文件输入指纹、输出 SHA256、输出模式与结果状态。每个编号子目录保存存在的三方原文（包括符号链接内容，均按普通文件保存）、可生成的双方文本 diff、目标范围内该路径的上游提交列表和 merge stderr。该提交列表是按精确路径筛选的辅助材料，不包含跨文件调用关系或重命名前路径的完整历史。

冲突行号是 `conflicted` 输出中从 1 开始的行号，包含 `start/base/separator/end`；不是原文件行号。文本成功产物和冲突产物均不自动写入 candidate，也不从原计划的 `unresolved.json` 移除路径。

退出 `0` 表示试合并完整执行，即使仍有冲突；有 `tool_error` 或流程错误时退出 `2`。试合并运行状态独立存放于 `result.json`，不会把机械阶段状态改为失败。中断留下的 running/failed 报告可供排查；使用新的 output-name 重跑，避免覆盖证据。

## 接纳文本结果、登记解决决定与组装候选

这一步把试合并产物变成显式解决方案包。它不推断冲突解决方法，也不替代语义验证。

```bash
python3 "$sync_driver" resolutions \
  --run-dir ../sync-work/<本轮名称> --trial-name trial
```

默认生成本轮下的新 `resolutions/` 目录；可用 `--bundle <名称>` 选择其他新包。命令检查 trial 的计划摘要、路径覆盖、输入指纹和成功合并产物 SHA256，将 `text_clean` 结果复制为按内容哈希命名的普通文件。其余路径登记为 `pending`。`decisions.json` 是执行输入，`decisions.md` 供阅读。导入的文本结果仍未经过语义验证，可以在组装前改为另一个文件、keep 或 delete。

针对每个 pending 路径，明确记录决定和依据。`--path` 相对 `llama.cpp` 子目录；源码修订文件应保存在候选之外：

```bash
# 使用手工或后续 skill 生成的修订文件，复制原始内容并记录 SHA256。
python3 "$sync_driver" resolve \
  --run-dir ../sync-work/<本轮名称> \
  --path src/llama-graph.cpp --action file \
  --source ../sync-work/resolved/llama-graph.cpp \
  --mode 100644 --reason '说明如何保留新版官方行为及 REEX 接缝'

# 明确保留内部现状（包括内部已删除的路径）。
python3 "$sync_driver" resolve \
  --run-dir ../sync-work/<本轮名称> \
  --path <路径> --action keep --reason '填写保留依据'

# 明确删除；将记录到冻结执行清单的 delete_paths。
python3 "$sync_driver" resolve \
  --run-dir ../sync-work/<本轮名称> \
  --path <路径> --action delete --reason '填写删除依据'

python3 "$sync_driver" assemble \
  --run-dir ../sync-work/<本轮名称>
```

上述命令均支持 `--bundle`，默认 `resolutions`。file 只接收普通源文件，模式限 `100644` / `100755`；符号链接不得作为修订源文件。空依据、未决清单之外的路径、哈希不符、残留疑似冲突标记均会拒绝。keep 只是有依据地保留内部现状，不能为了清空 pending 而批量选择 keep。

assemble 要求所有路径都有决定，并将机械更新和解决决定一起应用到 **`resolutions/candidate/`**，无需先运行 apply，不覆盖原机械候选。组装前检查结果路径是否互相冲突。当前不执行文件/目录形态迁移：这类变化需要另行增加明确的目录操作计划；可以登记保持内部结构的决定，但不能静默改变结构来消除冲突。跨文件适配使用下节 adapt 显式登记。

首次组装时写入 `execution.json`，冻结计划摘要、decisions 摘要、删除路径和预期完整文件树摘要。开始后 resolve/adapt 不再允许改包，人工直接修改 decisions 也会导致重试失败。需要更改方案时，使用下节 revise 复制到新的 bundle；也可以从 trial 重新建包。已开始执行的包可重复 assemble 恢复；执行前后校验整棵候选树，保留全局运行锁，补丁包括机械更新和解决后的内容。

成功后产物为 `candidate.patch`、`state.json` 和 `report.md`；状态是 **`candidate_complete_unvalidated`**，并记录候选树摘要。该状态表示所有登记决定已写入，没有 pending；不表示行为正确、模型质量通过或可以发布。原 plan、机械执行状态、原始 unresolved 清单与正式基线不变。此阶段不自动更新目标分支，不推进 manifest。

## 跨文件适配与方案修订

当接缝迁移还需要修改其他文件时，用 adapt 扩展当前方案。路径仍相对 `llama.cpp`，不允许越过子目录修改上层项目；属于原未决清单的路径继续用 resolve。

```bash
python3 "$sync_driver" adapt \
  --run-dir ../sync-work/<本轮名称> --bundle resolutions \
  --path src/reex/helper.cpp --action file \
  --source ../sync-work/resolved/helper.cpp --mode 100644 \
  --reason '说明此 helper 如何配合新接缝'

python3 "$sync_driver" revise \
  --run-dir ../sync-work/<本轮名称> --bundle resolutions \
  --new-bundle resolutions-v2 --reason '根据本轮验证失败修订适配'
```

adapt 支持 `file`（新增或替换普通文件）、`delete`（删除计划结果中存在的文件）和 `drop`（移除已有适配，恢复原计划行为）。file 必须给 source；delete/drop 不接受 source。空理由、重复覆盖未决清单、非法路径或残留疑似冲突标记会拒绝。

适配保存在 decisions 的 `adaptations` 数组。`before` 是**原机械计划预期结果**的 Git blob/模式指纹，新路径为 null；每次加载均与冻结计划重新核对。适配最终结果覆盖该路径原机械操作，包含“恢复为原内部版本”这种撤销官方更新的显式决定。文件内容复制到按 SHA256 命名的 sources；操作依据和 drop 历史记录在包中，随 decisions 摘要一同冻结。

revise 接受未组装、组装完成或执行失败的方案包。它校验源包决定与已有冻结摘要、所有修订源文件哈希，然后复制决定、适配和源文件到**全新的包**；记录父包名称、父 decisions 摘要和修订原因。不复制 candidate、execution、state 或 validation，不继承旧验证通过状态。源包及其日志保留。后续 resolve/adapt/assemble/validate 均指定新 bundle。修订文件应保存在候选外，用登记命令导入；不要直接改冻结候选来绕过计划。

## 统一验证入口

```bash
python3 "$sync_driver" validate \
  --run-dir ../sync-work/<本轮名称> --bundle resolutions-v2 \
  --config "$sync_skill_dir/assets/sync-validation.example.json" \
  --output-name validation-1
```

配置示例 [sync-validation.example.json](../../skills/reex/reex-upstream-sync/assets/sync-validation.example.json) 演示 CPU 配置及 cli/perplexity/quantize 编译，并将尚未配置的原始模型、Q8_0_64 运行回归列为必测但跳过。它**不是正式质量门禁**：即使示例中的编译成功，最终也只会是 incomplete。本 skill 的正式配置按上文小模型回归规则落实模型/数据、基线和比较器；其他任务要求完整门禁时再按 `MERGE_CONSTRAINTS.md` / `MERGE_QUALITY.md` 扩展。validate 本身不从日志猜测 PPL 或性能是否合格。

配置为 schema_version=1 的 JSON，checks 非空且至少包含一个 required 检查。每项包含：

| 字段 | 说明 |
| --- | --- |
| `id` | 唯一标识，仅字母、数字、下划线和连字符 |
| `argv` | 非空命令参数数组，直接执行，不经 shell 解释 |
| `cwd` | `output`（默认）、`candidate` 或 `subtree` |
| `env` | 此命令追加/覆盖的环境变量；显式值会写入报告，不放密钥 |
| `timeout_seconds` | 正有限数，默认 300；超时终止命令进程组并记录 timeout |
| `required` | 默认 true；required 被跳过则整轮不能通过 |
| `requires` | 所需文件/目录路径列表，缺少则记录 skipped 和缺失路径 |
| `depends_on` | 依赖的之前检查 ID；未 passed 则 blocked，不运行本项 |
| `artifacts` | 本次输出目录内的产物路径，记录 SHA256；数值比较器的 result.json 应声明为产物 |
| `skip_reason` | 显式跳过理由；该项不执行 argv |

argv、env 和资源路径支持字面占位符 `{candidate}`、`{subtree}`、`{bundle}`、`{output}`，其他大括号保持原样。资源相对路径从本次 output 目录解析。命令继承当前环境并默认设置 `PYTHONDONTWRITEBYTECODE=1`；可在 env 中显式覆盖。配置会执行其中的程序，应使用经过检查的本地配置；本入口不是命令沙箱。

可选顶层 `inputs` 列表使用 `{"path": "...", "sha256": "完整小写SHA256"}` 固定模型、数据或其他输入文件。运行前后均校验哈希；requires 只检查存在性，不代替输入内容校验。大型模型哈希有相应 I/O 成本。

validate 仅接受已组装的 `candidate_complete_unvalidated` 候选。开始前和每项检查前后核对 detached HEAD、所属仓库、完整候选文件树摘要、冻结执行摘要和 decisions 摘要。源码被修改、出现新文件或方案改变会立即失败并停止后续检查。构建、缓存、日志应写到 `{output}`，默认 cwd 也在该目录。即使设置 PYTHONDONTWRITEBYTECODE，显式 compileall 等仍可能写缓存，配置需自行选择仓库外输出。

产物位于 `<bundle>/<output-name>/`：配置快照 `config.json`、运行结果 `result.json`、人可读 `report.md`、每项 stdout/stderr 日志。报告绑定配置摘要、完整候选摘要、方案与执行摘要，记录解析后的命令、cwd、显式 env、耗时、退出码及日志哈希。配置之外的依赖和继承环境未被完整锁定；这不是完整环境复现系统。

单项状态为 passed、failed、blocked、skipped、timeout 或 error。整轮有失败/超时/执行错误时 failed；没有这些错误但有必测项跳过或阻断时 incomplete；所有必测项通过且无失败时 passed。普通命令失败后阻断其 depends_on 下游，继续收集独立检查结果，候选内容漂移或输入错误则停止。退出码仅 passed 为 0，其余为 2。被中断的运行保留结果和日志，不续跑或覆盖旧验证目录；使用新 output-name 重跑。

验证通过只表示**该候选通过这份配置定义的检查**，不改变原组装状态，不自动合入、发布或推进基线。后续接纳必须重新核对内容与配置绑定，不能只读取旧报告中的 passed 字样。

## 原目录快照入口

1. 冻结旧官方 SHA、目标官方 SHA、`rx-lm-quant` SHA。
2. 用 `skills/reex/reex-upstream-sync/scripts/sync_official_snapshot.py` 生成全量 JSON 和 copy/replace/delete 清单（清单不入库）。
3. 在独立候选目录做机械同步；双方都改的文件以目标官方为底稿，再移植 REEX 增量（`=== REEX BEGIN/END ===` 或 `reex/`）。
4. 审核内部独有文件；构建产物、日志、GGUF 不进源码树。
5. 扫冲突标记、旧类型编号、无 REEX 标记的内部 diff。
6. 通过官方等价、产品默认、REEX 构建矩阵和模型回归后，一次性覆盖 `rx-lm-quant/llama.cpp`。
7. 在 `docs/reex/official-merge-log/` 新开一期日志，并更新 [OUR_CHANGES.md](OUR_CHANGES.md) 里过时的基线、接缝、类型号。

在 `llama.cpp` 仓库根生成报告（不改源码）。官方对照树和清单用相对本仓根的路径，不写个人 home 或共享盘绝对路径：

```bash
python3 skills/reex/reex-upstream-sync/scripts/sync_official_snapshot.py \
  --base ../official-snapshots/<old-sha> \
  --official ../official-snapshots/<new-sha> \
  --internal . \
  --base-commit <old-official-commit> \
  --official-commit <new-official-commit> \
  --internal-commit <rx-lm-quant-commit> \
  --report ../sync-work/three-way-inventory.json \
  --copy-list ../sync-work/copy.txt \
  --replace-list ../sync-work/replace.txt \
  --delete-list ../sync-work/delete.txt
```

机械复制/替换/删除只能来自上述显式清单。

四个停审（基线 → 分类 → 机械同步 → 迁移与验证）见 [MERGE_CONSTRAINTS.md](MERGE_CONSTRAINTS.md)。未确认不 commit，不自动 push，不改官方 clone。

## 把 origin/main 合进 overlay 工作树

`ours` = 当前官方 overlay 底稿。移植 `theirs` 的意图，热点官方文件不对 `checkout --theirs`。已从本树删除的类型/算子（如 QSERVE / QOQ）不迁回。冒烟：`llama-cli` 加 `-st --simple-io --no-jinja`。

## 以后若有独立官方 Git 历史

才使用 `git remote add upstream` + `git merge upstream/main`。命令备忘见 [`scripts/reex/sync_upstream_official.md`](../../scripts/reex/sync_upstream_official.md)；`scripts/reex/sync_and_merge.sh` 同样只适用于那种仓库。冲突时以官方行为为底，按 [OUR_CHANGES.md](OUR_CHANGES.md) 把内部增量迁到新代码上。
