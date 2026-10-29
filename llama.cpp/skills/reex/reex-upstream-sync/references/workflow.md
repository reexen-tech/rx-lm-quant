# 调用与恢复

## 驱动与输入

以下命令可从任意目录运行。先把变量赋为已经核实的实际绝对路径或值：`sync_skill_dir`（本次读取的 SKILL.md 所在目录）、`sync_repo`（内部根）、`sync_official_url`（已确定的来源）、`sync_work`（源码外的准备目录）、`sync_upstream`（官方对象可读的非 bare 仓库）、`sync_target`（目标完整 SHA）、`sync_internal`（内部完整 SHA）、`sync_run`（两个源码仓库之外的本地运行目录）。不把这些示意变量的名称当成路径。

```bash
sync_driver="$sync_skill_dir/scripts/sync_official.py"
python3 "$sync_driver" --help
```

检查当前驱动实际提供 plan、trial、resolutions、resolve、adapt、revise、assemble、validate。缺命令时先定位对应版本，不临时以直接复制替代。不要依赖产品仓库中的旧脚本路径、修改 PYTHONPATH 或将工具复制进候选；安装的 skill 已带齐依赖模块。产品输入仍取冻结提交。

需要验证工具包时：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s "$sync_skill_dir/scripts" -p 'test_sync*.py'
```

验证配置示例在 `$sync_skill_dir/assets/sync-validation.example.json`；项目来源 manifest 与功能合同仍从 `sync_repo` 读取。

## 新一轮

先检查现场并确定是否确为新一轮，以下检查针对内部仓库根目录，不只是 `llama.cpp`。准备记录放源码外的 `$sync_work/preparation.md`，不提前创建 plan 要求的新 `$sync_run`：

1. 执行 `git -C "$sync_repo" status --porcelain=v1 --untracked-files=all --ignore-submodules=none` 并检查命令成功。任何输出都表示不干净；展示状态并提示用户人工清理，立即停止。结合 `git status` 和 Git 状态路径检查未完成操作（如 `MERGE_HEAD`、`rebase-merge`、`rebase-apply`、`CHERRY_PICK_HEAD`、`REVERT_HEAD`、`sequencer`，路径用 `git rev-parse --git-path` 解析）；即使没有文件差异也应停止。不要 stash、commit、reset、clean 或自动 abort。
2. 检查本地 `main`、`refs/heads/auto-upstream-sync`、`git worktree list --porcelain` 和已发现的运行记录，记录旧同步分支 HEAD。明确恢复或存在与该分支匹配的未完成轮次时，先读下文恢复规则与只读 `status`，不要执行新一轮的 pull/归档。其他 worktree 占用同步分支或轮次身份有歧义时保留分支并报告；是否已合入必须基于下一步更新后的 main 判断，不因本地 main 尚旧而提前判定未合入，也不能仅凭提交日期旧就重建。
3. 确认为新一轮后，依次执行以下命令；每一步成功才执行下一步，任一步失败立即停止。拉取失败、主分支分叉或 main 被其他 worktree 占用时报告原因，不自动 merge/rebase，不回退到旧 main 继续同步。

```bash
git -C "$sync_repo" switch main
git -C "$sync_repo" pull --ff-only origin main
```

4. 重新读取拉取后的仓库规则和 manifest，按 [upstream.md](upstream.md) 使用 `query_official.py --url "$sync_official_url" --output-dir "$sync_work/official-query"` 查询并冻结目标 U。只有查询退出 0 且结果 passed 后才能使用 `target_commit`；默认 3 次、45 秒/次及 2/5 秒退避只用于明确的瞬时查询失败，认证/证书/解析/未知错误立即停止，耗尽也停止。准备记录引用查询 result/report 与逐次日志，重跑换新目录；显式 SHA、离线和恢复不调用查询。再只读预检本地 B/U commit、快照对象和祖先关系。对象齐全且祖先校验通过时直接复用，不因浅仓库或旧工作区 HEAD 而 clone/fetch。确有对象或所需历史缺口时才在管理缓存补齐并重验，没有本地仓库时自动 clone；来源不明、获取失败或重验仍不满足要求时停止，不套用查询重试。明确版本、离线及恢复模式遵循各自规则。U=B 时记录“无上游更新”并结束，不归档旧分支、不创建同步分支、不编译或评测。
5. 有上游增量且本地同名分支存在时，按下表分类。归档前必须同时确认：旧轮次已有完成证据、旧 HEAD 被刚更新的 main 包含、无未完成关联轮次，且没有任何 worktree 占用它。完成证据可来自有效 finalization/交付回执，或旧分支提交内相互一致的正式 manifest 与完成日志；不能只看历史“待提交”字样。祖先关系用 `git merge-base --is-ancestor auto-upstream-sync main` 核实，非零时区分“不包含”和命令错误；squash/rebase 导致无法证明包含时不自行推断。

| 旧分支状态 | 动作 |
| --- | --- |
| 已完成、已被更新后的 main 包含、无占用及未完成轮次 | 自动重命名为归档分支，保留提交与证据，继续创建新分支 |
| 未完成且分支、冻结 L 和运行记录一致 | 恢复原轮次，保持 B/U/L；不执行新一轮准备 |
| 未合入、被占用、无法证明完成或证据矛盾 | 保留现场并报告所缺证据，不 reset、强删或覆盖 |

只有上述归档条件全部成立后才执行下面的重命名。`sync_archive` 使用 `archive/auto-upstream-sync/<UTC时间>-<旧完整SHA>`；先核实该 ref 不存在，重名时选择新的唯一归档名，不覆盖已有归档。不要用 `branch -M`、`switch -C` 或删除远端分支。

```bash
git -C "$sync_repo" branch -m auto-upstream-sync "$sync_archive"
```

在准备记录中保存旧 HEAD、归档名、完成依据、祖先检查、worktree 检查及 main 拉取结果。没有旧分支时跳过归档；归档失败立即停止。

6. 从更新后的 main 创建本轮固定名分支，并记录完整 L：

```bash
git -C "$sync_repo" switch -c auto-upstream-sync
git -C "$sync_repo" rev-parse HEAD
```

将最后输出的完整 SHA 赋给 `sync_internal`，再次确认当前分支为 `auto-upstream-sync`、HEAD 与更新后的 main 一致且整个工作区干净。记录分支名、B/U/L、上游来源及准备结果，不修改脚本生成的冻结文件。之后才执行 baseline 和 plan；所有候选仍在 detached worktree 中组装，但必须基于此 L。

**执行下面的 plan 之前**，按 [model-regression.md](model-regression.md) 搜索小模型与数据，在独立 L worktree 完成编译、两组冒烟、Q8_0_64 量化、两组 PPL 及各自的参考 logits（不做基线自身 KL）；任何失败或资源缺失均停止。基线证据放源码外的单独目录，不能预先占用 plan 要求的新 run-dir。记录基线目录及摘要供本轮恢复与最终验证引用。

```bash
python3 "$sync_driver" plan \
  --upstream-repo "$sync_upstream" --internal-repo "$sync_repo" \
  --manifest "$sync_repo/llama.cpp/docs/reex/official-merge-log/official-baseline.json" \
  --target "$sync_target" --internal-ref "$sync_internal" --run-dir "$sync_run"

python3 "$sync_driver" trial --run-dir "$sync_run" --output-name trial
python3 "$sync_driver" resolutions --run-dir "$sync_run" --trial-name trial --bundle resolutions
```

基线通过后再执行 plan 与 trial 了解范围并完成阶段审核。工具不会筛掉已提交的生成物，因此结合政策单独审核此类路径，不用路径关键词直接删除。

`apply` 仅用于需要机械候选的任务；后续 assemble 已包含机械更新，无需先 apply。原 `run/candidate` 与 `run/bundle/candidate` 是不同候选，所有编辑、验证和报告应明确指向所选 bundle。

## 准备与登记修订

从相关 trial 编号目录的 `base`、`internal`、`official` 和 `conflicted` 出发，参考上游实现与调用者写完整结果，例如保存在 `$sync_run/edits/src/llama-graph.cpp`。同一 edit 文件可以反复修改，再登记；不要把 sources 下的哈希文件当工作副本。

```bash
python3 "$sync_driver" resolve --run-dir "$sync_run" --bundle resolutions \
  --path src/llama-graph.cpp --action file \
  --source "$sync_run/edits/src/llama-graph.cpp" --mode 100644 \
  --reason '填写新版调用关系与 REEX 行为如何共同保留的实际依据'

python3 "$sync_driver" adapt --run-dir "$sync_run" --bundle resolutions \
  --path src/reex/helper.cpp --action file \
  --source "$sync_run/edits/src/reex/helper.cpp" --mode 100644 \
  --reason '填写此辅助文件为何必须随接缝修改'
```

上例文件名只演示参数；只登记本轮实际需要的文件。默认 100644，不要把原 100755 脚本的可执行位意外丢掉。二进制或非 UTF-8 冲突不是普通文本合并，应先确定格式和实际修改意图。

删除用 `--action delete --reason ...`；保留内部现状用 resolve 的 `--action keep`。adapt 的 `drop` 移除一项额外适配并恢复机械计划结果，不等价于删除源码。

每次准备组装前检查 decisions 中的全部 pending、已导入 text_clean 和 adaptations，审核影响到的内部功能。文件级局部通过不是最终功能验证。

## 组装、验证、修订

```bash
python3 "$sync_driver" assemble --run-dir "$sync_run" --bundle resolutions
python3 "$sync_driver" validate --run-dir "$sync_run" --bundle resolutions \
  --config "$sync_profile" --output-name validation-1
```

`sync_profile` 必须是本轮实际检查配置，不默认把示例当正式门禁。validate 的候选为 `resolutions/candidate`；其 `{subtree}` 是该候选里的 llama.cpp，不能把 `{candidate}` 当成 llama.cpp 根。构建结果放 `{output}`，避免工具检测到候选新增缓存或构建文件。

本流程 profile 应落实 [小模型回归](model-regression.md) 的候选构建、重新量化、两组冒烟/PPL/KL，以及两次 compare_sync_metrics.py 数值检查；原始和 Q8_0_64 均为 required。将成功基线、模型/数据、两份对应模型的基线 logits 与比较器哈希绑定到 inputs。阈值为 PPL 增幅 ≤ 1%、候选对对应基线的 KL ≤ 0.001；KL 只在同步后计算，不减去基线自身 KL，不再默认要求历史全部量化类型。

修订流程：

```bash
python3 "$sync_driver" revise --run-dir "$sync_run" --bundle resolutions \
  --new-bundle resolutions-v2 --reason '填写失败证据、诊断和本次修订目的'
# 对新 bundle 运行 resolve/adapt；沿用已保存的其他决定。
python3 "$sync_driver" assemble --run-dir "$sync_run" --bundle resolutions-v2
python3 "$sync_driver" validate --run-dir "$sync_run" --bundle resolutions-v2 \
  --config "$sync_profile" --output-name validation-1
```

组装中断可对原冻结包重复 assemble，内容校验通过才继续。若候选被修改，先保存这些有价值的改动至编辑暂存区并调查原因；用 revise + 登记修订重新生成，不 reset 来丢失工作，也不修改 execution 摘要。

## 恢复时读什么

恢复时先运行只读 `status` 区分冻结 L、当前 HEAD 和已交付/收尾状态；有本轮交付回执时按 lifecycle 核对并继续收尾，不重复应用或重跑分支准备。尚未交付时，检查内部工作区干净、无未结束 Git 操作。核实原 plan 的内部 SHA、仓库路径和分支记录；`auto-upstream-sync` 必须存在且仍指向 L，才能切换到它并继续。分支缺失、已前进或运行记录不匹配时停止说明差异，不强行回退，也不把旧候选应用到新基线上。不要重新切回 main 拉取、归档未完成轮次、重建分支或改变冻结的 B/U/L。官方对象库缺失时按 [upstream.md](upstream.md) 只补齐冻结 B/U，保留原路径与摘要绑定，不手改 plan/run.json。旧流程遗留、没有分支记录的运行需先明确迁移安排，不能静默认作新流程。

`status` 本身会读取并核验冻结的官方对象。若首次调用因原官方对象库或 B/U 对象缺失而失败，先只读原 plan、run.json 和准备记录，核对原路径、来源及完整 B/U；仅按 upstream.md 恢复该路径的同一冻结对象，然后重新运行 `status`。在它成功且绑定核验通过之前，不恢复 assemble/validate/交付操作。其他 status 错误不得用重新 clone 或改记录绕过。

这里检查的是内部开发工作区；候选中由工具登记的预期修改由 assemble/validate 校验，不要求候选 `git status` 为空。若上一轮已向同步分支交付待提交改动，先用交付回执核对；符合本轮候选及显式审核文档的改动继续 finalize。无回执或意外改动交人处理，不自动清掉以便重跑。

先核实已有成功基线与本轮 L、输入哈希、配置、硬件环境匹配；基线缺失或不匹配时先补跑相同 L 的完整基线并通过，不能从旧 plan 推断已完成编译运行检查。

| 现场 | 动作 |
| --- | --- |
| 只有 plan | 核实三个 SHA 和范围，继续 trial |
| trial running/failed | 读错误和已保存项；修复原因后用新的 output-name，不覆盖证据 |
| trial complete | 查看逐文件状态与证据，创建或继续已有方案包 |
| decisions 有 pending | 继续迁移并登记，不批量 keep |
| execution 已存在 | 包已冻结；原方案重试用 assemble，修改方案用 revise |
| candidate_complete_unvalidated | 配置并执行验证，不能声明同步成功 |
| validation failed/incomplete | 查逐项原因；环境问题修复或源码方案修订，不降级 required |
| validation passed | 核查完整门禁覆盖、内容绑定和接纳授权，仍不能仅凭状态自动推进基线 |

## 交付同步分支并等待人工合入

使用 [lifecycle.md](lifecycle.md) 的 `accept` → `deliver` → 文档审核 → `finalize` → `status` 完成下述检查和收尾，不再每轮临时编写交付脚本。原始失败结果与限定例外接纳分开记录。

仅盘点/试合并不向分支写入候选。完整同步须完成所需门禁、核实最终 bundle 的 candidate、decisions、execution 和验证配置绑定后，再交付；缺模型、缺 GPU 或仍需人工判断的质量项不能报成完整成功。

交付前重新确认当前为 `auto-upstream-sync`、HEAD 等于 L、整个内部工作区干净且无未结束 Git 操作；发生漂移则停止，保留候选供审核。使用最终 bundle 的 `candidate.patch`，不是机械阶段的同名补丁。先用 `git apply --check --index` 检查，再用 `git apply --index` 应用到内部仓库；禁止使用 `--3way`、`--reject` 或强制覆盖来绕过与 L 的一致性要求。无差异候选直接核对文件树，不向 git apply 传空补丁。

核对交付后的完整文件树与已验证候选逐文件内容及模式一致，包括新增、删除、二进制和符号链接；可用独立临时 index 比较 Git tree，不在候选中暂存或提交来改变验证现场。不一致就报告交付未完成，不沿用 passed；不得自动清理现场。交付本身会产生预期的暂存改动，不把本轮产物误认为启动时应由人清理的脏目录。

报告候选证据、分支名、是否已提交和所需人工步骤。没有明确提交授权时不 commit；提示先审核确认并提交 `auto-upstream-sync` 上的改动，再由人手动合并到 `main`。不要替人执行最终 merge 或 push。若审核期间 main 已前进，应重新整合并验证，不能把旧验证当作最终合入结果的证明。验证与接纳完成后，在最终同步提交中配套更新 baseline manifest 的 accepted_upstream/source_log、本期日志与精度表、日志索引、OUR_CHANGES；文档描述完成后的源码和结论，不保留“待合入后补更新”的项目。这不表示已经执行 Git commit 或 merge，实际 Git 状态仅在交付消息和外部运行记录中说明。

若仅收尾文档、manifest 或 skill 说明在已验证交付后修改，逐项记录这些差异和最终树摘要，保留原始候选/验证证据；确认运行源码未变后不必重跑模型测试。若修改运行源码，则必须重新验证。用户授权的质量例外另记范围、依据、候选及结果摘要，不篡改自动验证状态。

## 门禁记录与当前工具限制

同步前 L 的成功基线和候选复跑必须按 [model-regression.md](model-regression.md) 执行，报告原始模型与唯一量化项 Q8_0_64 的前后结果。只打印数值而始终退出 0 的评测命令不构成数值门禁，必须接入比较器。模型/数据不足、后端不可用或基线失败时停止源码同步，报告并请人工补资源或处理；不要跳过运行检查继续迁移。

用户另行要求官方目标对照或完整 REEX 矩阵时，扩展独立构建与 profile，并报告附加覆盖；不能把默认小模型回归描述为完整产品放行。

当前自动化仍不支持文件/目录形态迁移、gitlink、子目录外的适配，以及未经审核/授权的自动接纳。报告具体缺口；用户仅要求同步时，不隐式扩展为 Git 历史改造或调度系统建设。
