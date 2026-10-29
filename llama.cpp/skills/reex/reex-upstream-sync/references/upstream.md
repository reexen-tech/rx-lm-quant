# 官方源码与目标准备

实际开始新一轮时，在内部 main 拉取成功、重新读取正式 manifest 后执行本节；只查看报告或维护 skill 不触发网络、clone 或分支准备。恢复已有轮次只使用末节的冻结对象恢复规则。这里的 Git 获取由 skill 编排，`sync_official.py` 本身仍不 clone/fetch。

## 来源与发现

优先使用用户指定的官方 URL、仓库路径和目标。未指定 URL 时，官方来源固定为 `https://github.com/ggml-org/llama.cpp.git`；用户指定镜像或 fork 时明确记录其来源，不把它描述成已经核实的官方远端。检查用户指定路径、内部仓库相邻的 `llama.cpp-official` 和已记录的官方缓存，不扫描整个服务器。

已有目录须验证 Git 根、remote URL 和 SHA-1 对象格式，目录名不构成来源证据。用户给定路径无权限、存在但不是预期仓库、同名路径被其他内容占用时，报告具体问题，不覆盖，也不当成“未找到”静默换源。已有官方开发工作区保持只读，不执行 pull、checkout、fetch 或修改 remote；它可以提供已有冻结对象或作为只读 clone 种子。

未找到可用官方仓库时，自动从已确定的来源 clone 到源码外的独立缓存，不要求用户先手工下载。缓存可位于本轮外部工作目录的 `official-source/`；必须与内部仓库、已有官方工作区、模型输出和 plan 的新 run-dir 分离。不使用 bare 仓库：当前驱动通过 `rev-parse --show-toplevel` 定位工作树。普通 `--no-checkout` clone 满足要求，并避免不必要的源码检出。

## 取得对象

先核实目标路径不存在，再执行新缓存初始化；不覆盖已有路径，不复用失败 clone 留下的半成品。下面的变量必须已赋为实际来源和绝对路径，且各步成功后才继续：

```bash
git clone --no-checkout -- "$sync_official_url" "$sync_cache"
git -C "$sync_cache" rev-parse --show-toplevel
git -C "$sync_cache" remote get-url origin
git -C "$sync_cache" rev-parse --is-shallow-repository
```

默认完整 clone，不使用 `--depth 1`、`--single-branch` 或对象过滤。若为节省传输从已核实的本地仓库创建种子缓存，使用普通 clone 的 `--no-checkout --no-hardlinks`，并仅在新缓存中将 origin 设置为已确定的远端来源。复用 skill 管理的缓存前先验证来源、非 bare/非浅仓库及工作区状态；不得将来源不匹配的已有缓存改指另一仓库。需要补历史时只在管理的缓存中 fetch/unshallow，不修改官方开发工作区。

网络、认证、磁盘不足或 clone/fetch 失败时保存日志并停止，不回退到未经核实的旧 HEAD。权限不足与路径冲突单独报告；明确离线使用官方源码时不尝试上游查询、clone/fetch。这不自动豁免新一轮对内部 main 的 `pull --ff-only`；若整个环境离线导致该拉取无法完成，则只能查看报告或恢复已有冻结轮次，不能从旧 main 启动新一轮。

## 目标选择与冻结

| 请求 | U 的来源 |
| --- | --- |
| 新一轮，未指定目标 | 官方远端默认分支在本次查询时的完整提交 SHA |
| 指定分支或 tag | 从指定来源解析该远端 ref，冻结其指向的提交 SHA |
| 指定完整 SHA | 使用该提交；本地缺对象时从指定来源获取，不换成最新 |
| 明确离线，未指定目标 | 使用已核实本地官方 HEAD，明确标注“离线本地版本，未核实远端最新” |
| 恢复已有轮次 | 原 plan 中冻结的 U，不重新解析移动的 ref |

默认模式查询远端符号 HEAD，取得实际默认分支与查询时的 SHA，不假定分支叫 main/master，也不根据提交日期判断是否最新：

```bash
git ls-remote --symref "$sync_official_url" HEAD
```

解析 Git 的制表符字段，核对符号 ref 与对应 SHA。指定分支/tag 时查询其精确完整 ref；annotated tag 使用解引用后的 commit。远端 HEAD 无法解析、同名 branch/tag 存在歧义或返回为空时报告，不猜目标。将已查询的完整 commit SHA 赋给 `sync_target`，随后在已核实来源的管理缓存获取**该 SHA**，避免查询与 fetch 之间分支前进而悄悄改变目标：

```bash
git -C "$sync_cache" fetch --no-tags origin "$sync_target"
git -C "$sync_cache" rev-parse --verify --end-of-options "$sync_target^{commit}"
```

若服务端不允许按 SHA 获取，可 fetch 已查询的精确 ref，再核对取得的提交是否等于查询 SHA；不一致时保留记录，重新查询并获取一次，仍失败则停止，不静默选择另一提交。冻结表示查询时的远端版本，不承诺整个评测结束时远端仍未前进。

从更新后的 manifest 取得完整 B，确认 B/U 的 commit、tree 和比较所需 blob 可读，并校验祖先关系：

```bash
git -C "$sync_upstream" rev-parse --verify --end-of-options "$sync_base^{commit}"
git -C "$sync_upstream" rev-parse --verify --end-of-options "$sync_target^{commit}"
git -C "$sync_upstream" merge-base --is-ancestor "$sync_base" "$sync_target"
```

`sync_upstream` 指向本轮实际使用的非 bare 对象仓库；获取后通常就是 `sync_cache`，不再指向未刷新的本地官方工作区。缺 B 时在管理缓存中取得该提交及其历史；不能以更近的共同祖先替代。浅历史不足不等于真实分叉，先补足历史再判断；完整历史下 U 不是 B 的后代则停止普通增量同步，不降级或猜基线。

B=U 时记录“无上游更新”并结束，不归档旧同步分支、不创建新分支、不运行 baseline/plan/trial 或模型评测；这只说明目标已接纳，不表示当前内部源码重新通过了质量门禁。有增量才继续 workflow 的旧分支分类、创建分支、冻结 L 和同步前基线。

在源码外的准备记录中保存来源 URL、模式、目标完整 ref、查询时间（含时区）、B/U SHA、实际对象仓库路径、clone/fetch 及祖先校验结果。URL 不记录凭据。运行目录创建后仅引用这些准备证据，不手改工具生成的冻结输入。

## 恢复冻结对象

已有轮次沿用原 B/U/L 和驱动版本，即使远端已有新提交也不重选 U、不重新 plan。官方对象仓库丢失时，可从原记录的来源重新 clone 并取得同一 B/U，核实对象与历史后恢复原对象库路径；新目录必须原先不存在，不能覆盖其他内容。仅对象缺失时也只补齐冻结对象。

恢复入口先尝试只读 `status`。若它因原官方仓库或冻结对象缺失而无法校验，允许先只读原 plan/run.json/准备证据，补齐原路径的 B/U，再重跑 `status`；这不是开始新一轮，也不能改用远端最新 U。没有完整来源和冻结记录时不猜测恢复输入。

原路径被占用、来源已不可用、无法取得相同对象或运行绑定无法核实时报告并停止，不篡改 run.json/plan/摘要来改用新路径或新提交。离线恢复缺对象时报告缺失的具体 SHA，等待资源恢复。
