# 官方源码与目标准备

实际开始新一轮时，在内部 main 拉取成功、重新读取正式 manifest 后执行本节；只查看报告或维护 skill 不触发网络、clone 或分支准备。恢复已有轮次只使用末节的冻结对象恢复规则。这里的 Git 获取由 skill 编排，`sync_official.py` 本身仍不 clone/fetch。

## 来源与发现

优先使用用户指定的官方 URL、仓库路径和目标。未指定 URL 时，官方来源固定为 `https://github.com/ggml-org/llama.cpp.git`；用户指定镜像或 fork 时明确记录其来源，不把它描述成已经核实的官方远端。检查用户指定路径、内部仓库相邻的 `llama.cpp-official` 和已记录的官方缓存，不扫描整个服务器。

已有目录须验证 Git 根、remote URL、SHA-1 对象格式和非 bare 形态，目录名不构成来源证据。用户给定路径无权限、存在但不是预期仓库、同名路径被其他内容占用时，报告具体问题，不覆盖，也不当成“未找到”静默换源。已有官方开发工作区保持只读，不执行 pull、checkout、fetch 或修改 remote；它可以直接提供所需对象，无需更新工作区 HEAD。

先确定 B/U，再按下文检查本地对象，最后才决定是否获取。**浅仓库不等于缺对象，查询最新也不等于必须下载。** 已有开发工作区和管理缓存都按本轮所需对象与祖先证据判断可用性，不以 shallow=true、目录 HEAD 较旧或缺少本次 fetch 记录直接判定不可用。

## 目标选择与冻结

| 请求 | U 的来源 |
| --- | --- |
| 新一轮，未指定目标 | 官方远端默认分支在本次查询时的完整提交 SHA |
| 指定分支或 tag | 从指定来源解析该远端 ref，冻结其指向的提交 SHA |
| 指定完整 SHA | 使用该提交；本地缺对象时从指定来源获取，不换成最新 |
| 明确离线，未指定目标 | 使用已核实本地官方 HEAD，明确标注“离线本地版本，未核实远端最新” |
| 恢复已有轮次 | 原 plan 中冻结的 U，不重新解析移动的 ref |

新一轮在线查询统一使用 skill 自带的 `scripts/query_official.py`，仅运行只读 `git ls-remote`，不 clone/fetch/pull，不修改全局 Git 配置或切换来源。联网前用 `--get-url` 检查 Git 实际使用的 URL，记录 `effective_source_url`；配置隐式改写来源时停止，由调用者通过 `--url` 明确指定实际来源。默认查询远端符号 HEAD，取得实际默认分支与查询时的 SHA，不假定分支叫 main/master，也不根据提交日期判断是否最新。`sync_work` 是源码外的准备目录，`official-query/` 必须尚不存在，不能占用 plan 要求的新 run-dir：

```bash
if python3 "$sync_skill_dir/scripts/query_official.py" \
  --url "$sync_official_url" --output-dir "$sync_work/official-query"; then
  sync_target=$(python3 -c \
    'import json, sys; r = json.load(open(sys.argv[1], encoding="utf-8")); print(r["target_commit"] if r["status"] == "passed" else sys.exit(2))' \
    "$sync_work/official-query/result.json") || exit 1
else
  exit 1
fi
```

指定分支/tag 时在查询命令增加精确完整 `--ref refs/heads/<分支>` 或 `--ref refs/tags/<标签>`；默认等同于 `--ref HEAD`，不传歧义的简写名称。脚本解析 Git 的制表符字段并核对符号 ref 与对应 SHA，annotated tag 使用 `^{}` 解引用后的对象，之后仍须本地预检其确为 commit。远端 HEAD 无法解析、ref 不合法、输出冲突或为空时报告并停止，不猜目标，也不以本地对象齐全为由跳过在线最新查询。显式完整 SHA、离线模式和恢复已有轮次不调用查询脚本。

查询默认最多尝试 3 次，每次超时 45 秒，前两次失败后分别等待 2 秒、5 秒。仅 TLS 意外中断、连接重置、超时、明确的临时 DNS 错误及 HTTP 408/429/502/503/504 可重试；认证失败、证书校验失败、来源或 ref 解析错误和其他未知失败立即停止，不能只凭 Git 退出码 128 重试。瞬时错误重试成功后自动继续，耗尽后保存失败并停止；不回退旧快照、不关闭证书校验、不改变来源。这一有限重试只适用于只读查询，不自动重试后续 pull/clone/fetch，也不替代模型验证的诊断与修订规则。

脚本只在查询成功时退出 0；必须先检查退出码及 `result.json` 的 `status=passed`，再读取 `target_commit`。输出为 schema_version=1 的 `result.json`、人可读 `report.md` 和每次尝试的 stdout/stderr 日志，记录来源 `source_url`、请求 `requested_ref`、完整 `target_ref`、冻结 `target_commit`、成功尝试 `successful_attempt`、逐次时间/耗时/退出码/分类及退避。输出目录必须新建；失败后重新调用使用新的目录，保留原失败证据，URL 不含凭据。

将成功查询的完整 commit SHA 赋给 `sync_target`，接着做本地预检；仅缺对象时才获取**该 SHA**，不因远端分支随后前进而改变目标。冻结表示成功查询时的远端版本，不承诺整个评测结束时远端仍未前进。

## 本地对象预检

从更新后的 manifest 取得完整 B，将已核实的本地官方工作区或缓存赋给 `sync_upstream`。先检查 B/U commit、两份快照的全部 tree/blob 和祖先关系；禁用隐式 lazy fetch，避免只读预检向已有官方工作区写对象。逐条检查命令结果，不以最后一条的成功掩盖前面失败：

```bash
GIT_NO_LAZY_FETCH=1 git -C "$sync_upstream" rev-parse --verify --end-of-options "$sync_base^{commit}"
GIT_NO_LAZY_FETCH=1 git -C "$sync_upstream" rev-parse --verify --end-of-options "$sync_target^{commit}"
GIT_NO_LAZY_FETCH=1 git -C "$sync_upstream" rev-list --objects --missing=error \
  "$sync_base^{tree}" "$sync_target^{tree}" -- >/dev/null
GIT_NO_LAZY_FETCH=1 git -C "$sync_upstream" merge-base --is-ancestor "$sync_base" "$sync_target"
```

前两条必须解析到预期的 B/U，第三条退出 0 才表示快照对象无缺失；仅查到两个 commit 不足以证明快照完整。缺对象时可用 `--missing=print` 辅助列出缺失 SHA，但该模式可能退出 0，不能只看退出码判为完整。祖先命令单独按下表处理：

| 本地检查结果 | 动作 |
| --- | --- |
| B/U 和快照完整，祖先退出 0 | 直接使用该本地仓库作为 `sync_upstream`，不 clone/fetch/deepen/unshallow；即使它是浅仓库也如此 |
| 缺 commit/tree/blob，或浅历史下祖先退出 1 | 记录具体缺口，在管理缓存补齐后重验；浅历史下退出 1 只表示尚未证明祖先关系，不能据此声称真实分叉 |
| 完整历史下祖先退出 1 | U 不是 B 的后代，停止普通增量同步，不换基线 |
| 命令错误、权限或仓库损坏 | 先诊断具体错误并报告，不能当成“仓库不存在”而另行 clone 绕过 |

祖先退出 0 已经是本轮需要的关系证据，不要求补齐与 B/U 无关的更早历史。`sync_upstream` 指向实际提供所需对象的非 bare 仓库，可以是已有官方工作区或管理缓存；不需要 checkout U 或刷新其 HEAD。若另有已记录且来源相符的本地仓库能提供缺失对象，先预检它，再决定是否网络获取。

B=U 时记录“无上游更新”并结束，不归档旧同步分支、不创建新分支、不运行 baseline/plan/trial 或模型评测；这只说明目标已接纳，不表示当前内部源码重新通过了质量门禁。有增量才继续 workflow 的旧分支分类、创建分支、冻结 L 和同步前基线。

## 按缺口取得对象

**仅当本地预检确认对象或所需历史不足，或没有本地仓库时，才进入本节。** 已有官方开发工作区仍保持只读；优先复用来源相符的 skill 管理缓存，核实其非 bare 形态和工作区状态（`--no-checkout` 缓存尚未检出属于预期状态）。浅缓存也先按 B/U 预检，不强制 unshallow 或另建。不得将来源不匹配的已有缓存改指另一仓库。

需要新缓存时，先核实路径不存在，不覆盖已有内容，也不复用失败 clone 的半成品。缓存可位于本轮外部工作目录的 `official-source/`，须与内部仓库、已有官方工作区、模型输出和 plan 的新 run-dir 分离；不使用 bare 仓库，当前驱动通过 `rev-parse --show-toplevel` 定位工作树。

已有核实来源的本地仓库时，可用普通 clone 的 `--no-checkout --no-hardlinks` 创建种子缓存，并仅在新缓存中将 origin 设置为已确定的远端来源。否则自动从该来源完整 clone，不要求用户先手工下载：

```bash
git clone --no-checkout -- "$sync_official_url" "$sync_cache"
git -C "$sync_cache" rev-parse --show-toplevel
git -C "$sync_cache" remote get-url origin
git -C "$sync_cache" rev-parse --is-shallow-repository
```

新建远端缓存默认完整 clone，不使用 `--depth 1`、`--single-branch` 或对象过滤。实际获取前再次确认缺口：缺 U 时才执行下列 fetch，缺 B 时取得原 B，历史不足时仅在管理缓存 deepen/unshallow；不能以更近的共同祖先替代 B。每次获取后重跑本地预检，满足本轮证据要求即停止补取：

```bash
git -C "$sync_cache" fetch --no-tags origin "$sync_target"
git -C "$sync_cache" rev-parse --verify --end-of-options "$sync_target^{commit}"
```

若服务端不允许按 SHA 获取，可 fetch 已查询的精确 ref，再核对缓存中能否解析原冻结 U；ref 已前进时也必须保留原 U，不重新查询或改选新提交。仍无法取得原 U 时保留记录并停止；取得后重验原 B/U 的对象完整性与祖先关系，通过预检的实际仓库才可作为 `sync_upstream`。

网络、认证、磁盘不足或 clone/fetch 失败时保存日志并停止，不回退到未经核实的旧 HEAD。权限不足与路径冲突单独报告；明确离线使用官方源码时不尝试上游查询、clone/fetch。这不自动豁免新一轮对内部 main 的 `pull --ff-only`；若整个环境离线导致该拉取无法完成，则只能查看报告或恢复已有冻结轮次，不能从旧 main 启动新一轮。

在源码外的准备记录中保存来源 URL、模式、目标完整 ref、查询时间（含时区）、查询 result/report 及逐次日志路径、B/U SHA、实际对象仓库路径、本地对象检查与祖先校验结果。对象齐全时明确记录“复用本地，clone/fetch 跳过”；需要获取时记录缺失项、clone/fetch 及重验结果。URL 不记录凭据。运行目录创建后仅引用这些准备证据，不手改工具生成的冻结输入。

## 恢复冻结对象

已有轮次沿用原 B/U/L 和驱动版本，即使远端已有新提交也不重选 U、不重新 plan。官方对象仓库丢失时，可从原记录的来源重新 clone 并取得同一 B/U，核实对象与历史后恢复原对象库路径；新目录必须原先不存在，不能覆盖其他内容。仅对象缺失时也只补齐冻结对象。

恢复入口先尝试只读 `status`。若它因原官方仓库或冻结对象缺失而无法校验，允许先只读原 plan/run.json/准备证据，补齐原路径的 B/U，再重跑 `status`；这不是开始新一轮，也不能改用远端最新 U。没有完整来源和冻结记录时不猜测恢复输入。

原路径被占用、来源已不可用、无法取得相同对象或运行绑定无法核实时报告并停止，不篡改 run.json/plan/摘要来改用新路径或新提交。离线恢复缺对象时报告缺失的具体 SHA，等待资源恢复。
