# 官方 merge 日志

每一期只记录**那一次**官方快照合入：冻结版本、三方分类、接缝处理、验证结论。

当前树相对官方的差异清单不写在这里，见 [OUR_CHANGES.md](../OUR_CHANGES.md)。怎么再合一次见 [sync.md](../sync.md)。

当前没有独立官方 Git 历史，合入方式是三方快照，不是 `git merge upstream/main`。

[official-baseline.json](official-baseline.json) 保存最近一次正式接纳的官方 SHA，供下一轮三方同步读取；各期 Markdown 记录具体合入过程与验证结论。JSON 的 `source_log` 相对该 JSON 所在目录解析。只有正式接纳后才更新此基线，生成计划、候选或验证报告不会推进它。

## 已记录

| 期次 | 目标官方 | 内部基线 | 旧官方参照 | 状态 |
|------|----------|----------|------------|------|
| [20260816-ece963f](20260816-ece963f.md) | `ece963f` | `rx-lm-quant@1b1ed20` (`tmp-merge`) | `e583f3b` | 已覆盖到 `tmp-merge` 的 `llama.cpp`；尚未提交 |

同一期的精度表：[20260816-ece963f-quality-compare.md](20260816-ece963f-quality-compare.md)。

## 新开一期

1. 冻结旧官方 / 目标官方 / 内部 SHA。
2. 复制上一期 markdown，改名为 `YYYYMMDD-<官方短 SHA>.md`。
3. 用 `scripts/reex/skills/reex-upstream-sync/scripts/sync_official_snapshot.py` 填分类计数和强制手工决策。
4. 精度数字单独放 `YYYYMMDD-<sha>-quality-compare.md`，不要写进日志正文当唯一出处。
5. 正式接纳后更新本表、[official-baseline.json](official-baseline.json)，并改 [OUR_CHANGES.md](../OUR_CHANGES.md) 里过时的基线与类型号。

合入工作区（三方清单、构建日志、GGUF）放在仓库外。命令中的源码路径相对 `llama.cpp` 仓库根；Markdown 链接和 manifest 的 `source_log` 相对各自文件所在目录。
