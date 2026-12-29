# 官方 merge 日志

每一期只记录**那一次**官方快照合入：冻结版本、三方分类、接缝处理、验证结论。

当前树相对官方的差异清单不写在这里，见 [OUR_CHANGES.md](../OUR_CHANGES.md)。怎么再合一次见 [sync.md](../sync.md)。

当前没有独立官方 Git 历史，合入方式是三方快照，不是 `git merge upstream/main`。

[official-baseline.json](official-baseline.json) 保存最近一次正式接纳的官方 SHA，供下一轮三方同步读取；各期 Markdown 记录具体合入过程与验证结论。JSON 的 `source_log` 相对该 JSON 所在目录解析。同步验证与接纳完成后，在同一次同步提交中更新此基线、日志及配套说明；生成计划、未验证候选不会推进它，不把文档收尾留到合入 `main` 之后。

## 已记录

| 期次 | 目标官方 | 内部基线 | 旧官方参照 | 状态 |
|------|----------|----------|------------|------|
| [20261228-7635c1f](20261228-7635c1f.md) | `7635c1f` | `rx-lm-quant@9e14d8a` (`auto-upstream-sync`) | `7df8b87` | 已完成并接纳，18 项必测检查全部通过，无例外 |
| [20261029-7df8b87](20261029-7df8b87.md) | `7df8b87` | `rx-lm-quant@a8ad29a` (`auto-upstream-sync`) | `5e1d740` | 已完成并接纳；19 项门禁全部通过，12 个侧车测试通过，无例外 |
| [20261009-5e1d740](20261009-5e1d740.md) | `5e1d740` | `rx-lm-quant@5094db7` (`auto-upstream-sync`) | `e13469a` | 已完成并接纳；18 项门禁全部通过，无例外 |
| [20260916-e13469a](20260916-e13469a.md) | `e13469a` | `rx-lm-quant@a1229ff` (`auto-upstream-sync`) | `ece963f` | 已完成并接纳；GDN KL 本次例外放行 |
| [20260816-ece963f](20260816-ece963f.md) | `ece963f` | `rx-lm-quant@1b1ed20` (`tmp-merge`) | `e583f3b` | 已接纳（上一轮官方基线） |

[本期精度表](20261228-7635c1f-quality-compare.md) 与 [上一期精度表](20261029-7df8b87-quality-compare.md)。20260916 的限定 KL 例外仅适用于当期，不影响后续默认门限。

## 新开一期

1. 冻结旧官方 / 目标官方 / 内部 SHA。
2. 复制上一期 markdown，改名为 `YYYYMMDD-<官方短 SHA>.md`。
3. 当前 skill 流程从 `sync_official.py` 生成的 `plan.json`、trial、最终 bundle 的 decisions/execution 与 validation 报告摘录分类、迁移和验证结论；原目录快照入口仅用于历史流程，不代替最终验证证据。
4. 精度数字单独放 `YYYYMMDD-<sha>-quality-compare.md`，不要写进日志正文当唯一出处。
5. 验证与接纳完成后，在本次同步提交中更新本表、[official-baseline.json](official-baseline.json) 和 [OUR_CHANGES.md](../OUR_CHANGES.md) 的基线、接缝及类型号；完成记录不保留合入后再更新的待办。

合入工作区（三方清单、构建日志、GGUF）放在仓库外。命令中的源码路径相对 `llama.cpp` 仓库根；Markdown 链接和 manifest 的 `source_log` 相对各自文件所在目录。
