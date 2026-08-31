# 与官方 llama.cpp 同步

更新日期：2026-08-18。改本文时改这一行。

只讲**怎么把官方代码合进来**。当前树相对官方多了什么见 [OUR_CHANGES.md](OUR_CHANGES.md)；某一次合入发生了什么见 [official-merge-log/](official-merge-log/README.md)。已审核政策见 [MERGE_CONSTRAINTS.md](MERGE_CONSTRAINTS.md)；产品门禁评测见 [MERGE_QUALITY.md](MERGE_QUALITY.md)。下次合入时 `@` 这几份即可，没有自动触发的 skill。

当前 `rx-lm-quant/llama.cpp` 没有独立官方 Git 历史，**不能** `git merge upstream/main`。必须用三方快照。

## 当前做法：三方快照

1. 冻结旧官方 SHA、目标官方 SHA、`rx-lm-quant` SHA。
2. 用 `scripts/reex/sync_official_snapshot.py` 生成全量 JSON 和 copy/replace/delete 清单（清单不入库）。
3. 在独立候选目录做机械同步；双方都改的文件以目标官方为底稿，再移植 REEX 增量（`=== REEX BEGIN/END ===` 或 `reex/`）。
4. 审核内部独有文件；构建产物、日志、GGUF 不进源码树。
5. 扫冲突标记、旧类型编号、无 REEX 标记的内部 diff。
6. 通过官方等价、产品默认、REEX 构建矩阵和模型回归后，一次性覆盖 `rx-lm-quant/llama.cpp`。
7. 在 `docs/reex/official-merge-log/` 新开一期日志，并更新 [OUR_CHANGES.md](OUR_CHANGES.md) 里过时的基线、接缝、类型号。

在 `llama.cpp` 仓库根生成报告（不改源码）。官方对照树和清单用相对本仓根的路径，不写个人 home 或共享盘绝对路径：

```bash
python3 scripts/reex/sync_official_snapshot.py \
  --base ../official-snapshots/<old-sha> \
  --official ../official-snapshots/<new-sha> \
  --internal . \
  --base-commit <old-official-commit> \
  --official-commit <new-official-commit> \
  --internal-commit <aimet-rx-commit> \
  --report ../sync-work/three-way-inventory.json \
  --copy-list ../sync-work/copy.json \
  --replace-list ../sync-work/replace.json \
  --delete-list ../sync-work/delete.json
```

机械复制/替换/删除只能来自上述显式清单。

四个停审（基线 → 分类 → 机械同步 → 迁移与验证）见 [MERGE_CONSTRAINTS.md](MERGE_CONSTRAINTS.md)。未确认不 commit，不自动 push，不改官方 clone。

## 把 origin/main 合进 overlay 工作树

`ours` = 当前官方 overlay 底稿。移植 `theirs` 的意图，热点官方文件不对 `checkout --theirs`。已从本树删除的类型/算子（如 QSERVE / QOQ）不迁回。冒烟：`llama-cli` 加 `-st --simple-io --no-jinja`。

## 以后若有独立官方 Git 历史

才使用 `git remote add upstream` + `git merge upstream/main`。命令备忘见 [`scripts/reex/sync_upstream_official.md`](../../scripts/reex/sync_upstream_official.md)；`scripts/reex/sync_and_merge.sh` 同样只适用于那种仓库。冲突时以官方行为为底，按 [OUR_CHANGES.md](OUR_CHANGES.md) 把内部增量迁到新代码上。
