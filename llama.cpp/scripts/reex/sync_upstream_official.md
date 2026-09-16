# 将小组版 llama.cpp 同步到官方最新版

**当前 `rx-lm-quant/llama.cpp` 不要用本页命令。** 没有独立官方 Git 历史，必须按 [docs/reex/sync.md](../docs/reex/sync.md) 做三方快照。

下面只留给以后具有连续 `upstream` 历史的独立仓库。

## 一次性配置

在仓库根执行：

```bash
git remote add upstream https://github.com/ggml-org/llama.cpp.git
git remote -v
```

## merge（推荐）

```bash
git fetch upstream
git checkout main
git merge upstream/main
# 有冲突则解决后 commit，再 git push origin main
```

## rebase

```bash
git fetch upstream
git checkout main
git rebase upstream/main
git push origin main
# 若已推过 main：git push origin main --force-with-lease
```

## 只看差异、不合入

```bash
git fetch upstream
git log main..upstream/main --oneline
git log upstream/main..main --oneline
git diff main upstream/main --stat
```
