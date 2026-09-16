# 评测、接纳与交付命令

实际同步时按此流程执行；仅维护 skill 不触发分支准备或模型评测。入口是固定版本的 `scripts/sync_official.py`。旧 plan、bundle、schema 1 validate 配置继续兼容。新增命令不会 commit、push、创建 PR 或合入 main。

## 同一配置执行基线与候选

资源发现及口径见 [model-regression.md](model-regression.md)。将 [regression.example.json](../assets/regression.example.json) 复制到源码外，填写真实绝对路径、SHA256、词表大小、后端、工具链和参数。示例的零哈希不能直接运行。整个流程固定同一个驱动目录；源码、输出、run-dir 必须分离。

```bash
# 完成干净检查和 main → pull --ff-only → auto-upstream-sync 后，冻结 L。
python3 "$sync_driver" baseline --internal-repo "$sync_repo" --internal-ref "$sync_L" \
  --worktree "$sync_work/baseline-source" --config "$sync_work/regression.json" \
  --output "$sync_work/baseline"
# 只有 baseline 返回 0 才开始 plan/trial/resolutions 和源码迁移。
python3 "$sync_driver" regression-config --baseline "$sync_work/baseline" \
  --output "$sync_work/candidate-checks.json"
python3 "$sync_driver" validate --run-dir "$sync_run" --bundle resolutions \
  --config "$sync_work/candidate-checks.json" --output-name validation
```

`baseline` 创建新的 detached worktree，核对其提交及整个文件树。新目录要求防止复用旧二进制。默认执行 configure、build、编译开关核验、原始 GGUF 检查、重新量化及类型核验、两组冒烟、两组 PPL 和缓存检查。基线不执行 KL。输出含固定配置、资源/工具哈希、环境身份、命令日志及两份独立 logits。

`regression-config` 从成功基线生成候选配置；同样构建、量化、冒烟、PPL，并运行对应的两组 KL 和指标比较器。阈值固定 PPL 增幅 ≤1%、|KL estimate| ≤0.001。通过 `--extra-checks additional.json` 可追加 schema 1 检查和 inputs，例如独立数值 oracle；它们可依赖已有检查 ID，不能删改标准检查。候选开始时验证 L、完整生成配置和基线证据；结束时再次检查资源哈希与环境身份。配置变化须重建基线，单独追加正确性检查不改变前后评测参数。

- `executor.kind=host`：使用本机 CMake、编译器和配置中的 Python；GGUF 检查需要该 Python 安装 numpy，读取冻结源码的 gguf-py。
- `executor.kind=docker`：使用本地不可变 `image_id: sha256:…`，可设置 `gpus: device=GPU-…`。禁用拉取和网络，以当前 UID/GID、补充组运行；源码、驱动、模型、数据和基线只读，当前输出可写。镜像须预装 CMake、编译器、Python/numpy、coreutils timeout 和所需后端。容器内有独立超时，外层超时也不能使 GPU 作业无限遗留。
- `environment_probe` 是事先审阅的本机 argv，输出**稳定**的硬件、GPU UUID/拓扑、驱动与工具链身份。CUDA 可查询 `nvidia-smi --query-gpu=uuid,name,driver_version --format=csv,noheader` 并结合编译器版本；不要包括空闲显存、利用率、时间戳等波动字段。运行前人工/agent检查空闲资源。工具另记录 PATH、LD_LIBRARY_PATH、CUDA_VISIBLE_DEVICES、CC/CXX 等；host 不是完整环境容器化。
- `env` 固定所需环境，记录中不放密钥。`mode` 选 `prefill` 或 `prefill-decode`；context 取正偶数。构建开关须显式含 `-DGGML_USE_REEX_Q64=ON`。
- 量化检查记录 GGUF 类型分布与哈希，拒绝 Q8_0、Q6_K 等混合量化，并校验前后词表/架构元数据。agent 仍须审核该模型哪些浮点张量是格式要求，及新版代码对 token 语义的解释是否可比。缓存校验 magic、context、词表、chunks 和完整长度；格式变化停止，不能换成候选自己的缓存。

## 检查依赖及证据

schema 1 检查新增可选字段：

```json
{"id":"smoke","argv":["{output}/build/bin/llama-cli","--version"],
 "depends_on":["build"],"requires":["{output}/build/bin/llama-cli"],"artifacts":[]}
```

`depends_on` 只能引用之前声明的检查，拒绝重复、向前引用和环。依赖未 passed 则该检查为 blocked，独立检查继续运行。`requires` 仍仅检查路径存在，不替代依赖或 SHA256。`artifacts` 是当前 output 内的文件路径：命令结束后记录哈希，声明的产物缺失时不能 passed。数值比较检查应将比较器的 `result.json` 列为 artifact，便于接纳时重算和核对。

## 接纳与单次例外

```bash
python3 "$sync_driver" accept --run-dir "$sync_run" --bundle resolutions \
  --validation validation --reason '已审核完整门禁覆盖与迁移正确性'
```

`accept` 重新核对候选、方案、配置、日志、产物和输入的绑定，写独立 `acceptance.json`。原始 `result.json` 不改。`accepted` 表示配置检查被接纳；旧自定义配置的 coverage 明记 `configured_checks_only`，不能因此声称默认小模型门禁已完成。

数值变化先查上游修改的数学/行为意图，再用独立正确性证据判断；不要仅为降低 KL 恢复已经确认有错的旧算法。构建、量化、冒烟、缺资源、超时或不完整评测不能通过数值例外放行。确有正确性修复时，向用户展示具体失败项、前后结果与证据，**得到本轮明确授权后**才创建例外文件：

```json
{
  "schema_version": 1,
  "binding": {
    "candidate_tree_digest": "从 result.json 复制",
    "config_digest": "从 result.json 复制",
    "plan_digest": "从 result.json 复制",
    "decisions_digest": "从 result.json 复制",
    "execution_digest": "从 result.json 复制",
    "result_sha256": "result.json 文件 SHA256"
  },
  "waive": [{"check":"metrics-original","metric":"kl"}, {"check":"metrics-q8","metric":"kl"}],
  "authorization": "记录用户的明确原话及本轮上下文定位",
  "rationale": "具体正确性依据与适用范围",
  "evidence": [{"path":"/absolute/path/oracle-report.md","sha256":"该文件 SHA256"}]
}
```

将文件传给 `accept --exception exception.json`。例外必须逐项覆盖实际失败的 `ppl`/`kl` 组件；不允许宽泛“忽略所有失败”。输出 `accepted_with_exception`，自动验证仍为 failed。源码、配置、结果、日志或依据变化即失效，默认阈值不变。工具能校验记录与证据，不能代替 agent 确认授权原文真实存在。

## 交付与完整收尾

```bash
python3 "$sync_driver" deliver --run-dir "$sync_run" --bundle resolutions --validation validation
# 编辑本期日志、精度表、索引和 OUR_CHANGES，完成语义审核后：
python3 "$sync_driver" finalize --run-dir "$sync_run" --bundle resolutions --validation validation \
  --documents "$sync_work/documents.json"
python3 "$sync_driver" status --run-dir "$sync_run" --bundle resolutions --validation validation
```

首次 `deliver` 要求整个仓库干净、无未结束 Git 操作、当前分支为 auto-upstream-sync 且 HEAD=L。先用临时 index 确认补丁精确生成被验证树，再 `git apply --check --index` 和 `git apply --index`，核对内容/模式/符号链接，保存 prepared/delivered 回执。拒绝覆盖碰撞的 ignored 文件。恢复时核对回执和当前树，已完成交付不重复应用；无回执的脏工作区仍交人清理。

`documents.json` 示例（路径相对内部仓库根；精度表可以放在本期日志中）：

```json
{
  "review": "已审核功能描述、迁移依据、前后指标、例外和覆盖范围；正文描述完成状态",
  "documents": {
    "our_changes": "llama.cpp/docs/reex/OUR_CHANGES.md",
    "merge_log": "llama.cpp/docs/reex/official-merge-log/本期.md",
    "metrics": "llama.cpp/docs/reex/official-merge-log/本期.md",
    "index": "llama.cpp/docs/reex/official-merge-log/README.md"
  },
  "reviewed_changes": ["llama.cpp/docs/reex/OUR_CHANGES.md", "llama.cpp/docs/reex/official-merge-log/本期.md", "llama.cpp/docs/reex/official-merge-log/README.md"]
}
```

`finalize` 在最终 commit **之前**执行：检查四类文档存在且已审核，拒绝候选验证之后的运行源码修改。只允许显式审阅的 docs/reex Markdown、skill Markdown 和正式 baseline manifest 变化；修改脚本代码也须重新验证。它更新 accepted_upstream/source_log，暂存收尾文档，保存最终 Git tree、相对候选的逐文件差异、文档哈希与 `completion.md` 指标报告。文档语义/索引链接的完整性由 agent 审核，工具不靠关键字猜测“完成”。不留下合入 main 后改日志或推进基线的待办。

重复 finalize 校验已完成树后不再写入。最终 commit 前若继续修改文档，更新 documents.json 中的审核清单再执行 finalize；按 Git tree 保留每版 finalization/completion 快照，固定名称指向最近结果，不覆盖历史证据。运行源码变更不适用此路径，须重新整合及验证；不要手改回执。

`status` 是只读事实汇总，分开输出 frozen_internal 与 observed_head、实际分支、脏文件、未结束 Git 操作、证据有效性、最终树与 index/HEAD 是否相同；不依赖旧 progress.json 的 clean/head 字段，也不会自动恢复或重复交付。已交付后的受控文档修改属于本轮收尾，不再次执行新一轮启动流程。

结束时报告编译/运行状态、原始及 Q8 两组 PPL 前后值/变化、KL/阈值、例外、覆盖与证据路径。明确实际 Git 状态；提醒审核确认后人工提交并手动合入 main。仅在用户明确要求时才上传或创建 PR；确认现有 PR 后更新或复用，避免重复创建。源码同步完成状态与 Git 托管状态分开表达。
