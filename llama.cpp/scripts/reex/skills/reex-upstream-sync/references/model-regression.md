# 同步前后的小模型回归

本 skill 的默认验收范围由用户指定为：一个本机已有的小模型、一份固定数据集、原始 F16/BF16 模型和唯一量化项 `Q8_0_64 --pure`。不自动扩展为三模型、全部量化类型或全部开关矩阵。报告必须声明这一覆盖范围；它不证明其他模型、量化类型或全部 REEX 功能通过。其他任务明确要求完整矩阵时再按该任务执行。

优先使用 [lifecycle.md](lifecycle.md) 的 `baseline` → `regression-config` → `validate` 统一执行器（host 或固定镜像 Docker），不为每次运行另写临时 runner。下文命令解释评测口径，也用于诊断旧运行；自定义配置仍须满足同样门禁。

## 查找和固定输入

先搜索，再向人索取资源。优先查用户给定路径、`MODEL_ROOT` / `DATASET_ROOT` / `HF_HOME` / `HF_HUB_CACHE`、用户模型目录和 Hugging Face 缓存，再查服务器公开的模型库与数据集目录。先列共享盘顶层目录，使用 `rg --files --hidden --no-ignore` 在模型/数据目录内按 GGUF、HF config/权重、WikiText/CCI2 文本筛选；记录权限不足和未搜索范围，不扫描无关服务数据或把无权限当成不存在。不自动下载模型或数据。

此服务器可优先检查 `/mnt/data2/reexen_modelzoo/LargeModel`、`/mnt/data2/reexen_datasets/llm-evaluation`、`/data/share/models`、`/home/zcx/models` 和 `/mnt/data8t/zcx`。这些仅是发现线索，不能在另一台机器假定存在。

- 选当前冻结 L 已支持、资源足够的小型文本生成模型，优先约 0.5–3B 的 F16/BF16 GGUF。核对 GGUF 元数据、词表与 tensor 类型，不能把 `mmproj` 或仅有名字相似的文件当语言模型。已有完整 HF 权重可在基线阶段用冻结 L 的转换器转一次 F16/BF16 GGUF，并固定该输入供前后共用。
- 只有 Q4/Q8 等旧量化模型不够建立原始模型与量化流程基线，不能从旧低精度模型再量化代替。Q8_0 与 Q8_0_64 是不同类型。
- 数据应为评测工具可读的非空文本，token 数须满足固定的 context/chunks；从 JSON/Parquet 提取时固定 split、顺序和截取范围，保存派生文本及哈希。不要为了候选能通过而缩短数据。
- 找不到适用模型、原始权重或数据时，列出搜索范围、发现项和缺失项，请人工提供对应路径，停止源码同步。权限或格式不适用也属于资源未就绪，不跳过运行门禁。

在源码与 plan 运行目录之外建立本轮 `baseline` 证据目录（plan 要求 run-dir 是新目录）。固定并记录：L、模型和数据绝对路径及 SHA256、模型架构/词表、CMake 显式开关、工具链、CPU/GPU/驱动和 GPU 拓扑、环境、context/chunks/batch/ubatch/线程数、seed、运行模式与阈值。从 L 创建独立 detached worktree，构建/模型/日志写源码之外。

检查实际硬件和空闲资源再选后端；CUDA 产品路径应编译运行 CUDA，CPU 结果只能声明 CPU 覆盖。前后不得切换后端、GPU 拓扑、工具链或开关来绕过失败。若改变测量配置，必须重跑同步前基线。旧日志和旧二进制不能代替本轮基线。

## 必须先通过基线

在执行 plan/trial/apply 或迁移源码前，使用 L 全新配置并编译至少 `llama-cli`、`llama-perplexity`、`llama-quantize`，显式启用 `GGML_USE_REEX_Q64=ON`，固定其他 REEX 开关。确认相关 CMake 选项实际生效；若开关在前后版本改名，记录对应关系并保持行为一致。编译失败、模型加载失败、推理异常、量化失败、数据不足或指标缺失，均停止同步并报告，不沿用历史“已有失败也可继续”的规则。

下面是调用形状，变量必须由本轮资源清单赋值，命令逐项成功才继续；每项记录 argv、环境、退出码、耗时及 stdout/stderr，设置超时。`sync_build` 是 L 的新构建目录，`sync_subtree` 是 L worktree 中的 llama.cpp；`sync_cmake_flags` 是已核实的 Bash 参数数组，包含后端及 REEX 显式开关。

```bash
cmake -S "$sync_subtree" -B "$sync_build" "${sync_cmake_flags[@]}"
cmake --build "$sync_build" --target llama-cli llama-perplexity llama-quantize --parallel 2

# 原始 GGUF 固定不变；本轮量化输出是新路径。
"$sync_build/bin/llama-quantize" --pure "$sync_model" "$sync_q8" Q8_0_64 "$sync_threads"
```

核对量化成功日志和 GGUF 类型：可量化主体及适用的 `output.weight` 为 Q8_0_64，其他按格式必须保留的张量可保持浮点；不能静默混入 Q6_K 等 fallback 来让 PPL 虚好。前后分别从同一原始 GGUF 用各自编译的量化器生成不同路径的 Q8_0_64，保留日志、输出哈希和类型分布。不直接复用旧 Q8 GGUF，因为同步可能改变类型编号。

对原始模型和 Q8_0_64 各运行一次固定短 prompt 的非交互推理，检查成功退出、产生有效输出、无加载/后端错误，不要求生成文本逐字相同：

```bash
"$sync_build/bin/llama-cli" -m "$sync_eval_model" \
  -p 'The capital of France is' -n 32 --seed 42 --temp 0 \
  -st --simple-io --no-jinja -ngl "$sync_ngl" -t "$sync_threads" -c "$sync_ctx"
```

固定一种 PPL 运行模式，默认普通 prefill；如选 `--reex-ppl-prefill-decode` 则前后均开启，不能混用 `_logits_` 与 `RPDLOG01` 缓存。context 按项目口径优先 4096，chunks 可按小规模回归预算事先选定（例如 8），batch/ubatch、线程数与 GPU 层数同样冻结。基线必须跑完所有选定 chunks 并输出最终指标，不能以退出码 0 或进度行代替。

```bash
sync_eval_args=(-f "$sync_dataset" -c "$sync_ctx" --chunks "$sync_chunks"
  -b "$sync_batch" -ub "$sync_ubatch" -t "$sync_threads" -ngl "$sync_ngl")

# 同步前原始模型：生成 PPL 和BF16 对应的基线参考 logits。
"$sync_build/bin/llama-perplexity" -m "$sync_model" "${sync_eval_args[@]}" \
  --save-all-logits "$sync_reference_logits"

# 同步前 Q8 模型：计算 PPL，并保存独立的 Q8 基线参考 logits。
"$sync_build/bin/llama-perplexity" -m "$sync_q8" "${sync_eval_args[@]}" \
  --save-all-logits "$sync_q8_reference_logits"

```

同步前不运行 KL，不计算基线与自身的散度，也不计算 Q8 相对 BF16 的量化损失作为同步门禁。保存的 BF16 与 Q8 两份 logits 分别是同步后对应模型的参照。基线只要求编译、量化、两组冒烟、PPL 和两份参考 logits 完整有效；PPL 取 `Final estimate: PPL = ...`，必须有限且 > 0，并保存误差项。缓存检查 magic、context、词表、chunks 和预期长度；计分 token 与词表语义一并固定。

所有编译、量化、两组冒烟及 PPL/参考 logits 均成功后，记录基线通过、完整资源与命令清单及日志哈希，才允许开始同步。两份参考 logits 生成前估算磁盘空间，生成后分别记 SHA256 并冻结；后续不得覆盖。基线的意义是本轮实际可编译、可运行且数值可测，不代表模型质量已达到外部绝对标准。

## 同步后复跑与数值判定

为最终候选创建新的构建目录，用同一配置重新编译三个目标，用候选量化器从同一原始模型重新量化 Q8_0_64，重跑两组冒烟、两组 PPL。候选 PPL 命令均不带 `--save-all-logits`。

KL 只在同步后运行：BF16 候选读取同步前 BF16 logits，Q8_0_64 候选读取同步前 Q8_0_64 logits。固定使用 llama-perplexity 的方向 **D_KL(P_baseline || P_candidate)**，不要把两份模型的参考缓存交叉使用，也不要减去一次 baseline-versus-baseline KL。

```bash
# sync_eval_model 与 sync_matched_reference 必须属于同一测试项（BF16 或 Q8）。
"$sync_build/bin/llama-perplexity" -m "$sync_eval_model" "${sync_eval_args[@]}" \
  --kl-divergence --kl-divergence-base "$sync_matched_reference"
```

原始输入、数据、token/词表语义、运行模式和计分范围须一致；词表/缓存格式变化无法对齐时报告不可比较，不能改为候选自身生成的 logits 后声称通过。KL 取最终 `Mean KLD`，不把 `Mean PPL(Q)` 或 `Mean PPL(base)` 混入前后 PPL。

将上述候选命令登记到正式 validate 配置，并把基线报告、基线日志、原始模型、数据、两份对应模型的基线 logits、指标比较脚本固定为 `inputs` 的 SHA256。每项 required=true，资源缺失或失败不得变成可选。候选输出写 `{output}`，不要污染候选源码。validate 在单条命令失败后继续独立检查，使用 depends_on 阻断失败项的下游；必须使用新输出目录。普通失败不可放行；明确的数值例外按 lifecycle 记录授权和证据，不更改原始验证状态。

用户已确认的阈值，分别应用到**原始模型**和 **Q8_0_64** 两组结果：

- PPL 相对增幅：`100 × (PPL_after / PPL_before − 1) ≤ 1%`。
- 新版本相对对应基线的 Mean KL：`D_KL(P_baseline || P_candidate) ≤ 0.001`；没有 KL_before，也不要求基线自比。缓存量化及截断会令估计值略为负数：保留真实有符号值并注明，比较器以 `|Mean KLD estimate| ≤ 0.001` 为数值容差，较大的负估计也不能通过。缺指标、NaN/Inf 均失败，不将负数写成 0。
- 两项均须满足，边界包含等号；改善允许通过，不能用一项改善抵消另一项退化。不能按全体均值掩盖某个测试项失败，也不能把统计误差自动当成额外放宽幅度。

使用自带比较器，将每组前后 PPL 和候选对基线的 KL 判定作为一个 required validate 检查。日志必须来自已确认成功的单次调用，可传实际记录指标的 stderr 日志；该工具只比数值，不替代输入一致性、编译和运行检查：

```bash
python3 "$sync_skill_dir/scripts/compare_sync_metrics.py" \
  --before-ppl "$sync_before_ppl_log" --after-ppl "$sync_after_ppl_log" \
  --after-kl "$sync_after_kl_log" \
  --max-ppl-increase-percent 1 --max-kl 0.001 \
  --output-dir "$sync_comparison_output"
```

原始和 Q8 各执行一次，分别使用新的输出目录；退出 0 表示该组数值通过，2 表示退化或输入错误。生成 `result.json` 和 `report.md`，保存原始日志路径及 SHA256；拒绝覆写旧报告、多次结果混在同一日志、缺指标和非有限数值。验证配置需使用实际安装目录的脚本绝对路径，不要求产品候选包含此工具。

超限时定位代码或运行环境问题；需要修订代码则 revise 后重建候选、重跑对应完整门禁，不改阈值、不更换模型或挑选一次较好的结果冒充通过。环境变化使旧基线不可比时，先在同一 L 重新建立基线并保留原证据。

## 最终报告

每次结束都报告已完成项和停止原因，包括基线阶段失败、缺资源或合并后回归失败。成功报告至少包括：

| 项目 | 同步前 | 同步后 | 变化/判定 |
| --- | --- | --- | --- |
| 编译（后端、开关、三个工具） | 状态/日志 | 状态/日志 | 通过或失败 |
| 原始模型与 Q8_0_64 冒烟 | 状态/日志 | 状态/日志 | 通过或失败 |
| 原始模型 PPL | 数值及误差 | 数值及误差 | 相对增幅，≤ 1% |
| 原始模型 Mean KL | 基线 logits（无需自比） | 候选对该基线的数值及误差 | ≤ 0.001，负估计受同量级容差约束 |
| Q8_0_64 PPL | 数值及误差 | 数值及误差 | 相对增幅，≤ 1% |
| Q8_0_64 Mean KL | Q8 基线 logits（无需自比） | 候选对 Q8 基线的数值及误差 | ≤ 0.001，负估计受同量级容差约束 |

同时列 L/U/候选摘要、模型和数据名称/哈希、评测参数、硬件与构建配置、阈值、日志与报告路径、跳过或未覆盖范围。不要只写“测试通过”。本轮编译、运行及以上两组数值门禁全部通过才称小模型回归通过；经授权数值例外则明确报告“自动门禁失败，限定例外接纳”。最终按 lifecycle 收尾，并提示人工确认后手动合入 main。
