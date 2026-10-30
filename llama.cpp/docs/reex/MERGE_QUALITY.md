# 合官方：产品门禁评测

更新日期：2026-10-29。改本文时改这一行。

完整矩阵见 [MERGE_CONSTRAINTS.md](MERGE_CONSTRAINTS.md)。本文保留 Q4/Q8 产品质量评测口径；通过 `reex-upstream-sync` 执行的默认同步范围由用户收窄为一个小模型、一份数据、原始 F16/BF16 与 `Q8_0_64 --pure`，以 [小模型回归](../../skills/reex/reex-upstream-sync/references/model-regression.md) 为准。

同步前须编译、量化、两组冒烟和 PPL 成功，并保存两份对应模型的 logits；同步后 BF16 对 BF16、Q8 对 Q8 计算 KL，不做基线自比。两组均要求 PPL 增幅 ≤1%、Mean KL ≤0.001（缓存估计负值按同量级绝对值容差）。本期参数及通过结果见 [20261029 精度表](official-merge-log/20261029-7df8b87-quality-compare.md)，无质量例外；[20260916 精度表](official-merge-log/20260916-e13469a-quality-compare.md) 的一次性 KL 放行仅适用于当期，不改变默认门限。

编译、量化命令细节见 [REEX_Q64_USAGE.md](REEX_Q64_USAGE.md)。某一期数字见 [official-merge-log/](official-merge-log/README.md)。

## 构建

当前源码的 REEX 默认开关见 [OUR_CHANGES.md](OUR_CHANGES.md)：Q64、LUT、LUT_SFU、BF16_SCALE、BF16_PIPELINE、GDN_STEP_BF16 和文本 Sage 编译支持默认 ON；文本 Sage 仍需运行时显式启用。本次同步显式使用 CUDA 与这些默认编译开关。

历史 Q4/Q8 质量对照使用显式关闭 LUT、GEMM、TurboQuant、Sage、HW dump、BF16_SCALE 的配置；那是一个评测预设，不是当前 CMake 默认。前后测量必须固定同一配置，不能混用两套结果。

官方等价：同一工具链，显式关掉 `GGML_USE_REEX_Q64` 和全部其他 REEX/TurboQuant 开关。关热路径后 `libggml-cuda.so` 不得出现 lut/sage 一类符号。

## 量化

历史产品质量评测覆盖对称 `Q4_0_64`、`Q8_0_64`；skill 默认同步回归仅选 `Q8_0_64`。必须 `--pure`，否则 `output.weight` 会落到 `Q6_K` / `Q6_K_64`，PPL 虚好。

检查量化日志：`output.weight` 与主体同型；记下 BPW。日志和 GGUF 同目录。旧 REEX 数字编号（例如 type 57）故意不兼容，必须重出。不要覆盖未声明 `--pure` 的旧 `*-fp16scale.gguf` / `*-bf16scale.gguf`。

## 评测命令

```
llama-perplexity -ngl 99 -c 4096 --chunks 32 -b 2048 -ub 512 -t 8
```

这是 **prefill 门禁**：整段大 batch 前向，计分也走 mmf/cuBLAS。`-t 8` 以免多路评测各占满机器线程。数据用显式 `DATASET_ROOT`，不走失效的 `llama.cpp/datasets` 链接。

要对齐线上「先 prefill 写 KV、再逐步 decode」时加（后半 `n_ctx/2-1` 全程 decode，`-c 4096` 即 2047；不能和上面那张表混列）。加速只减 `--chunks`，不要减 `-c`：

```
llama-perplexity --reex-ppl-prefill-decode \
    -ngl 99 -c 4096 --chunks 32 -b 2048 -ub 512 -t 8
```

KL 缓存必须由同一套开关和同一评测模式生成：普通 prefill 使用 `_logits_`，`--reex-ppl-prefill-decode` 使用 `RPDLOG01`，两种格式不能混用。本期采用普通 prefill。

当前机常用：

- Wiki：`$DATASET_ROOT/model_evaluation/wikitext/wikitext-103-v1/test-00000-of-00001.raw`
- CCI2：`$DATASET_ROOT/model_evaluation/CCI2-Data/data/cci2-00000-of-00178.ppl32x4096.raw`

表顺序：WikiText-103 → CCI2 → 两数据集算术平均。

`llama-cli` 冒烟必须加 `-st --simple-io --no-jinja`，否则会卡在对话模式。

## 两个 PPL 不要混

| 数字 | 含义 | 用来对什么 |
| --- | --- | --- |
| `Final estimate: PPL = X +/- Y` | perplexity 主输出 | 文档 F16 baseline；本列自己的 F16 |
| KLD `Mean PPL(Q)` | 相对 base logits 的量化侧平均 PPL | 文档里量化行的 PPL |
| KLD `Mean PPL(base)` | 对 F16 logits 的逐 token 平均 | **不是** Final estimate |

对文档 F16：必须用**本轮二进制**再跑一遍 F16 Final estimate（不要 `--kl-divergence`）。复用旧 logits 只够做 KLD，不够声明「baseline 与文档一致」。

生成 logits：使用 `--save-all-logits OUT`，不加 `--kl-divergence`。`--save-all-logits` 与 `--kl-divergence-base` 是同一个文件参数的别名；`--kl-divergence` 是独立的读取/比较模式开关。比较时使用 `--kl-divergence --kl-divergence-base REF`。

ΔPPL% 相对**本列自己的 F16 Final estimate**。文档百分比和「相对 Mean PPL(base) 的百分比」不能逐格对减。

## 历史量化质量 KLD 档（不是同步 KL 门限）

两数据集 Mean KLD 算术平均：≤0.01 A；≤0.05 B；≤0.1 C；>0.1 D。同档内按 KL 低到高标 `+` / 无后缀 / `−`。

对照文档（若点名）：`Qwen3.5-9B量化精度汇总v0.4.md`、`Qwen3.5-35B-A3B量化精度汇总v0.3.md` 的 FP16 / `Q8_0_64` / `Q4_0_64`（`--pure`、LUT 关）。

## 代表模型

| 模型 | 角色 |
| --- | --- |
| Qwen2.5-7B | 普通 dense；冒烟 / CPU 全类型 |
| Qwen3.5-9B | hybrid dense；质量门禁 |
| Qwen3.5-35B-A3B | MoE；质量门禁 |

历史量化质量对照可在已核实配置一致时复用参考缓存；skill 的新一轮同步必须从冻结 L 重新建立 BF16 和 Q8 两份基线 logits。同一轮恢复可继续使用已经固定哈希的缓存。AlignBench 不在本次小模型同步范围。

先看 `nvidia-smi`，避开已满的卡。只杀本用户且命令行匹配目标的进程。
