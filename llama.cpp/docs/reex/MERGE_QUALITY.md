# 合官方：产品门禁评测

更新日期：2026-08-24。改本文时改这一行。

完整矩阵见 [MERGE_CONSTRAINTS.md](MERGE_CONSTRAINTS.md)。本 run 未收窄时按那边执行。这边是后来实际使用的产品门禁。

编译、量化命令细节见 [REEX_Q64_USAGE.md](REEX_Q64_USAGE.md)。某一期数字见 [official-merge-log/](official-merge-log/README.md)。

## 构建

产品默认：`GGML_CUDA=ON`，`GGML_USE_REEX_Q64=ON`，LUT / GEMM / TurboQuant / SageAttention / HW dump / `GGML_REEX_BF16_SCALE` 关。

官方等价：同一工具链，显式关掉 `GGML_USE_REEX_Q64` 和全部其他 REEX/TurboQuant 开关。关热路径后 `libggml-cuda.so` 不得出现 lut/sage 一类符号。

## 量化

只认对称 `Q4_0_64`、`Q8_0_64`。必须 `--pure`，否则 `output.weight` 会落到 `Q6_K` / `Q6_K_64`，PPL 虚好。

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

KL 的 `--kl-divergence-base` 必须用同一套开关打出来的 `RPDLOG01` 文件，不要复用官方 `_logits_` cache。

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

生成 logits：只写 `--kl-divergence-base OUT`。评测再加 `--kl-divergence`。这两个 flag 在当前 CLI 是同一个开关。

ΔPPL% 相对**本列自己的 F16 Final estimate**。文档百分比和「相对 Mean PPL(base) 的百分比」不能逐格对减。

## KLD 档

两数据集 Mean KLD 算术平均：≤0.01 A；≤0.05 B；≤0.1 C；>0.1 D。同档内按 KL 低到高标 `+` / 无后缀 / `−`。

对照文档（若点名）：`Qwen3.5-9B量化精度汇总v0.4.md`、`Qwen3.5-35B-A3B量化精度汇总v0.3.md` 的 FP16 / `Q8_0_64` / `Q4_0_64`（`--pure`、LUT 关）。

## 代表模型

| 模型 | 角色 |
| --- | --- |
| Qwen2.5-7B | 普通 dense；冒烟 / CPU 全类型 |
| Qwen3.5-9B | hybrid dense；质量门禁 |
| Qwen3.5-35B-A3B | MoE；质量门禁 |

不必重跑 AlignBench，除非要主观。不必重生成 F16 logits，除非本轮 F16 Final estimate 与 cache 明显对不上，或要刷新 KLD 分母。

先看 `nvidia-smi`，避开已满的卡。只杀本用户且命令行匹配目标的进程。
