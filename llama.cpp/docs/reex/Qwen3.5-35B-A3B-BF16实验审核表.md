#  Qwen3.5-35B-A3B BF16 实验审核表

2026-08-26。明细见 [全量分阶段实验](Qwen3.5-35B-A3B-HF转BF16_GGUF全量分阶段实验.md)。本表只留能当结论的行。瘦 2D、只拦 2D（无 3D）、默认 GGUF 开 FMA 打不中路由、QOQ 前数字、decode-128 都不列入。08-25 Serving「gate + 仅 decode mmvf、无 3D」已被当前 2D+3D 行替换。

## 实验配置

模型 Qwen3.5-35B-A3B，`--no-nextn`（733 tensors）。二进制 `build_cuda/bin/llama-perplexity`。`GGML_CUDA=ON`，`GGML_USE_REEX_Q64=ON`。LUT / GEMM / TurboQuant / Sage / `GGML_REEX_BF16_SCALE` / `GGML_REEX_BF16_PIPELINE` **全程关**。GPU `0,1,2,4`。

评测：`-ngl 99 -c 4096 --chunks 32 -b 2048 -ub 512 -t 8`。Wiki / CCI2 两套 raw。PPL 用 `Final estimate`。图上激活和 GEMM 输出都是 F32；FMA 只把点积改成 pack BF16 + `HFMA2.BF16_V2` 再写回 F32。

两套口径，**表内各有自己的基线，不要跨口径减**：

- **Prefill**：不加 `--reex-ppl-prefill-decode`，整段大 batch。对照 `*-fma-prefill.logits`。`gate` + 当前 2D+3D 日志：`GGUF/eval/logs-bf16-fma-mmid-gate/`。
- **Serving**：加该开关，前半 prefill 写 KV，后半 2047 步 decode。对照 `*-pd2047.logits`。当前 2D+3D / all GGUF 日志：`GGUF/eval/logs-bf16-fma-mmid-serving/`。

GGUF 在 `/mnt/data2/models/Qwen3.5-35B-A3B/GGUF/`：


| 简称   | 文件                          | 内容                                              |
| ---- | --------------------------- | ----------------------------------------------- |
| 默认   | `Qwen3.5-35B-A3B-bf16.gguf` | 432 BF16 + 301 F32。路由 / norm / SSM / conv 为 F32 |
| gate | `…-bf16-gate.gguf`          | 512 BF16 + 221 F32。只把路由写成 BF16                  |
| all  | `…-bf16-all.gguf`           | 733 BF16。norm/SSM/conv 仍是图上 cast 到 F32 再算（C1）   |


`GGML_REEX_BF16_FMA` 在本表里的含义：


| 口径      | FMA 关                                     | FMA 开                                |
| ------- | ----------------------------------------- | ------------------------------------ |
| Prefill | 全部官方 GEMM（cuBLAS/mmf，FP32 acc）            | 全部 2D + 3D routed 专家走 `HFMA2`        |
| Serving | decode mmvf：权重升 F32 再 `FFMA.FTZ`；3D 走 mmf | decode 所有 BF16 mmvf + 3D 专家走 `HFMA2` |


## 结果

KLD / Same top-p 相对该口径自己的基线行。基线无这两项。


| 口径      | GGUF | 权重存储                                              | 计算（相对官方改了什么）                                                  | Wiki PPL | Wiki KLD | Wiki top-p | CCI2 PPL | CCI2 KLD | CCI2 top-p |
| ------- | ---- | ------------------------------------------------- | ------------------------------------------------------------- | -------- | -------- | ---------- | -------- | -------- | ---------- |
| Prefill | 默认   | 大矩阵 BF16；路由 / norm / SSM / conv 仍 F32             | FMA 关。官方 prefill GEMM。**本口径基线**                               | 6.1032   | —        | —          | 10.8987  | —        | —          |
| Prefill | gate | 只把路由改成 BF16；norm / SSM / conv 仍 F32               | FMA 关。只测路由**存储** round-trip                                   | 6.1037   | 0.0063   | 98.3%      | 10.9102  | 0.0038   | 98.0%      |
| Prefill | gate | 同上                                                | 当前 FMA：全部 2D + 3D 专家走 `HFMA2`。norm / SSM / conv 仍 F32         | 6.1098   | 0.0109   | 97.5%      | 10.9123  | 0.0068   | 97.1%      |
| Prefill | all  | 733 全 BF16。norm / SSM / conv 图上 cast 回 F32 再算（C1） | FMA 关。只测全量**存储** round-trip                                   | 6.0975   | 0.0082   | 98.0%      | 10.9013  | 0.0051   | 97.9%      |
| Prefill | all  | 同上                                                | 当前最满：全部 2D + 3D 专家走 `HFMA2`。注意力 / GDN / norm 计算仍 F32          | 6.0992   | 0.0113   | 97.4%      | 10.9347  | 0.0075   | 97.0%      |
| Serving | 默认   | 大矩阵 BF16；路由仍 F32                                  | FMA 关。decode 升 F32 再 `FFMA.FTZ`。**本口径基线**                     | 6.0963   | —        | —          | 10.9118  | —        | —          |
| Serving | gate | 只把路由改成 BF16                                       | FMA 关。只测路由**存储** round-trip                                   | 6.1072   | 0.0052   | 98.5%      | 10.9063  | 0.0023   | 98.5%      |
| Serving | gate | 同上                                                | 当前 FMA：decode 2D mmvf + 3D 专家走 `HFMA2`                        | 6.1042   | 0.0094   | 97.9%      | 10.8954  | 0.0055   | 97.6%      |
| Serving | all  | 733 全 BF16。norm / SSM / conv 图上 cast 回 F32 再算（C1） | FMA 关。只测全量**存储** round-trip                                   | 6.0989   | 0.0075   | 98.2%      | 10.9008  | 0.0045   | 98.0%      |
| Serving | all  | 同上                                                | 当前最满：decode 2D mmvf + 3D 专家走 `HFMA2`。注意力 / GDN / norm 计算仍 F32 | 6.1019   | 0.0091   | 97.9%      | 10.9056  | 0.0059   | 97.6%      |


