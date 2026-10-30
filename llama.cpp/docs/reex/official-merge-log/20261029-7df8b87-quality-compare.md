# 同步前后精度对照：20261029 / 7df8b87

关联日志：[20261029-7df8b87.md](20261029-7df8b87.md)。状态：**v3 的 19 项 required 检查全部通过，已接纳并交付，正式基线及文档完成收尾，无质量例外。v2 的两项 KL 失败证据保留。**

## 固定配置

- 旧官方 B：`5e1d74043eb84f5f82471a1c5d4c8171a4c0fcba`；目标 U：`7df8b876b91208a86a6d792e1140b3deec14535b`；同步前内部 L：`a8ad29a7176a1c91cb9de2b5beaa89aa53b0dfbd`。官方查询于 `2026-10-29 10:34:14 UTC` 成功，B 到 U 为 474 个提交。
- 成功基线：`baseline-v3`；最终通过候选：`resolutions-v3`。源码外目录 `sync-work/reex-20261029-1032` 以下简称 `$SYNC_WORK`；完整资源路径和逐项命令由该目录配置记录，不硬编码个人主目录。
- 模型：`Qwen3.5-0.8B-BF16.gguf`；数据：WikiText-2 `wiki.test.raw`。同步前后分别用对应量化器从同一原始模型生成唯一量化项 `Q8_0_64 --pure`。
- PPL/KL 参数：`-c 4096 --chunks 8 -b 2048 -ub 512 -t 8 -ngl 99 --seed 42`，普通 prefill，实际 `n_seq=1`；不启用 REEX prefill-decode 评测模式。
- 冒烟：prompt `The capital of France is`，32 tokens、seed 42、temp 0、`-st --simple-io --no-jinja -ngl 99 -t 8 -c 4096`。
- 执行方式：直接在同一 host 执行，未套用历史 Docker 镜像。环境为 Linux `6.8.0-147-generic`、x86_64、glibc 2.39；NVIDIA H200 NVL，compute capability 9.0，UUID `GPU-f7b2ab59-25e4-c288-1e42-d6fbab07c5bb`，驱动 580.173.02；CUDA 13.0.88、GCC/G++ 13.3.0、CMake 3.28.3。构建固定 Release、CUDA arch 90、16 个编译任务。
- Python 诊断/侧车测试：Python 3.14.6、NumPy 2.5.1、PyTorch 2.9.1+cu128、pytest 9.1.1、Transformers 5.5.1；禁止缓存写入及联网，测试采用候选自己的 converter、adapter 和 gguf-py。
- 显式开启 CUDA、Q64、LUT/SFU/tanh/high-precision division、BF16 scale/pipeline、GDN step BF16、文本 Sage 编译支持；`LLAMA_REEX_SAGE_A8W8=0`。BF16 FMA、GEMM、Linear Attention fixed simulation、GDN state quant、TurboQuant、Sage Vision、Vision Perplexity、HW 工具保持关闭；相同配置用于同步前后。

输入与基线产物 SHA256：

| 输入 / 产物 | SHA256 |
| --- | --- |
| 原始 BF16 模型 | `cedf89af31c9041b601fa58303285bc46d99c51baee1b13f5e919626ca526ee5` |
| WikiText-2 固定数据 | `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08` |
| BF16 基线 logits | `a919801b2ee9b6b5d5f87f2fe174c4cc59c690712b9b2dc5605bc83ed056f96c` |
| Q8 基线 logits | `6e17ea7f0d488fc18b87d0af6be7708ec1a75a8759b0ae11423a824bf55981b1` |
| 基线及 v2 纯 Q8 GGUF | `511e2c3e6592cde19df42906fc7fd0eb64f78a9d7ec475cc8296e22f41350723` |
| v3 最终纯 Q8 GGUF | `511e2c3e6592cde19df42906fc7fd0eb64f78a9d7ec475cc8296e22f41350723` |

每份参考 logits 为 `8,133,238,740` 字节。Q8 基线与 v2 文件各含 205 个 `Q8_0_64` 和 115 个 F32 张量；320 个名称、顺序、类型、shape、`776,071,936` 个 payload 字节及 45 项元数据均相同，完整文件大小同为 `787,033,632` 字节。Q8 重新量化差异不能解释 v2 的 KL 偏移。

## 口径与门限

PPL 使用普通评测的 `Final estimate`。KL 方向为 `D_KL(P_baseline || P_candidate)`：候选 BF16 对应同步前 BF16 logits，候选 Q8 对应同步前 Q8 logits；不计算基线自身 KL，不将两组 KL 相减。缓存近似负值保留原值，并按既定容差检查。

两组均要求 **PPL 相对增幅 <= 1%**，且 **`|Mean KLD estimate| <= 0.001`**。必须由既定比较器生成 required 结果，单独的 PPL/KL 命令退出 0 不代表数值通过。blocked、skipped、incomplete、timeout、error 均不计通过；本轮未授权数值例外，门限未修改。

## v2 失败证据

| 模型 | 同步前 PPL | v2 PPL | PPL 相对变化 | v2 对对应基线 Mean KL | 判定 |
| --- | --- | --- | --- | --- | --- |
| BF16 | 15.2717 +/- 0.35640 | 15.2743 +/- 0.35645 | +0.017025% | 0.001128 +/- 0.000013 | PPL 通过；KL 失败 |
| Q8_0_64 --pure | 15.3543 +/- 0.35825 | 15.3488 +/- 0.35815 | -0.035821% | 0.002802 +/- 0.000025 | PPL 通过；KL 失败 |

`resolutions-v2/validation-1` 共 19 项 required 检查，其中 17 项 passed，仅 `metrics-original` 和 `metrics-q8` 数值门禁失败；编译、量化和两组冒烟/PPL/KL 命令及 12 个侧车用例完成。更早 `resolutions/validation-1` 因硬件 dump API 的共享库导出缺失而链接失败，依赖项被阻断；修订保留原始失败记录。

## 诊断与 v3

| 诊断 | 已观察结果 | 限制 / 依据 |
| --- | --- | --- |
| BF16 确定性复跑 | Mean KL 仍为 0.001128 | 未修改参考 logits；`--chunks 1` 仍受固定参考头部约束而评估原 8 chunks。 |
| 关闭 fusion / whole-graph 捕获 | BF16 KL 均仍为 0.001128 | 独立单变量诊断，不作为正式放行配置。 |
| Q8 权重及元数据 | 基线与 v2 完整字节一致 | 已排除重新量化或输入 GGUF 变化。 |
| GDN strided EXP+BF16 | CUDA/CPU 的 gather、EXP、BF16 和最终 F32 均逐字节一致 | 公共 GGML API，实际 `g_cs=[64,1,8,16]`、offset 252、固定输入 `[-160,0]`；128 个元素中 104 个非零，非全零假通过。 |
| RMSNorm 真实 embedding+gamma | 2,097,152 个元素中 7 个 BF16 结果不同；U scalar 与 L 逐 bit 一致 | U aligned float4 与 scalar 归约次序不同；weighted FP64 relative L2 误差约 `4.7e-8`，均正常，不证明官方算法错误。 |

v3 在 REEX LUT 或 BF16 pipeline 开启时，选择 U 已有的 scalar RMSNorm 归约路径以保持既有舍入边界；普通配置仍采用 U vector 路径。该修订后的完整 v3 验证恢复了两组基线 PPL，并通过 KL 门禁；这一结论只覆盖本配置，不外推为完整功能矩阵通过。

v3 最终测量结果：

| 模型 | 同步前 PPL | v3 PPL | PPL 相对变化 | v3 对对应基线 Mean KL | 最终判定 |
| --- | --- | --- | --- | --- | --- |
| BF16 | 15.2717 +/- 0.35640 | 15.2717 +/- 0.35640 | 0.000000% | -0.000015 +/- 0.000000 | 通过 |
| Q8_0_64 --pure | 15.3543 +/- 0.35825 | 15.3543 +/- 0.35825 | 0.000000% | -0.000015 +/- 0.000000 | 通过 |

## 覆盖与证据

成功基线通过 14 项；v3 的 19 项 required 全部 passed，包括重新编译 cli/perplexity/quantize、新纯 Q8 量化和类型检查、两组冒烟/PPL/KL、两个 required 比较器及现有侧车模块的 12 个用例。侧车覆盖包含新 HC 独立块/scale/packed bytes/完整消费，以及无侧车时正常合并；不需要新增 HF Qwen4 模型类。两组 KL 的负估计保留原值，绝对值均低于 0.001，无例外接纳依据被用于通过判定。

未覆盖：完整模型/量化/编译及 runtime 开关矩阵、纯官方全关等价对照、视觉模型或 vision-perplexity E2E、其他 GPU 拓扑。H200 的本轮运行不覆盖新 GDN MMA 硬件路径。完整 Qwen4 HF E2E 未运行：现有 Transformers 5.5.1 缺少 Qwen4Exp 模型类，未下载替代环境；合成侧车测试不能替代该 E2E。

| 证据 / 绑定 | 路径 / 值 |
| --- | --- |
| 成功基线与参考产物 | `$SYNC_WORK/baseline-v3/`、`$SYNC_WORK/SHA256SUMS` |
| v1 / v2 失败 | `$SYNC_WORK/run/resolutions/validation-1/`、`$SYNC_WORK/run/resolutions-v2/validation-1/` |
| v3 完整通过验证 | `$SYNC_WORK/run/resolutions-v3/validation-1/`，19 项 required 全部 passed，侧车 12 用例通过 |
| 侧车及局部 oracle | `$SYNC_WORK/sidecar-diagnostic.xml`、`$SYNC_WORK/gdn-stride-diagnostic/`、`$SYNC_WORK/rmsnorm-diagnostic/pipeline/comparison.json` |
| 最终候选内容摘要 | `f86e5270f8ee62698b16f7bdd65a361743d41e500a2a7b3c39ec184b15965308` |
| 最终配置摘要 | `df285ead62d30c7e6f52e60ececb8d98d2d5677c09f509753b408f1f8c880ecb` |
| 冻结计划摘要 | `ed0e257dd24a889e5d1ef9d9db66801a5c5c78652a1603d980f1a298b8d08914` |
| 最终决定摘要 | `386296b79aab78f75db0a2b76024933fbe0da8e7ea134222e3fa29bf3e6ff17b` |
| 最终执行摘要 | `666b7a02a17b287390c5b21800f0dd11a6364de43547a87a5c26aaa54646065f` |
| 最终候选补丁 SHA256 | `e5727226da09b7667d4befb96f1630c9f090f4c258fcc07308b8f5404817bca2` |
| 最终验证结果文件 SHA256 | `bf22219cb48e7dc9ff5a707998212bbacefcd54fca07794e92397dd07079861f` |
| 最终接纳、交付及正式文档/manifest 更新 | `$SYNC_WORK/run/resolutions-v3/validation-1/{acceptance.json,delivery.json,finalization.json,completion.md}`；已完成，原始失败和通过证据均保留。 |
