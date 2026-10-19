# 同步前后精度对照：20261009 / 5e1d740

关联日志：[20261009-5e1d740.md](20261009-5e1d740.md)。状态：本轮同步验证与接纳已完成，18 项 required 检查全部通过，无质量例外。

## 固定配置

- 同步前内部 L：`5094db7690fd0cce5ccf08d5a2a972f057499bc6`；同步后：官方 U `5e1d74043eb84f5f82471a1c5d4c8171a4c0fcba` 加 REEX 迁移，方案包 `resolutions-v3`。
- 模型：`Qwen3.5-0.8B-BF16.gguf`；数据：`wiki.test.raw`。前后各用对应新编译量化器生成 `Q8_0_64 --pure`。
- 参数：`-c 4096 --chunks 8 -b 2048 -ub 512 -t 8 -ngl 99 --seed 42`，普通 prefill PPL。冒烟 prompt 为 `The capital of France is`，32 tokens、temp=0、`-st --simple-io --no-jinja`。
- 硬件：NVIDIA H200 NVL 143 GB，compute capability 9.0，驱动 580.173.02；固定 Docker 镜像含 CUDA 13.0.88、GCC 13.3.0、CMake 3.28.3 和 Ninja。
- 镜像 ID：`sha256:99207940fb369cae15f3b122d0eaeef3947f13213d6dfbe40a5be138615de808`。
- 编译显式开启 CUDA、Q64、REEX LUT/SFU/tanh/high-precision division、BF16 scale/pipeline、GDN step BF16 和文本 Sage 编译支持；BF16 FMA、GEMM、Linear Attention fixed simulation、TurboQuant、Sage Vision、Vision Perplexity、HW convert/dump 保持关闭。文本 Sage 运行时未启用。

输入 SHA256：

| 输入 | SHA256 |
| --- | --- |
| BF16 模型 | `cedf89af31c9041b601fa58303285bc46d99c51baee1b13f5e919626ca526ee5` |
| 数据 | `bfe9eb16ab9987fb88bde4ea9a30a00f2a45db01dfc14bad78d05325789c4f12` |
| BF16 基线 logits | `ea118b41b7278a1e548aede6d4518e867343b4da030c170ac809a63bc11e4fe8` |
| Q8 基线 logits | `7861fd921a29e71337969a10f147b9e431b82b401ea5d27559ce91c5d6eb10e2` |
| 前后纯 Q8 GGUF | `511e2c3e6592cde19df42906fc7fd0eb64f78a9d7ec475cc8296e22f41350723` |

Q8 GGUF 前后均包含 205 个 `Q8_0_64` 张量和 115 个格式要求的 F32 张量，无其他量化类型混入；架构为 qwen35，词表大小 248320，tokenizer digest 为 `6c1c19941baf446bb5a1179e9d337404e14379695bffdd29560655abfeadefe1`。

## 测量口径与结果

PPL 取普通评测的 `Final estimate`。KL 方向为 `D_KL(P_baseline || P_candidate)`：候选 BF16 读取同步前 BF16 logits，候选 Q8 读取同步前 Q8 logits。基线不做自身 KL，两个 KL 不相减。

门限为 PPL 相对增幅 `<= 1%`、`|Mean KLD estimate| <= 0.001`。缓存近似负值保留原值。

| 模型 | 同步前 PPL | 同步后 PPL | PPL 相对变化 | 候选对对应基线 Mean KL | 判定 |
| --- | --- | --- | --- | --- | --- |
| BF16 | 15.6750 +/- 0.36943 | 15.6750 +/- 0.36943 | +0.000000% | -0.000015 +/- 0.000000 | 通过 |
| Q8_0_64 --pure | 15.6831 +/- 0.36900 | 15.6831 +/- 0.36900 | +0.000000% | -0.000015 +/- 0.000000 | 通过 |

## 构建与运行

- 同步前：`llama-cli`、`llama-perplexity`、`llama-quantize` 编译，原始模型检查，纯 Q8 量化与类型检查，两组冒烟、PPL 和参考 logits 全部通过。
- 同步后：相同三目标重新编译、从同一 BF16 模型重新量化、两组冒烟、PPL、KL 与两次指标比较全部通过。
- 正式验证共 18 项，18 项 passed；配置摘要 `8a84d02f79a453ff00302680067f5895e6838bc25c29898218aef97fb3fe5a21`，候选摘要 `a876d4f17b7cc0ef9ceeeff56700e6faedff0fdcfc4e0995a0cbac7b06ff64ee`。
- v1 的 batch API 编译失败和 v2 的 KL 日志流比较失败均保留在各自验证目录；它们不属于最终候选的通过结果。

证据位于 `$SYNC_WORK/baseline/` 与 `$SYNC_WORK/run/resolutions-v3/validation-1/`。本轮范围不覆盖完整模型/量化/硬件开关矩阵、视觉 E2E、vision-perplexity 运行测试或完整官方全关等价验证。
