# 同步前后精度对照：20260916 / e13469a

关联日志：[20260916-e13469a.md](20260916-e13469a.md)。状态：本轮同步验证与接纳已完成，两项 KL 超限经用户授权例外放行。原始自动验证保留 `failed` 判定，最终接纳结论为通过（含本次 KL 例外）。

## 固定配置

- 同步前内部 L：`a1229ff72bea638bed36a80921fe143a9dfed88e`；同步后：官方 U `e13469a323147aed0c93f5b4efde10fcc379e977` 加 REEX 迁移，方案包 `resolutions-v5`。
- 模型：`Qwen3.5-0.8B-BF16.gguf`；数据：`wiki.test.raw`。模型与数据相同，前后各用对应新编译量化器生成 `Q8_0_64 --pure`。
- 参数：`-c 4096 --chunks 8 -b 2048 -ub 512 -t 8 -ngl 99`，普通 prefill PPL。冒烟 prompt 为 `The capital of France is`，32 tokens、seed=42、temp=0、`-st --simple-io --no-jinja`。
- 硬件：RTX 5090 32GB，CUDA arch 120，驱动 580.142；镜像 `rx-met-build-env:deps-v1-cu130`，CUDA 13.0.88、GCC 13、CMake 3.28.3、Ninja、Release。
- 镜像固定 ID：`sha256:99207940fb369cae15f3b122d0eaeef3947f13213d6dfbe40a5be138615de808`。
- 编译开启 Q64、REEX LUT、LUT_SFU、BF16_SCALE、BF16_PIPELINE、GDN_STEP_BF16、SAGE_A8W8；文本 Sage 运行时仍需 `LLAMA_REEX_SAGE_A8W8=1`，本次模型评测命令未设置该开关，不能声明 Sage 模型 E2E 已验证；TurboQuant、SageVision、LINEAR_ATTN_FIXED_SIM、`GGML_REEX_LUT_DIV_HIGH_PRECISION` 等保持本轮冻结的关闭状态。完整显式开关保存在 `$SYNC_RUN/session.json`。

输入 SHA256：

| 输入 | SHA256 |
| --- | --- |
| BF16 模型 | `cedf89af31c9041b601fa58303285bc46d99c51baee1b13f5e919626ca526ee5` |
| 数据 | `bfe9eb16ab9987fb88bde4ea9a30a00f2a45db01dfc14bad78d05325789c4f12` |
| BF16 基线 logits | `5782cf598bb816a5363a1071b618790910c589357be412bea812be71a7ce3370` |
| Q8 基线 logits | `8ac9876332c65e36a05d441d103d29581ff0a87821dc8c8d86ebaf27de8dfd11` |
| 前后新生成的纯 Q8 GGUF（相同） | `511e2c3e6592cde19df42906fc7fd0eb64f78a9d7ec475cc8296e22f41350723` |

Q8 GGUF 经核对包含 205 个 Q8_0_64 张量、115 个 F32 张量，无其他量化类型混入；token embedding 为 Q8_0_64。

## 测量口径与结果

PPL 取各自普通评测的 `Final estimate`。KL 方向为 `D_KL(P_baseline || P_candidate)`：候选 BF16 读取同步前 BF16 logits，候选 Q8 读取同步前 Q8 logits；不是基线自比、Q8 对 BF16 或两个 KL 相减。

默认门限仍为 PPL 相对增幅 ≤1%、Mean KL ≤0.001；缓存近似负估计按绝对值容差判断。本次仅豁免下列两项已测 KL 超限。

| 模型 | 同步前 PPL | 同步后 PPL | PPL 相对变化 | 候选对对应基线 Mean KL | 判定 |
| --- | --- | --- | --- | --- | --- |
| BF16 | 15.6924 ± 0.36988 | 15.6841 ± 0.36975 | -0.052892% | 0.001166 ± 0.000014 | PPL 通过；KL 本次例外放行 |
| Q8_0_64 --pure | 15.7232 ± 0.37028 | 15.7281 ± 0.37029 | +0.031164% | 0.002911 ± 0.000026 | PPL 通过；KL 本次例外放行 |

## 构建、运行与公式验证

- 同步前编译 cli/perplexity/quantize、量化、两组冒烟、两组 PPL/基线 logits：通过。
- 同步后编译、重新量化、两组冒烟、PPL/KL 命令运行、Sage backend/quantize 测试源码语法检查、转换器 Python AST 检查：通过。
- 正式验证共 17 项，15 项通过；`metrics-original` / `metrics-q8` 各因 KL 超限返回失败，两组 PPL 分量通过。原始配置、退出码与日志保留。
- GDN 数学参考：原生 CPU、REEX CPU、REEX CUDA 各 40 组通过，覆盖零/小/普通幅值、5 种宽度、2 种 epsilon、连续/非连续四维视图、F32/BF16 输出。最大相对 L2 误差（含 BF16）约 0.002410。旧公式负对照 40 组均被拒绝。
- 诊断性恢复旧 GDN helper 的 v4，BF16/Q8 PPL 回到 15.6924/15.7232，KL 均为 -0.000015（缓存估计误差，原值保留）。该对照证明归一化重写是本轮观测漂移的来源，不单独证明全部漂移来自 epsilon。

正确公式通过独立测试，两组 PPL 未明显退化，且旧基线包含已知 GDN 归一化错误，因此用户授权本次 KL 例外放行。例外绑定 v5 的内容与结果摘要，不适用于未来同步；详细授权和范围见关联日志。

证据根 `$SYNC_RUN` 的定位见关联日志。结果位于 `run/resolutions-v5/validation-1/{result.json,metrics-original/result.json,metrics-q8/result.json}`；原始逐步命令和日志在该目录的 `artifacts/`；同步前证据在 `baseline/`；原生 CPU 对照在 `gdn-native-v5-root/`。本轮不代表完整模型、量化、硬件开关矩阵或视觉模型 E2E 已通过。
