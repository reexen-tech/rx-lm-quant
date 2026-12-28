# REEX 相对官方 llama.cpp 的变更清单

当前官方基线：`ggml-org/llama.cpp@7635c1fd4ea1183536bbefe7bf1f2d5aafafdad9`（与 manifest 一致）。

本轮已完成同步、验证和接纳，18 项必测检查全部通过，无质量例外。见 [本期日志](official-merge-log/20261228-7635c1f.md) 和 [精度表](official-merge-log/20261228-7635c1f-quality-compare.md)。

只记录**当前树**相对官方多了什么、改了什么。某次合入过程见 [official-merge-log/](official-merge-log/README.md)；以后怎么再合见 [sync.md](sync.md)。Q64 文件级清单和内核细节见 [REEX_Q64_CHANGES.md](REEX_Q64_CHANGES.md)，这里只讲模块职责和接缝。

本目录嵌在 `rx-lm-quant` 中，没有独立官方 Git 历史，不能 `git merge upstream/main`。机器可读基线见 [official-baseline.json](official-merge-log/official-baseline.json)，与本文及同步日志保持一致。

## 本轮迁移说明

本轮从官方 `7df8b87` 同步至 `7635c1fd4ea1183536bbefe7bf1f2d5aafafdad9`，内部起点为 `9e14d8a20b40d56f6a5410351d2cc659ebb0cb48`。正式门禁覆盖 RTX 6000D 上 Qwen2.5-0.5B 的 BF16 和纯 Q8_0_64。交付后的修复及 Qwen3.5、GLM-ASR 和 CUDA 对照见[扩展回归](official-merge-log/20261228-7635c1f-expanded.md)。

- 计算图使用上游权重缩放接口和 MoE 缓存分发，保留 BF16 舍入与回调。行索引 KV、显式缩放和索引偏置使用上游路径，Sage 元数据与 InnerQ 逆缩放保留在对应路径。
- CUDA 数学、架构、上下文和规约头已拆分。Q16_0 使用新的专家分块描述。启用 `GGML_REEX_LUT` 时，MMA 注意力保持 K/V 原始遍历顺序，避免运行最大值的更新顺序改变查表 softmax 结果。其他构建沿用上游块轮转。
- GDN 复用逐行预计算门值，保留状态更新和注意力输出的 BF16 舍入、LUT 与定点仿真分发。`build_rs` 对 BF16 缓存使用 `get_rows` 输出的 F32 状态。非融合 GDN 在 Q/K 头数少于 V 时按 V 头数循环展开，融合和回放路径沿用上游映射。
- 多模态加载、计算图和执行分别迁至 `mtmd-model.cpp`、`mtmd-graph.cpp` 和 `mtmd-subcontext.cpp`。GLM-ASR 保留有效帧数、输出裁剪和配对解码器的 R1。视觉路径保留逐张量计划、输入补齐和 Sage 标记。
- Q16_0 和 Sage Vision 测试迁至 `tests/test-backend-ops/`。Q16_0 保留旧编号和专用 A16W16 路径，跳过通用 MMVQ，不列入专项回归。通用量化测试按 `ggml_row_size` 分配含缩放数据的整行空间。

---

## 修改规则

往官方树上加能力时按下面做。目标是：原生运行时扩展关闭后与官方等价，未选择新离线策略时保持既有行为，并能在下次合官方时按标记移植增量。隔离方式按代码实际参与的执行路径确定，不只看文件名、语言或「离线」标签。

**1. 原生运行时扩展必须有编译开关，离线工具按入口和产物隔离。** 新增 kernel、算子、数值/精度路径、计算图、模型加载或运行时预处理等原生能力，在 `ggml/CMakeLists.txt` 或根 `CMakeLists.txt` 登记选项，默认 OFF。即使新图只由特定模型架构触发，原生实现仍受此规则约束。产品例外默认 ON：`GGML_USE_REEX_Q64`、`GGML_REEX_LUT`、`GGML_REEX_LUT_SFU`、`GGML_REEX_LUT_SFU_TANH`、`GGML_REEX_LUT_DIV_HIGH_PRECISION`、`GGML_REEX_BF16_PIPELINE`、`GGML_REEX_GDN_STEP_BF16`、`GGML_REEX_BF16_SCALE`、`REEX_SAGE_A8W8`；本规则不改变这些既有默认值。实现、头文件、注册/分发和 CMake 源文件列表都由对应开关控制。关闭后须能编译、原生运行时与官方等价，不得把 `reex` / `REEX` 符号或行为泄漏到关闭后的官方执行路径。

| 变更范围 | 隔离要求 | 默认行为与验收 |
| --- | --- | --- |
| 编译进原生运行时的计算、加载、分发或预处理扩展 | 默认 OFF 的编译开关；必要时另加运行时参数 | 开关关闭后与官方等价，既有产品例外另列 |
| 仅增加 CLI/评测流程，未新增或替换共享原生运行路径 | 可通过默认关闭的参数或独立命令选择，无需为流程额外增加 CMake 宏 | 未选择时沿用原行为；不能借此绕过上一行的要求 |
| 纯离线 Python、转换/量化/校准脚本、模型 adapter | 不要求 CMake 开关；通过独立入口、显式参数或精确的新模型架构选择 | 不覆盖旧注册、不隐式改变既有输入的格式/精度策略；检查生成产物与基线 |
| 独立 C++ 离线工具 | 可用默认 OFF 的 target 构建选项控制工具及额外依赖，无需逐函数再包宏 | 未构建/未运行时不改变推理；若同时修改共享原生运行路径，相关修改仍按第一行处理 |

纯 Python 的运行时逻辑也须隔离新行为，但不因其在运行时执行就引入无效的 CMake 宏。离线工具若在导入或调用时修改全局数值设置、运行时依赖或共享注册，其影响须按实际执行范围评估。

新精度、格式或量化策略改变既有离线行为时，应显式选择并保持兼容入口。修复已确认的错误不要求永久保留错误默认值，也不机械新增开关；须说明影响、提供修复前后回归，失效受影响缓存并重建相应产物和基线，见规则 8。

**2. 能新建文件就新建，放到** `reex/`**。** 算法、表、kernel、工具、测试不要摊进官方 `.c/.cu`。按层放：

| 层                 | 目录                                                                                           |
| ------------------ | ---------------------------------------------------------------------------------------------- |
| 公共头 / 表        | `ggml/include/reex/`、`ggml/include/ggml-reex-*.h`                                         |
| CPU                | `ggml/src/ggml-cpu/reex/`                                                                    |
| CUDA               | `ggml/src/ggml-cuda/reex/`                                                                   |
| llama 上层         | `src/reex/`、`src/llama-reex-*.h`                                                          |
| 工具 / 测试 / 文档 / 技能 | `tools/reex*`、`tests/reex/`、`docs/reex/`、`scripts/reex/`、`skills/reex/` |
| Python 量化包      | 根目录`llm_quant/`、`vision_quant/`（与官方转换器并列，不进 `reex/`）                    |

文件名用 `reex_*` 或 `ggml-reex-*`。原生运行时新文件在对应 `CMakeLists.txt` 中按能力开关加入编译；独立原生工具按 target 控制。Python/脚本不需要为此增加 CMake 登记或伪宏。

**3. 只有必须和官方源码耦合时才改官方文件。** **接缝**：类型表、op 分发、`supports_op`、计算图、CLI、量化/加载。接缝尽量短，官方文件里只留 include、表项、`#ifdef` 分支、一次函数调用；大块逻辑放回 `reex/`。

**4. 接缝必须有成对标记，注释写清改了什么。** 推荐：

```c
// === REEX BEGIN: 一句话说明这段接什么 ===
#ifdef GGML_USE_REEX_Q64
    ...
#endif
// === REEX END ===
```

模块多时用 `REEX` / `REEX_Q64` / `REEX_TURBOQUANT` 区分。BEGIN 和 END 必须成对；Python 和无需编译开关的离线接缝也要标记，但不要求添加 `#ifdef`。不要只改官方代码不打标记。合官方时以目标官方为底稿，再按这些块移植。

**5. 热路径替换写在调用点，不要新造通用包装。** 例如 LUT：每个 `expf`/`rsqrtf` 用 `#ifdef GGML_REEX_LUT` 直接调 `ggml_*_lut_*_REEX`，`#else` 走 native。不要再加一层 `GGML_EXPF` / `REEX_CPU_RSQRT` 之类全文件包装。官方已有的接缝宏（如 FATTN 里的 `FATTN_EXPF`）沿用，不另起一套。

**6. 公开 ABI 和类型号。** `include/llama.h` 不增加内部 ftype。TurboQuant / Q64 / Q16_0 使用 500–530 私有号段，其中 `Q16_0=530`；具体分段见下表，C / 私有 `llama_ftype` / Python 必须同号。`ggml.h` 里占位的 `ggml_type` / `GGML_OP_REEX_WHT` 可以不包 ifdef（关开关时 ID 仍占位），但实现必须包开关。

**7. 改完同步这份清单。** 新模块补「做什么 / 自有文件 / 官方接缝」；只动接缝就更新对应表。开关表、合官方优先文件列表一并改。

**8. 离线产物属于评测和使用合同。** 离线源码不参与推理、且模型文件、运行时、输入和配置都保持冻结时，单独修改离线源码不会自行改变该模型的数值路径。重新转换/量化/校准后，张量映射、dtype、量化 scale/布局、tokenizer、processor 或元数据可能变化，必须重新验证，不能宣称「离线改动不影响基线」。

- 比较运行时变更时使用冻结的模型与数据；比较转换/量化变更时从相同源模型和数据独立生成候选，保留原基线，分别报告产物和数值差异，不能混用两种口径。
- 记录源权重/配置/数据、实际入口及导入模块的代码身份、有效参数、随机设置、格式/schema、tensor/dtype/scale 合同、产物内容 SHA 和配对关系。文件名相同不代表同一产物；纯元数据变化与数值变化应区分说明。
- 未选择新策略的既有输入要有兼容回归；已确认的错误修复按修复后的语义验收并说明旧产物是否需重建。重新生成的产物须验证格式兼容、加载、推理和适用的 PPL/logits 或 ASR 指标。
- 缓存必须覆盖实际实现依赖和产物身份；尚未覆盖时显式失效受影响缓存、使用新输出位置或强制重建，再核验内容 SHA。当前 `hf_convert` 签名没有直接覆盖全部导入的 `conversion/*.py` / `gguf-py`，不能仅以缓存命中代替验证；本规则未宣称该缓存缺口已经修复。

---

## 怎么读这份清单

每个模块分三块：

- **做什么**：相对官方多出来的能力。
- **自有文件**：`reex/`、私有头、内部工具等，合官方时通常整目录保留。
- **官方接缝**：改了哪些官方文件、改的是表项/分发/CLI 还是计算图。合官方时这些是必须手工移植的点。

当前 CMake 默认启用 Q64、REEX LUT、LUT_SFU、BF16_SCALE、BF16_PIPELINE、GDN_STEP_BF16 和文本 SageAttention 编译支持。文本 Sage 的运行时开关仍默认关闭。GEMM / TurboQuant / 视觉 SageAttention / HW dump 默认关闭。历史 Q4/Q8 产品门禁与当前 skill 小模型同步门禁分别见 [MERGE_QUALITY.md](MERGE_QUALITY.md)。扩展回归不改变正式门禁。

---

## 类型编号与公开 ABI

**做什么。** 给内部量化类型留私有数字号段，避免和官方从 43 继续往下加号冲突。公开 `include/llama.h` 的 `llama_ftype` **不增加** Q64 项，保持与官方 ABI 一致。

当前分段：

| 段                  | ID                | 用途                                 |
| ------------------- | ----------------- | ------------------------------------ |
| 官方                | 用到`Q2_0 = 42` | 不得改号                             |
| QServe              | `61–63`        | 内部量化格式                         |
| TurboQuant          | `500–504`      | KV 缓存类型                          |
| 空号                | `505–515`      | 给后续内部类型                       |
| Q64                 | `516–529`      | 权重 block-64；门禁是`516`/`517` |
| Q16_0               | `530`          | 内部 A16W16 定点研究格式              |
| `GGML_TYPE_COUNT` | `531`           | 类型表长度                           |

C/`ggml_type`、私有 `llama_ftype`、Python `GGMLQuantizationType` / `LlamaFileType` 必须同号。旧 REEX 数字编号（曾用 240 段）不兼容，必须重生成 GGUF。

**自有文件。**

- `src/llama-reex-ftype.h`：Q64 的 `LLAMA_FTYPE_MOSTLY_*` 常量，值为 516–529。

**官方接缝。**

- `ggml/include/ggml.h`：`ggml_type` 保留 TurboQuant 500–504、Q64 516–529 与 Q16_0 530，`GGML_TYPE_COUNT` 为 531；`ggml_op` 增加 `GGML_OP_REEX_WHT`（WHT 图节点，实现由 `REEX_TURBOQUANT` 编译）。这两处枚举**不包 ifdef**，关开关时 ID 仍占位。
- `gguf-py/gguf/constants.py`、`gguf-py/gguf/quants.py`、`gguf-py/tests/test_quants.py`：Python 侧类型、块大小、Q4_0_64 参考量化。
- `include/llama.h`：无 Q64 ftype。上层用私有头，不要把内部号写进公开 ABI。

---

## Q64 权重量化

**做什么。** 对齐硬件的 block-64 权重量化。Legacy 每块 64 元素；K-quant 超块 256、子块 64。对称类型按二进制补码存权重（不再 `q − mid`）。CUDA 上这些类型不走官方 MMQ，而是强制 MMVQ，并让激活 scale 与 CPU 对齐（legacy 每 64、K-quant 每 256），换吞吐换数值一致。`GGML_REEX_BF16_SCALE` 同时控制 Legacy 权重 scale 和 CUDA MMVQ 激活 staging 的 `d/s`：关时均按 FP16，开时均按 BF16 RNE；两个官方布局兼容的 `block_q8_1` 继续共享一个 64 元素 `d`，不增加类型或改变缓冲区 / GGUF ABI。

视觉 strict enforcement 以 GGUF 的 `vision-quant-plan` 为准。Loader 校验
`reex.vision.quant.*` policy 和完整 tensor arrays 与实际 GGUF 的名称、类型及
logical/stored shape 一致，再在 plan 选中的实际 Q8/Q4 weight tensor 上设置
`GGML_TENSOR_FLAG_REEX_VISION_Q64`。CUDA strict classifier 检查这个 flag 和
量化类型，不再使用固定 Qwen tensor 名单、四套旧 contract 或全局 registry。
量化 tensor 的集合和计数由当前 plan 决定，padding 也按逐 tensor 维度处理。
这些 strict Q64 张量正常时必须走 MMVQ；padding 清理冲突、激活非 F32 或
输出非 F32 时记录 fallback 后立即 abort，禁止静默退到 cuBLAS。其他普通
Q64 tensor 不计入 strict 统计或 activation trace。

门禁：`Q4_0_64`、`Q8_0_64`。可选环境变量 `REEX_Q64_PSUM_BITS` 截断整数 Psum，模拟有限位宽。`LLAMA_REEX_Q64_TRACE` 只控制 typed strict dispatch/fallback 日志和一次 activation sample；Q8/Q4 strict hit 的 hits/unique/fallbacks 统计不依赖该变量。统计 API 为 `ggml_reex_cuda_reset_q64_w8a8_stats`、`ggml_reex_cuda_get_q64_w8a8_{hits,unique_hits,fallbacks}`；这些旧 `w8a8` 名称为 ABI 兼容保留，实际同时统计 typed Q8 与 Q4。hit/fallback 计数、unique/log 集合、activation sample claim 和 reset 在同一 mutex 下更新，reset 同时清除日志去重和 activation sampled 状态。hits/fallbacks getter 是无锁 atomic 瞬时读，和并发 reset 之间不承诺跨 getter 的线性一致快照。activation sample 仅为 host diagnostic，BF16 RNE/NaN quieting 和 `roundf` 语义镜像 CUDA staging kernel，不参与计算结果。

**自有文件。**

- 块格式 / 参考量化：`ggml/include/reex/ggml-reex-q64*.h`、`ggml/src/ggml-reex-q64.c`
- CPU `from_float` / `vec_dot`：`ggml/src/ggml-cpu/reex/reex_q64_quants.*`
- CUDA 反量化、MMVQ、get_rows、激活量化：`ggml/src/ggml-cuda/reex/reex_q64_*.cuh`；其中 `reex_q64_activation.cuh` 私有解释 staging 的 16-bit `d/s`
- Strict classifier / dispatch 统计与诊断：`ggml/src/ggml-cuda/reex/reex_q64_strict_dispatch.h`、`reex_q64_strict_trace.h`、`reex_cuda_trace.cuh`、`reex_cuda_trace.cu`
- MMQ 模板实例仍编译、热路径不用：`ggml/src/ggml-cuda/template-instances/mmq-instance-q*_64.cu`
- HW dump（默认关）：`ggml/include/reex/ggml-reex-q64-hw-dump.h`、`ggml/src/ggml-reex-q64-hw-dump.c`、`ggml/src/ggml-cuda/reex/reex_q64_hw_dump.*`
- 回归测试：`tests/reex/src/test-reex-q64-activation-scale.cpp`（公开 `ggml_mul_mat`，CPU Q64 路径对照 CUDA decode / prefill）
- Strict host 测试：`tests/reex/src/test-reex-q64-strict-dispatch.cpp`（带 flag 的 Q8/Q4 正例、缺 flag 或错类型反例、普通 Q64 排除、trace 环境变量与 reset/unique 统计）

逐文件职责见 [REEX_Q64_CHANGES.md](REEX_Q64_CHANGES.md)。

**官方接缝。**

| 层              | 文件                                                                                                                                                                                         | 耦什么                                                                          |
| --------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| 类型表          | `ggml/src/ggml.c`                                                                                                                                                                          | `type_traits` 的 blck_size / to_float；`ggml_quantize_chunk` 按类型分发     |
| 校验            | `ggml/src/ggml-quants.c`                                                                                                                                                                   | `validate_row_data`；`GGML_REEX_BF16_SCALE` 时 Legacy scale 按 BF16 解释    |
| CPU 后端        | `ggml/src/ggml-cpu/ggml-cpu.c`                                                                                                                                                             | `type_traits_cpu`：`from_float` / `vec_dot` / `vec_dot_type`            |
| CPU 算子        | `ggml/src/ggml-cpu/ops.cpp`                                                                                                                                                                | `GET_ROWS` 增加 Q64 分支                                                      |
| CUDA 类型元数据 | `ggml/src/ggml-cuda/common.cuh`                                                                                                                                                            | qk / qr / qi                                                                    |
| CUDA 反量化     | `ggml/src/ggml-cuda/convert.cu`                                                                                                                                                            | `to_fp16` / `to_fp32`                                                       |
| CUDA gather     | `ggml/src/ggml-cuda/getrows.cu`                                                                                                                                                            | `get_rows` 分发                                                               |
| CUDA MMVQ       | `ggml/src/ggml-cuda/mmvq.cu`                                                                                                                                                               | kernel 表、激活量化器、大 batch 按 ≤8 列切块；strict activation diagnostic；可选 HW dump |
| CUDA MMQ        | `ggml/src/ggml-cuda/mmq.cu`、`mmq.cuh`                                                                                                                                                   | 表项仍在；Q64 热路径被`ggml-cuda.cu` 挡住                                     |
| CUDA 调度       | `ggml/src/ggml-cuda/ggml-cuda.cu`                                                                                                                                                          | `supports_op`、`mul_mat` 强制 MMVQ、typed strict Vision Q64 abort/统计接缝、`mul_mat_id` 分块、fusion 对 Q64 关闭 |
| 测试登记        | `tests/reex/CMakeLists.txt`                                                                                                                                                                 | Q64 host classifier；Q64 + CUDA 时激活 scale 回归；Q64 + BF16 scale + CUDA 时 typed strict stats |
| 量化            | `src/llama-quant.cpp`                                                                                                                                                                      | ftype→ggml_type、张量回退仍落在 block-64                                       |
| 加载            | `src/llama-model-loader.cpp`                                                                                                                                                               | ftype 名称与类型映射                                                            |
| CLI             | `tools/quantize/quantize.cpp`                                                                                                                                                              | `llama-quantize` 注册 Q64 格式名                                              |
| 构建            | `ggml/CMakeLists.txt`、`ggml/src/CMakeLists.txt`、`ggml/src/ggml-cpu/CMakeLists.txt`、`ggml/src/ggml-cuda/CMakeLists.txt`、`src/CMakeLists.txt`、`tools/quantize/CMakeLists.txt` | 开关、源文件、宏                                                                |

`include/llama.h` 不改；quantize / loader 通过 `llama-reex-ftype.h` 拿到 ftype 常量。

官方新增 dense/MoE gate/up + GLU 的 MMQ fusion，`ggml_cuda_mmq_fusion_supported`
只允许 `Q4_K`、`Q5_K`、`Q6_K`、`Q8_0`、`IQ4_XS`。私有 Q64、Q16、QServe 和
TurboQuant 不加入该白名单；Q64 继续强制 MMVQ，Q64/Q16/QServe 也不进入
MMVQ fusion。官方匹配器保留 hint、precision、padding、fallback 和 tiling 条件；
融合 GLU 经 `ggml_cuda_op_glu_single` 复用现有 REEX SiLU/GELU/SwiGLU 数学入口。

---

## TurboQuant KV 压缩

**做什么。** 把 K/V cache 压成内部类型：K 用 `TQ_K3`（3-bit + 块 WHT），V 用 `TQ_V2` / `TQ_V4` / `TQ_V_POLAR2` / `TQ_V_POLAR4`。写 cache 前对 K 做 WHT；读 attention 时对 Q 做同组 WHT，使 `<WHT(Q), WHT(K)> = <Q,K>`。可选 InnerQ：按通道 EMA 方差得到 `scale_inv`，在 WHT 前作用到 Q。选用 TQ 的 head_dim 必须为正的 128 倍数；生产 KV 构造器不满足时明确报错，不承诺自动回退官方 cache 类型。

开关 `REEX_TURBOQUANT`，默认 OFF。CLI：官方 `-ctk`/`-ctv` 增加 TQ 类型名，另有 `--tq-key-bits`、`--tq-value-bits`、`--tq-seed`、`--tq-innerq`。

**自有文件。**

- 参考量化（进 `libggml-base`）：`ggml/src/reex_turboquant_quants.h`、`ggml/src/reex_turboquant_quants_ref.c`（不在 `reex/` 子目录，历史位置，CMake 已登记）
- CPU 量化 / WHT / codebook：`ggml/src/ggml-cpu/reex/reex_turboquant_*`
- CUDA 反量化、KV 量化、WHT、FATTN 辅助：`ggml/src/ggml-cuda/reex/reex_turboquant_*`
- FATTN 向量核实例：`ggml/src/ggml-cuda/template-instances/fattn-vec-instance-{f16-tq_v2,tq_k3-tq_*}.cu`
- llama 层：`src/reex/reex_turboquant_layer_spec.*`（按层决定最终 K/V 类型）、`src/reex/reex_turboquant_innerq.*`
- 离线生成常量表：`tools/reex/reex_turboquant_gen_*.cpp` → 写入 `reex_turboquant_wht_signs.inc` 等
- 协议测试：`tests/reex/`、`tests/oracle/`

**官方接缝。**

| 层              | 文件                                                                                  | 耦什么                                                                  |
| --------------- | ------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| 图算子          | `ggml/include/ggml.h`                                                               | `GGML_OP_REEX_WHT`；`ggml_reex_wht()` 仅 `REEX_TURBOQUANT`        |
| 类型表 / 量化   | `ggml/src/ggml.c`                                                                   | TQ traits、`ggml_quantize_chunk`、WHT 节点构造                        |
| CPU             | `ggml/src/ggml-cpu/ggml-cpu.c`、`ops.cpp`                                         | TQ`type_traits_cpu`、`GET_ROWS`、WHT 前向                           |
| CUDA copy       | `ggml/src/ggml-cuda/cpy.cu`                                                         | F32→TQ_* 写 cache                                                      |
| CUDA 调度       | `ggml/src/ggml-cuda/ggml-cuda.cu`                                                   | WHT 进 op switch；TQ 权重`mul_mat` 走 dequant+cuBLAS；`supports_op` |
| CUDA FATTN      | `ggml/src/ggml-cuda/fattn.cu`                                                       | `FATTN_VEC_CASE` 注册 TQ_K3×TQ_V*；类型白名单                        |
| KV 分配 / 读写  | `src/llama-kv-cache.cpp`、`llama-kv-cache.h`、`llama-kv-cache-iswa.*`           | 按层覆盖 cache 类型；WHT 写路径；head_dim 校验；沿用官方 `no_alloc` 参数和 buffer 所有权 |
| 混合模型 memory | `src/llama-memory-hybrid*.cpp/.h`、`src/llama-memory.h/.cpp`                         | 透传 per-layer 类型与 REEX `cparams`；共用 `llama_memory_bufs` 分配/统计 |
| 计算图          | `src/llama-graph.cpp`、`llama-graph.h`                                            | `build_attn` 里对 Q 插 `ggml_reex_wht`；InnerQ `scale_inv`        |
| 上下文          | `src/llama-context.cpp`、`llama-cparams.h`                                        | 启动日志、InnerQ 统计与 freeze                                          |
| CLI             | `common/arg.cpp`、`common/common.h`、`common/common.cpp`                        | KV 类型表、`--tq-*`，环境变量 `REEX_TQ_*`                           |
| 构建            | 根`CMakeLists.txt`、`ggml/CMakeLists.txt`、`src/CMakeLists.txt`、CUDA/CPU CMake | 宏与源文件                                                              |

`ggml_cuda_reex_can_use_fattn_vector_kernel`（`fattn-policy.h`）目前只被 `tests/reex/src/test-reex-fattn-policy.cpp` 引用，**还没接到** `fattn.cu`。

---

## GDN Q/K 归一化的上游修正

当前实现采用官方 #28068 的 `x / sqrt(sum(x*x) + eps)`，REEX 开启时也采用该语义。旧版 `ggml_l2_norm` 是 `x / max(sqrt(sum(x*x)), eps)`，不符合 GDN 的参考定义；通用 L2 算子的语义保持不变。

- `src/models/models.h` 的 `build_gdn_l2_norm` 使用 `rms_norm(x, eps/n) / sqrt(n)`，GDN 模型调用该 helper。
- CPU `ops.cpp` / CUDA `norm.cu` 的 RMSNorm 继续使用 REEX 除法与 rsqrt LUT；Qwen3.5 的 Q/K 在 F32 归一化完成后按原约定转换 BF16，再进入 GDN。
- 精确算术下 RMS 表达式等价于上述新公式；REEX 近似除法、LUT 和舍入可能产生额外差异。没有为通过旧基线 KL 而恢复旧公式，也没有更改通用 L2 或默认同步门限。本期两项 KL 超限经用户授权单独放行，范围与依据见 [本期日志](official-merge-log/20260916-e13469a.md)；不适用于未来同步。
- `tests/reex/src/test-reex-gdn-norm.cpp` 对真实模型 helper 和通用 L2 分别做独立数学参考检查，覆盖零/小幅值/普通幅值、不同宽度、非连续 Q/K 视图及归一化后 BF16 舍入。可运行 `test-reex-gdn-norm CPU` 或 `test-reex-gdn-norm CUDA0`；算子容差不替代模型 PPL/KL 门禁。

## LUT 激活近似

**做什么。** 用分段线性/二次 LUT 近似 sin/cos/exp/log/silu/sigmoid/rsqrt/sqrt/reciprocal，对齐硬件查表。段数 `GGML_REEX_LUT_SEGMENTS`（16/31/63）。各算子可用 `GGML_REEX_LUT_NATIVE_*` 单独退回 native。默认核心输出先收到 FP16；`GGML_REEX_LUT_FP32_OUTPUT` 保持 FP32。`GGML_REEX_LUT_QUADRATIC_FIT` 选二次表。

开关 `GGML_REEX_LUT`，默认 ON。Q4/Q8 精度门禁关 LUT。

**自有文件。**

- 表数据与配置：`ggml/include/ggml-reex-lut.h`、`ggml/include/reex/ggml-reex-lut-*`
- 初始化：`ggml/src/ggml-reex-lut.cpp`
- CPU 求值：`ggml/src/ggml-cpu/reex/reex_lut*.{h,cpp}`
- CUDA 求值与常数上传：`ggml/src/ggml-cuda/reex/reex_lut.cu`、`reex_lut.cuh`

**官方接缝。**

`GGML_REEX_LUT` 打开时，CPU/CUDA 热路径把对应 SFU 换成 LUT，写法是调用点上的 `#ifdef GGML_REEX_LUT`，直接调 `ggml_*_lut_mixed_fp16_f32_REEX` / `ggml_cuda_*_lut_mixed_fp16_reex`，不开则走 native。各算子仍可用 `GGML_REEX_LUT_NATIVE_*` 单独退回 native。

CPU：

- `unary-ops.cpp`：sigmoid / exp / sqrt / sin / cos / log / expm1 / softplus / xielu / elu / tanh（2·sigmoid(2x)−1）
- `vec.cpp` / `vec.h`：softmax exp、log、silu、sigmoid、exp、elu、div→reciprocal、tanh、GELU-tanh、GELU-quick
- `binary-ops.cpp`：div → reciprocal
- `ops.cpp`：norm/rms_norm/group_norm/l2_norm 的 rsqrt；softmax sinks 的 exp/reciprocal；RoPE yarn 的 log/reciprocal/sin/cos；RoPE `theta_scale` 的 exp(log)；timestep embedding；Flash Attention 的 exp/reciprocal/tanh；SSM / gated delta net 的 exp 与 `rsqrt(S_v)`；dsv4-hc 的 exp/reciprocal；swiglu_oai 的 exp/reciprocal；FWHT 的 rsqrt
- `ggml-cpu.c`：`ggml_cpu_init()` 里先 `ggml_init_trigonometric_lut_REEX()` 再填 GELU 表

CUDA：

- `unary.cu` / `unary.cuh`：silu / sigmoid / exp / sin / cos / log / sqrt / gelu_quick / gelu-tanh / tanh / expm1 / elu / softplus / xielu / silu_back / swiglu_oai（exp+reciprocal）
- `rope.cu`：RoPE sin/cos；`pow(theta_scale, p)` → exp(p·log)；yarn 的 log/reciprocal；fused RMS_NORM+MUL+ROPE 的 rsqrt。MRoPE/IMRoPE 的普通与 `ROPE+VIEW+SET_ROWS` 融合路径共用 theta helper；独立源 `T` / 目标 `D` 模板保留 F32→F16 和 BF16→BF16 实例，按目标类型写出并保留 offset/inplace 语义
- `norm.cu`：rsqrt 与均值/方差除法；REEX LUT/BF16 pipeline 使用官方现有标量 RMSNorm 规约，保持后续 BF16 舍入兼容；两者关闭时沿用上游 float4/寄存器路径。REEX 数学仍在完成 reduction 后接入
- `softmax.cu`：exp、reciprocal
- `fattn-common.cuh` / `fattn-*.cuh`：attention exp / reciprocal；logit_softcap 的 tanh
- `softcap.cu`：tanh
- `ssm-scan.cu`、`gated_delta_net.cu`：exp / log（softplus）；GDN 的 `rsqrt(S_v)`
- `topk-moe.cu`：softmax exp、sigmoid、reciprocal、sqrt(softplus)
- `binbcast.cu`：div → reciprocal
- `tsembd.cu`：exp / log / sin / cos
- `cross-entropy-loss.cu`：exp / log（前向）
- `opt-step-adamw.cu`：sqrt（训练向）
- `dsv4-hc.cu`：exp / reciprocal
- `snake.cu`：sin
- `fwht.cu`：`rsqrt(n)`
- `ggml-cuda.cu`：`ggml_backend_cuda_init` 时 `ggml_cuda_init_trigonometric_lut_REEX(device)`

硬件 LUT 只有 sin/cos、exp、log、reciprocal、rsqrt、sqrt。其余函数在调用点用这六张表组合：sigmoid/silu = exp+reciprocal；tanh = 2·sigmoid(2x)−1；expm1 = exp−1；softplus = log(1+exp)；pow(a,b) = exp(b·log(a))；默认 fast div = mul·reciprocal。DSP SFU 的可选专用 tanh 表见「DSP SFU 专用 tanh LUT」；可选高精度 DIV 见「DSP SFU 高精度 FP32 除法」。

**不能组合、保持 native：** `erf` / GELU-erf（不是这六张表能拼出来的）。ALiBi 的 `get_alibi_slope` 仍是 device `powf`（`common.cuh` 不能 include LUT，会循环依赖）；Qwen3.5 的 `max_bias=0` 会直接返回 1。CUDA RoPE 启动器里一次算出来的 `theta_scale = freq_base^(-2/d)` 仍是 host IEEE；kernel 里按 dim 的 `theta_scale^p` 已走 exp/log。建图立即数 `kq_scale = 1/sqrt(d_head)` 仍是 host 常量。TurboQuant WHT 仍按 golden 用 `1/sqrtf`。

---

## DSP SFU LUT

**做什么。** 同一套 REEX LUT 入口上的**另一套**六原语实现：把 `Program/sfu` 的定点二次插值器（Oberman/Siu，硬件 DSP SFU）接到 `ggml_*_lut_mixed_fp16_f32_REEX` / `ggml_cuda_*_lut_mixed_fp16_reex`。官方热路径的调用点**不改**。产品默认同时开启专用 tanh 表；关闭该子开关时 sigmoid / silu / tanh 才退回 exp+rcp 组合。关 `GGML_REEX_LUT_SFU` 时走上一节的多项式 LUT。

硬件表：exp2 / log2 / sqrt / rsqrt / sin 各 64 项，rcp 128 项。自然 `exp`/`log` 和弧度 `sin`/`cos` 在包装函数里换底（`exp(x)=exp2(x·log2e)`，`log(x)=log2(x)·ln2`，`sin/cos` 先乘 `2/π` 再查 `sin(π/2·x)` 表）。sqrt / rsqrt 按指数奇偶分 even/odd 两张表。

开关 `GGML_REEX_LUT_SFU`，默认 ON，**要求** `GGML_REEX_LUT=ON`。与多项式路径编译期互斥：开 SFU 后不再加载 `ggml-reex-lut-data.h` 的 a/b/c 表，也不走 `GGML_REEX_LUT_SEGMENTS` / `GGML_REEX_LUT_QUADRATIC_FIT` / `GGML_REEX_LUT_FP32_OUTPUT`。各算子 `GGML_REEX_LUT_NATIVE_*` 仍优先，退回 native。

**自有文件。**

- C-model + CUDA device 求值（同一份头）：`ggml/include/reex/ggml-reex-sfu-lut.h`
- Host 系数表（从 `Program/sfu/lut/*.txt` 生成）：`ggml/include/reex/ggml-reex-sfu-lut-data.h`

**官方接缝。**

不新增 op 分发。只在已有 LUT 包装里加 `#elif defined(GGML_REEX_LUT_SFU)`，改调 `ggml_reex_sfu_expf` / `logf` / `rcpf` / `sqrtf` / `rsqrtf` / `sinf` / `cosf`：

- CPU：`ggml/src/ggml-cpu/reex/reex_lut.cpp`（sin/cos）、`reex_lut_direct.cpp`（exp）、`reex_lut_normalized.cpp`（sqrt/log/rcp/rsqrt）
- CUDA：`ggml/src/ggml-cuda/reex/reex_lut.cuh`（同样六个包装）
- 表定义与上传：`ggml/src/ggml-cuda/unary.cu` 在 `GGML_REEX_SFU_LUT_DEFINE` 下实例化 `__constant__` 表；`ggml_cuda_init_trigonometric_lut_REEX` 里 `cudaMemcpyToSymbol` 拷 exp2/log2/rcp/sqrt_{even,odd}/rsqrt_{even,odd}/sin。开 SFU 时跳过多项式 `GGML_CUDA_REEX_COPY_TABLE`
- CMake：`ggml/CMakeLists.txt` 登记选项与 `GGML_REEX_LUT` / `GGML_REEX_LUT_SFU` 依赖；CPU/CUDA CMake 给对应 target 加宏

编译：`-DGGML_REEX_LUT=ON -DGGML_REEX_LUT_SFU=ON`。

---

## DSP SFU 专用 tanh LUT

**做什么。** 在已开 DSP SFU LUT 的前提下，给 tanh 加近/远两张定点二次表；sigmoid 由 tanh 仿射得到，不再走 exp+rcp 组合。关本开关时 SFU 路径仍用上一节的组合，可直接做 compose vs dedicated 对照。多项式 LUT 路径没有这张表。

数据通路对齐 `Program/sfu`：

- 硬件原语只有 tanh；`sigmoid(x)=(tanh(x/2)+1)/2`。Filter 把指数减 1 得到 `x/2`；Compose 在定点做 `Y = sign ? (1−P)>>1 : (1+P)>>1`，`1_fix=1<<26`。
- 奇函数：`tanh(-x)=-tanh(x)`。`|x|≥8` 饱和到 ±1；sigmoid `|x|≥16` 饱和到 0/1。
- Bank A tanh-near：`[0, 0.5)`，64 段线性，编码 `2z∈[0,1)`，与 SIN 分数相同。
- Bank B tanh-far：`[0.5, 8)`，4 octaves × 32 = 128 段。`index_B = 0x80 | ((exp-126)<<5) | mant[22:18]`，`xl=mant[17:1]`。
- 插值参数与 SIN 相同：`{m=6, signs=+ + −, exps=0,1,1}`。
- 系数来自 `Program/sfu/lut/tanh-near-coeffs.txt`（64）和 `tanh-far-coeffs.txt`（128），LS fit `SCALE=1<<26`。

开关 `GGML_REEX_LUT_SFU_TANH`，默认 ON。要求 `GGML_REEX_LUT=ON`、`GGML_REEX_LUT_SFU=ON`。只开本开关、不开 SFU 会 cmake 报错。

**自有文件。**

不新增独立 `.cu/.cpp`。求值与六原语共用同一份头，整段包在 `#ifdef GGML_REEX_LUT_SFU_TANH`：

- 求值：`ggml/include/reex/ggml-reex-sfu-lut.h`（`TANH=7` / `SIGMOID=8`、filter / range-reduce / LUT / compose、`ggml_reex_sfu_tanhf` / `sigmoidf`）
- 系数表：`ggml/include/reex/ggml-reex-sfu-lut-data.h` 的 `ggml_reex_sfu_tanh_near_lut[64]`、`ggml_reex_sfu_tanh_far_lut[128]`
- Host smoke：`tests/reex/src/test-reex-sfu-tanh.cpp`（仅本开关打开时编译）

**官方接缝。**

不新增 op 分发。CPU/CUDA 已有 sigmoid/tanh helper 在宏下改调专用表；silu 仍是 `x*sigmoid`。GELU-quick / GELU-tanh / FlashAttention `logit_softcap` / `softcap` 已走同一对 helper，会一起切。

- CPU：`ggml/src/ggml-cpu/reex/reex_lut_direct.cpp` 的 `ggml_sigmoid_lut_*` / `ggml_tanh_lut_*`
- CUDA：`ggml/src/ggml-cuda/reex/reex_lut.cuh` 同样改 helper；`unary.cu` 在 `ggml_cuda_init_trigonometric_lut_REEX` 里 `cudaMemcpyToSymbol` 拷 tanh_near / tanh_far
- CMake：`ggml/CMakeLists.txt` 选项与依赖检查；CPU/CUDA CMake 给 target 加 `GGML_REEX_LUT_SFU_TANH`；`tests/reex/CMakeLists.txt` 登记 smoke

**用法。** 换表必须重编。CPU 与 CUDA 同一套开关。三档对照：

```bash
# 1) native（关 LUT）
cmake -B build_nolut -DGGML_CUDA=ON -DGGML_USE_REEX_Q64=ON -DGGML_REEX_LUT=OFF
cmake --build build_nolut --config Release -j

# 2) DSP SFU，sigmoid/silu/tanh 仍是 exp+rcp 组合（对照臂）
cmake -B build_sfu -DGGML_CUDA=ON \
  -DGGML_USE_REEX_Q64=ON \
  -DGGML_REEX_LUT=ON \
  -DGGML_REEX_LUT_SFU=ON \
  -DGGML_REEX_LUT_SFU_TANH=OFF
cmake --build build_sfu --config Release -j

# 3) DSP SFU + 专用 tanh 表
cmake -B build_sfu_tanh -DGGML_CUDA=ON \
  -DGGML_USE_REEX_Q64=ON \
  -DGGML_REEX_LUT=ON \
  -DGGML_REEX_LUT_SFU=ON \
  -DGGML_REEX_LUT_SFU_TANH=ON \
  -DLLAMA_BUILD_TESTS=ON
cmake --build build_sfu_tanh --config Release -j
```

打开 `-DGGML_REEX_LUT_SFU_TANH=ON` 之后：

- `tanh` 查近/远表；`sigmoid(x)=(tanh(x/2)+1)/2`；`silu(x)=x*sigmoid(x)`。
- GELU-quick、GELU-tanh、FlashAttention `logit_softcap` / `softcap` 共用 helper，一并切到专用表。
- 只开 `GGML_REEX_LUT`、不开 `GGML_REEX_LUT_SFU` 时没有这张表，仍是多项式 LUT 的 exp+rcp 组合。
- Host smoke：`./build_sfu_tanh/bin/test-reex-sfu-tanh`。

Qwen3.5-35B-A3B 的 FFN/GDN 用 silu + sigmoid，不走 GELU / logit_softcap。

---

## DSP SFU 高精度 FP32 除法

**做什么。** 在固定 DSP SFU reciprocal seed 后做一次 Newton-Raphson，再通过整数 RNE pack 和精确相邻中点比较得到完整 FP32 范围的 RN（nearest-even）商。有限数据通路不执行 native divide：

```text
classify/normalize -> DSP SFU RCP -> NR1(2*FMA.RN) -> MUL.RN
                   -> exponent restore/RNE pack -> exact neighbor select once
                   -> special/sign mux
```

开关 `GGML_REEX_LUT_DIV_HIGH_PRECISION`，默认 ON。要求 `GGML_REEX_LUT=ON`、`GGML_REEX_LUT_SFU=ON`，并禁止 `GGML_REEX_LUT_NATIVE_RECIPROCAL=ON`。关高精度开关时统一 DIV 入口保持原有 `numerator * selected_reciprocal_LUT(denominator)`，因此可直接做 fast/high 对照。

**自有文件。**

- 共享 CPU/CUDA 硬件算术核心：`ggml/include/reex/ggml-reex-sfu-div.h`
- CPU 窄入口：`ggml/src/ggml-cpu/reex/reex_div.{h,cpp}`，函数 `ggml_div_lut_f32_REEX(a,b)`
- CUDA device 窄入口：`ggml/src/ggml-cuda/reex/reex_div.cuh`，函数 `ggml_cuda_div_reex(a,b)`
- 设计文档（方案、单算子实验、端到端实验）：`docs/reex/DSP_SFU_HIGH_PRECISION_DIVISION_E2E.md`

这两个 DIV 函数是该算法必须同时接收 numerator/denominator 的私有窄入口，不是替代官方数学 API 的通用宏。官方调用点仍显式保留 `#ifdef GGML_REEX_LUT` / native 分支；复杂 classify/NR/pack/exact-select 不复制到官方文件。

**官方接缝。**

- 图/向量 DIV：CPU `binary-ops.cpp`、`vec.h`；CUDA `binbcast.cu`
- CPU 模型商：`ops.cpp` 的 mean、Norm/GroupNorm/RMSNorm、softmax、FlashAttention、DSV4、SwiGLU-OAI；`vec.cpp` 的 cvar；`reex_lut_direct.cpp` 的 sigmoid
- CUDA 模型商：`mean.cu`、`reduce_rows.cuh`、`norm.cu`、`rope.cu`、`softmax.cu`、`unary.cuh`、`topk-moe.cu`、`dsv4-hc.cu`、`fattn-common.cuh`、`fattn-vec.cuh`、`fattn-tile.cuh`、`fattn-mma-f16.cuh`
- 构建：`ggml/CMakeLists.txt` 做依赖/冲突检查；CPU/CUDA CMake 登记源文件和 compile definition
- 测试：`tests/reex/src/test-reex-div-precision.cpp` 的 `production` 模式把测试 adapter、真实 CPU/CUDA `GGML_OP_DIV` 与 production helper 做位级比对

只替换 `GGML_OP_DIV` 不足：Qwen3.5-9B 主图没有显式 DIV，softmax/FATTN/sigmoid/RMSNorm 在 kernel 内形成商；Qwen3.5-35B-A3B 的 MoE DIV 会被 CUDA top-k fusion 消费。因此 fusion 和 kernel 内每个最终 numerator 都必须接 DIV 入口。高精度模式不能只算一个 NR reciprocal 后广播乘法，因为正确 RN 的 exact-select 依赖具体 numerator；硬件可以共享 denominator 的 classify/SFU/NR 状态，但每个 numerator 仍需独立 candidate pack 和相邻中点选择。

明确边界：host 建图/launch 常量和关闭的量化 scale 路径仍保留 native `/`；RoPE/YaRN 的 optional device ratio 已接 helper，并在没有 frequency-factor tensor 时旁路恒等 `/1`。整数 shape/stride/index 除法不属于 FP32 divider。两个指定 Qwen3.5 在本轮 BF16/default-RoPE 配置下的 device model-quotient 已接入，但不能外推为全项目所有 float `/` 已替换。

---

## REEX GEMM

**做什么。** 实验性 W4（官方 `Q4_K`）× 激活 GEMM，激活可选 Q8 / Q16 / FLOAT（`GGML_REEX_GEMM_ACTIVATION`）。用来对照硬件整数 GEMM，不是 Q64 产品路径。与 `GGML_CPU_REPACK` 互斥。

开关 `GGML_REEX_GEMM`，默认 OFF。

**自有文件。**

- CPU：`ggml/src/ggml-cpu/reex/reex_gemm_cpu.*`（Q16/FLOAT vec_dot；Q8 主要是对照接口，CPU 主分发仍用官方 `Q4_K×Q8_K`）
- CUDA：`ggml/src/ggml-cuda/reex/reex_gemm_cuda.*`、`reex_dispatch.cuh`（层过滤、是否走 Q16 matmul）
- 相关 trace：`reex_cuda_trace.*`、`reex_q16_trace.*`

**官方接缝。**

- `ggml/src/ggml-cuda/ggml-cuda.cu`：`ggml_cuda_mul_mat` / `mul_mat_id` 在官方 MMVQ/MMQ/cuBLAS 之前，若 `GGML_USE_REEX_GEMM_CUDA` 且激活为 Q16，可改走 `ggml_cuda_mul_mat_reex_q16`。
- `ggml/src/ggml-cpu/ggml-cpu.c`：include GEMM 头；`Q4_K` 的 `vec_dot` **仍指向官方** `ggml_vec_dot_q4_K_q8_K`。CPU GEMM 函数给测试/对照，没有替换官方 CPU matmul 分发。
- CMake：`ggml/CMakeLists.txt` 选项与互斥检查；CPU/CUDA CMake 登记源文件。

---

## BF16 层间总线

**做什么。** 让层间激活用 BF16 走，进官方 matmul 前再 cast 回 F32，并保住 stride。

开关 `GGML_REEX_BF16_PIPELINE`，默认 ON。

**自有文件。** 无独立目录；逻辑写在官方 CUDA / 计算图里。

**官方接缝。**

- `ggml/src/ggml-cuda/ggml-cuda.cu`：激活 cast kernel；matmul / MoE 入口把低精度 src1 提成 F32 再进官方路径。
- `ggml/src/ggml-cuda/norm.cu`：pipeline 打开时 include `convert.cuh`；BF16 RMSNorm 走 `reex_rms_norm_lowp*` 后 return。F32 走官方 tensor 参数版 `rms_norm_f32_cuda` / dispatch；启用 LUT 或 BF16 pipeline 时选择新版现有标量规约，维持 REEX BF16 舍入兼容；普通配置保留 float4 对齐检查及寄存器调度。
- `src/llama-graph.cpp`：FlashAttn 前把 BF16 Q/K/V cast 成 FA kernel 能吃的类型。
- `src/models/qwen35.cpp`、`src/models/qwen35moe.cpp`：层边界 `reex_cast_bf16`；dense / MoE 都接。
- `src/models/qwen3moe.cpp`：**已去掉**原 FP16 pipeline 接缝（`reex_cast_f16` / `reex_fp16_pipeline`），关 BF16 开关时与官方同图。
- `src/models/delta-net-base.cpp`：低精度 pipeline 存完后把 fused GDN 张量契约拉回 F32。Prefill chunk-local K/V GEMM 走 `reex_gdn_mul_mat_w8bf16`（W 端在线 `Q8_0`，Q/P BF16）。
- `src/llama-graph.cpp`：`reex_gdn_mul_mat_w8bf16` 在 `GGML_REEX_GDN_STEP_BF16` 下把 W 端 F32 动态量化为 `Q8_0`，再反量化成 BF16 与 Q/P 做 BF16×BF16 GEMM。
- `ggml/src/ggml-cuda/gated_delta_net.cu`：`GGML_REEX_BF16_PIPELINE` 打开时对 q/k/v/beta/g/out 做 bf16 roundtrip，叠在 LUT exp/rsqrt 接缝上。
- `src/CMakeLists.txt`、`ggml/src/CMakeLists.txt`：把宏传到 `llama` / `ggml-base`。

官方新增 `gated-delta-net-mma.cu/.cuh` 的 chunked MMA 使用 FP32 state、BF16
高低残差矩阵和不同的块内运算顺序，不等价于 REEX 每 token 舍入。公共 GDN
实现先解析输出或 fused cache 指针/slot stride，再优先分发 tagged fixed kernel；
只有 `k_gdn_step_bf16=false` 且未启用 `GGML_REEX_LUT`、
`GGML_REEX_GDN_STATE_Q8_0_64` 时才尝试官方 MMA。其余走新版官方已有 AR
路径并保留每 token BF16、LUT、Q64 state 和 snapshot 接缝，不关闭这些功能。
`GGML_REEX_BF16_SCALE` 单独开启不阻止普通 GDN MMA。官方硬件允许列表不含
H200/SM90。本轮小模型回归未覆盖 GDN MMA。

---

## CUDA BF16 FMA（decode mmvf + 2D/3D SIMT GEMM）

**做什么。** 官方 BF16 `mul_mat` 在 decode 走 mmvf（权重升 FP32 再 `FFMA.FTZ`），prefill 走 mmf / cuBLAS（`bf16×bf16→f32`）。NVIDIA 上 3D `mul_mat_id`（routed 专家）decode/prefill 都走 mmf（`tile_C` 仍是 `float`），不走 mmvf。打开后 Ampere+ 用同一套 `__hfma2(nv_bfloat162)`：激活 F32→BF16，packed `bf16×bf16+bf16`，两个 lane 加成 F32 再 reduce。`mul_mat` / `mul_mat_id` 输出仍是 F32。PTX `fma.rn.bf16x2`；sm_120 热循环是 `F2FP.BF16.F32.PACK_AB` + `HFMA2.BF16_V2`（不是 IEEE FP16 的 `HFMA2`）。`PREC_F32` 仍走官方 FP32 acc。

TODO（同一套 `__hfma2`，先不实现）：

- `n_seq>1` / `ne[2]!=1` 的 batched 权重 GEMM：现在 `should_use` 退回 mmf/cuBLAS。
- 全注意力 `Q@K` / `attn@V`：激活 GEMM，图上 `PREC_F32`，FMA 拦不到。内层可以同样 F32→BF16 pack 再 `HFMA2.BF16_V2`，dst 仍 F32；KQ 分数对动态范围敏感，要重测 KLD。
- FlashAttn 内部点积：另一套 kernel，不是上面的 SIMT GEMM。
- GDN BF16×BF16 `mul_mat`（chunk / AR）在 `GGML_REEX_GDN_STEP_BF16` 下走 `reex_gdn_bf16_mm`，内层 FMA 与本宏相同；不进 2D 权重 intercept。`SSM_CONV` / norm `MUL` / FlashAttn 仍不是这条。

三条路径共用一个开关：

- **decode 2D**（`n_tokens=1`）：已有 mmvf，`type_acc = nv_bfloat16`。
- **prefill 2D**（`n_tokens>1`）：自写 SIMT GEMM，拦所有 2D BF16 `mul_mat`（路由 / QKV / 共享专家 / lm_head）。
- **3D `mul_mat_id`**（decode 与 prefill）：自写 SIMT，按 ids 选专家，内层 FMA 与上面相同。NVIDIA 官方这条不走 mmvf，必须自己拦。ids 在 device 上读，不走需要 host sync 的 sorted fallback。

开关 `GGML_REEX_BF16_FMA`，默认 OFF。关开关时与官方相同。旧名 `GGML_REEX_BF16_MMVF` 已替换。

**自有文件。** `ggml/src/ggml-cuda/reex/reex_bf16_fma_mm.cuh`、`reex_bf16_fma_mm.cu`。decode 乘加仍接在已有 `ggml_cuda_mad`。

**官方接缝。**

- `ggml/src/ggml-cuda/common.cuh`：`nv_bfloat162` 的 `ggml_cuda_mad` → `__hfma2`
- `ggml/src/ggml-cuda/mmvf.cu`：decode `type_acc = nv_bfloat16`；`PREC_DEFAULT` 且 `bf16_mma_hardware_available` 时选用
- `ggml/src/ggml-cuda/ggml-cuda.cu`：prefill 在 mmf / cuBLAS 前拦 2D BF16 `mul_mat`；`mul_mat_id` 在 mmf 前拦 3D BF16
- `ggml/CMakeLists.txt`、`ggml/src/ggml-cuda/CMakeLists.txt`：登记开关；开开关才编译 GEMM 文件

编译：`-DGGML_CUDA=ON -DGGML_REEX_BF16_FMA=ON`。

Serving：只改路由存储 0.0038；gate + 当前 decode 2D/3D FMA 0.0075；全量 C1 0.0060、再叠 2D/3D 0.0075，均门禁 **A**。Prefill：只改路由存储 0.0051；gate + 当前 2D/3D FMA 0.0088；全量 C1 0.0066、再叠 2D/3D 0.0094，均门禁 **A**。过程行（瘦 2D / 只 2D / 08-25 无 3D 的 Serving）见实验文档，不要和结论表混列。两套口径不要混列。

---

## GDN BF16×BF16 SIMT GEMM

**执行条件。** `GGML_REEX_GDN_STEP_BF16` 把 GDN `mul_mat` 两边转为 BF16。内核用 `__hfma2` 成对读取和累加，输出为 F32，支持 `ne[2]/ne[3]` 批次。两个输入的起始地址和各高维步长都必须满足 4 字节对齐。对齐不满足、K 为奇数或指定 `PREC_F32` 时，交给上游 CUDA 分发。

开关随 `GGML_REEX_GDN_STEP_BF16`；不要求 `GGML_REEX_BF16_FMA`。

**自有文件。** `ggml/src/ggml-cuda/reex/reex_gdn_bf16_mm.cuh`、`reex_gdn_bf16_mm.cu`。

**官方接缝。**

- `ggml/src/ggml-cuda/common-math.cuh` 在 `BF16_FMA` 或 `GDN_STEP_BF16` 下编译 `nv_bfloat162` 的 `ggml_cuda_mad`。
- `ggml/src/ggml-cuda/mm.cu` 对 BF16×BF16 调用专用分发，使用 `common-context.cuh` 的 `ggml_cuda_is_aligned` 检查视图。
- `ggml/src/ggml-cuda/CMakeLists.txt`：开 `GDN_STEP_BF16` 才编译该 kernel

---

## Linear Attention 定点 roundtrip

**做什么。** 提供可复用的 `ggml_reex_fixed_quant_roundtrip()` 图节点。输入输出均保持 F32
容器和原 shape；沿 dimension 0 每 64 元素独立做对称 INT8/INT16 fake quant，末尾不足
64 的 block 单独量化。scale 经 BF16 RNE roundtrip，整数采用 RNE、zero-point 0 和
`[-127,127]` / `[-32767,32767]` 饱和，再反量化为 F32。

开关 `GGML_REEX_LINEAR_ATTN_FIXED_SIM`，默认 OFF；开启时要求
`GGML_REEX_BF16_SCALE=ON`。开启后内部 MAC 配方固化为 S / V / conv / Q / K = INT8、
Decode `kδᵀ` 的 δ = INT16，无运行时位宽环境变量。

**自有文件。**

- CPU：`ggml/src/ggml-cpu/reex/reex_fixed_quant_roundtrip.*`
- CUDA：`ggml/src/ggml-cuda/reex/reex_fixed_quant_roundtrip.*`；
  `reex_gated_delta_net_fixed.*` 为 tagged fused GDN；
  `reex_gdn_fixed_mm.*` 为 chunking/AR 图上的 F32 定点 GEMM 与 AR `kδᵀ`；
  `reex_ssm_conv_fixed.cuh` 为 Conv INT8×INT8 helper。fused kernel 保持 fused operator，不拆图；每个 block 拥有完整列向量。
  编译期配方（Qwen3.5-9B 消融结论）：S / V / conv / Q / K / gate / beta 沿真实 ≤64 元素块做 INT8；
  仅 Decode `kδᵀ` 的 δ 一侧为 INT16。scale 均为 BF16 RNE。无运行时位宽环境变量。
- 测试：`tests/reex/src/test-reex-fixed-quant-roundtrip.cpp`

**官方接缝。**

- `ggml/include/ggml.h`：`GGML_OP_REEX_FIXED_QUANT_ROUNDTRIP` 占位（关开关仍占 ID）；`ggml_reex_fixed_quant_roundtrip` / `ggml_reex_mark_linear_attn_fixed_sim` / `ggml_reex_mark_linear_attn_fixed_mm` 声明包在 `GGML_REEX_LINEAR_ATTN_FIXED_SIM` 里。
- `ggml/src/ggml.c`：builder 与 mark（`SSM_CONV` / `GATED_DELTA_NET` / `MUL_MAT` / `MUL`）。
- `ggml/src/ggml-cpu/ggml-cpu.c`、`ggml-cpu.cpp`：include、`compute_forward` / `supports_op`；CPU 实现调用 `reex_fixed_quant_roundtrip_f32_rows`。关开关时该 op `GGML_ABORT`。
- `ggml/src/ggml-cuda/ggml-cuda.cu`：CUDA dispatch：roundtrip op；tagged `MUL_MAT`/`MUL` 转 `reex_gdn_fixed_mm`；`supports_op`。
- `ggml/src/ggml-cuda/gated_delta_net.cu`：读标签后 **tagged** fused 节点转给 `ggml_cuda_op_reex_gated_delta_net_fixed` 后 return；untagged 仍走官方 fused kernel。
- `ggml/src/ggml-cuda/reex/reex_gdn_fixed_mm.*`：chunking / AR 的 F32/BF16 容器定点 GEMM（BF16 先转 F32 再沿 K 每 64 元素 INT MAC）以及 AR `kδᵀ` = `matmul(S×1, 1×S)`（INT 乘再 × scale）。可与 `GGML_REEX_GDN_STEP_BF16` 同时开。
- `ggml/src/ggml-cuda/reex/reex_ssm_conv_fixed.cuh`：Conv INT8×INT8 device helper；官方 `ssm-conv.cu` 只留 tagged 接缝。
- `src/models/delta-net-base.cpp`：`build_delta_net_chunking` / `build_delta_net_autoregressive` 的 tensor×tensor MAC 走 `reex_gdn_mul_mat_fixed`（FIXED_SIM 时压过 `GDN_STEP_BF16` 的 BF16 GEMM）。
- `src/models/qwen35.cpp`、`qwen35moe.cpp`：投影始终 `build_lora_mm`；Conv 打标（权重 F32/BF16，仿真 INT8）；fused GDN 仍可打标。不覆盖 L2 / gated RMSNorm。
- CMake：`ggml/CMakeLists.txt` 选项（要求 `GGML_REEX_BF16_SCALE` + `GGML_CUDA`）；CPU/CUDA/`ggml-base` 源文件与宏；`tests/reex/CMakeLists.txt` 登记 `test-reex-fixed-quant-roundtrip`。
- 宏由 `ggml-base` `PUBLIC` 传到 `llama`；`src/CMakeLists.txt` 也对 `llama` 显式加 `GGML_REEX_LINEAR_ATTN_FIXED_SIM`，与 `GDN_STEP_BF16` 等其它 Reex 宏一致。

---

## SageAttention A8W8 与视觉编码器

**做什么。** 用 INT8 QK/PV（group=64）替换部分 attention：

- 文本路径由编译期开关 `REEX_SAGE_A8W8` 控制，编译默认 ON、运行时默认 OFF；须用 `LLAMA_REEX_SAGE_A8W8=1` 显式启用，`LLAMA_REEX_SAGE_GROUP` 可改组，`LLAMA_REEX_SAGE_A8W8=0` 可关闭。该路径包括 fused decode/prefill、非 FA mul_mat 和可选 Q8 KV cache。
- 视觉路径由独立编译期开关 `REEX_SAGE_VISION` 控制，默认 OFF；运行时必须显式设置 `LLAMA_REEX_SAGE_VISION=1`。它只接 Qwen3VL 视觉塔标记的 `FLASH_ATTN_EXT` 节点，不要求编译或启用文本 `REEX_SAGE_A8W8`。

当前视觉门禁是 `Q=F32`、`K/V=F16 or BF16`（两者必须同 dtype）、`D=72`、MHA、batch=1、无 mask/sinks，patch 序列范围 `64 <= P <= 16384`；不满足条件时自动回退官方 FlashAttention。视觉 kernel 在内部把 Q/K/V 动态量化到 INT8，保持输出 F32。strict basic-quantization W8A8 + BF16 视觉合同直接使用 graph-side BF16 K/V，不经过 F16 cast。

普通 FlashAttention 的可选 mask 使用 F16；视觉 Sage 仍只接受无 mask 的节点。
`mtmd_graph::build_inp_attn_mask()` 在启用 FlashAttention 时建立 F16 输入并按
F16 上传，不随 `vision_bf16_pipeline` 把 mask 改成 BF16；K/V dtype 独立选择。

**自有文件。**

- 公共头：`ggml/include/ggml-reex-sage.h`（1a per-channel V side-store 的 C API）
- 文本 full-mm TC 按统计 mask 最后一行的连续有效前缀记录可复用长度。物理 NK 可以包含 padding；K 重打包变动后缀，V append 回到受影响的 P/V 块首，K mean 每次重扫。非连续 mask 重建。CUDA Graph 捕获时使用临时打包缓冲，使重放按当次主 KV 和 mask 计算。定向 CUDA 用例和 NumPy 参考位于 `tests/reex/glmasr-b3/`。
- CUDA：`ggml/src/ggml-cuda/reex/reex_sage_*.cu/.cuh`，含 `reex_sage_fused_decode_1a.cu`、`reex_sage_v_pc_*.cu/.cuh/.cpp`
- llama 上层：`src/reex/reex_sage_attention.cpp/.h`
- 运行时关闭时，`reex_sage_tag_mm`不再给普通矩阵乘写Sage标签，修复编译ON/运行OFF的
  eager attention误分发；运行ON的标签合同不变，不放宽CUDA strict fallback。
  `tests/reex/src/test-reex-sage-runtime-gate.cpp`直接验证实际helper，独立兼容测试选项下
  登记target，以独立进程覆盖环境变量状态，不修改共享图或公开ABI。

**官方接缝。**

- `ggml/include/ggml.h`、`ggml/src/ggml.c`：给 `FLASH_ATTN_EXT` op 参数增加视觉 Sage marker 的 set/get；marker 使用槽 5，避开官方 `n_kv_max` 的槽 4。
- `ggml/src/ggml-cuda/fattn.cu`：文本 fused decode（含 1a per-channel V）/ prefill 与视觉 Sage 各自按编译宏抢官方 FA；视觉路径还提供独立 scratch 大小，include 与 dispatch 均有 `REEX BEGIN/END`。
- `ggml/src/ggml-cuda/set-rows.cu`：官方 `ggml_cuda_op_set_rows` 末尾调用 `reex_sage_v_pc_on_set_rows`（F32 V 行镜像进 INT8 side-store）。
- `ggml/src/ggml-cuda/cpy.cu`、`ggml-cuda.cu`：INT8 KV copy 与 full_mm。
- `src/llama-graph.cpp`：`build_attn_mha` 里 FA 判定、QK/PV mul_mat、softmax scale。
- `src/llama-context.cpp`：可选把 KV cache 设成 Q8。
- `tools/mtmd/mtmd-graph.h`、`mtmd-graph.cpp`、`models/qwen3vl.cpp`：只给 Qwen3VL 视觉 attention 节点写 marker；其他模型不命中。`mtmd-subcontext.cpp` 另保留运行时 opt-in 调试接缝：embedding 调试路径启用时，显式设置 `MTMD_DEBUG_EMBEDDINGS_FILE` 会把 embedding 写成二进制并覆盖目标文件；该 dump 在任意 mtmd build 中可用，不依赖 `REEX_SAGE_VISION`，环境变量未设置时不写文件。
- `tests/test-backend-ops/attention.cpp`：D=72 的短序列正确性与 P=5776/P=12400 split-K smoke。
- 根 / `src/` / `ggml/src/ggml-cuda/` 的 `CMakeLists.txt`：文本与视觉开关可独立组合；1a 源文件挂在 `REEX_SAGE_A8W8` 下。

不移植已删除的 QSERVE/QOQ 参考路径。

---

## 硬件导出与离线工具

**做什么。** 三条离线/调试链，都不改官方推理语义（HW dump 除外：打开后会在 MMVQ 热路径插记录）。

1. **Q64 HW dump**（`REEX_Q64_HW_DUMP`，编译期，默认关）：MMVQ 记下权重块、激活、Psum。产品构建不得定义。实现见 Q64 自有文件；接缝在 `mmvq.cu` 和 `common/debug.cpp`（`cb_eval` 边界）。
2. `tools/reex-hw-convert`（`REEX_HW_CONVERT`）：把 GGUF 里 Legacy Q64 权重从 native 行主序块重排成硬件 tile 序。纯 CPU，不碰计算图。
3. `tools/reex-gemm-datagen`（`REEX_GEMM_DATAGEN`）：生成 GEMM 对照数据（bin/csv），与 hw-convert 共用排布原语。

**官方接缝。** 根 `CMakeLists.txt` 登记两个工具 target；dump 还改 `common/debug.cpp` / `common/debug.h`。工具源码全在 `tools/reex`*。

---

## 其他上层接缝

`REEX_CUSTOM_UNIFIED_SPLIT`**。** `src/llama-reex-custom.h` 解析环境变量；`src/llama-model.cpp` 在 recurrent/hybrid 多 sequence 时决定是否走自定义 unified split。与 TurboQuant 无关，合官方时跟 `llama-model.cpp` 的 memory 构造一起看。`llama-kv-cache` 在官方 `name_tag` 后追加可选 REEX `cparams`；hybrid、hybrid-ISWA、hybrid-idx 均透传配置，indexed-hybrid 同时保留自定义 split 策略。

官方 `no_alloc` 从 hparams 移到 `llama_memory_params`，context 从
`model.no_alloc()` 初始化并向各 KV/recurrent/hybrid 构造器透传；构造器同时移除
`n_pad`。plain KV/recurrent 的旧 `ctxs_bufs` 分配改由 `llama_memory_bufs(no_alloc)`
统一持有真实或模拟 buffer、清零及 memory breakdown，不保留旧分配双轨。
TurboQuant 逐层类型仍在按 buffer type 分配前确定，WHT/InnerQ 与 REEX 配置
不因内存所有权迁移而丢失。`PARTIAL_ONLY` 判断采用官方 plain KV 位置，不由
ISWA wrapper 提前跳过 attention。

**MoE / 层 dump。** `common/debug.cpp` 在官方 `cb_eval` 上增加 `REEX_DUMP_DIR`、`REEX_DUMP_LAYER`、`REEX_DUMP_MOE_ONLY`。给黄金对照，不是推理功能。

---

## GLM-ASR 离线转换与结构验证

**做什么。** 为新版 `GlmAsrForConditionalGeneration` checkpoint 接入现有 Llama
文本转换器及 GLM tokenizer 导出，用于语言解码器的 BF16 转换和基础 block-64
量化。复用既有语言权重前缀归一化和多模态张量过滤，不导出音频编码器或投影层。
旧版 `GlmasrModel` 的 tokenizer 路径保持不变。

现代音频由独立 `llm_quant/glmasr_nano/converter.py` 精确注册，使用新版 `glmasr_nano`
projector 类型，保持旧 GLMA 分支不变。全部 490 个音频/投影张量使用 BF16，保留源形状
和 split-half partial RoPE；元数据记录 mel/分窗/有效长度、头及旋转维、stack、projector
和文本边界 token 合同，不写虚构的旧权重。

显式 `python -m llm_quant.glmasr_nano.export` 入口通过不注册的 Llama 子类和现代音频
converter 生成全 BF16 配对；普通文本转换行为保持原样。两文件记录相同内容身份及
兼容版本，源输入覆盖权重/配置/tokenizer/processor/template 和实际消费的模型卡等；
独立 verifier 检查完整映射、shape、dtype、逐字节内容、配对身份以及缺失/损坏负例。

验证器另从源 tokenizer JSON/config/template 独立派生实际词表、merge、token 类型、
预处理及特殊 ID/停止集合，核对导出的内容而非只核对源摘要；仅允许已支持的模型
计算语义与等效默认值，拒绝未经支持的 RoPE/causal/全局采样或精度覆盖，普通已知
`general` 描述字段可保留。显式现代配对导出使用 `glm4` BPE pre 和第三停止 ID 的
EOM 标记，旧产物须用增强后的验证器重新检查，不能沿用旧结构报告判定完整语义
。

这些是离线 Python 适配，无需 CMake 开关，不修改原生运行时、公开 ABI 或类型号。
`REEX_GLM_ASR_NANO` 是已冻结 M1 配对元数据中的历史身份字符串，不是编译选项；
原生模块采用下述通用音频适配能力，低比特音频 plan 和 ASR 工程入口见后文，质量另行验收。

**自有文件。**

- `llm_quant/tests/test_glmasr_conversion.py`：覆盖无嵌套 architectures 时的新版模型解析、语言权重前缀处理、音频/投影张量排除和新旧 tokenizer 路由。
- `llm_quant/glmasr_nano/`：现代音频 converter、源/配对合同、显式 BF16 export、独立 GGUF/source verifier 和使用说明；`tokenizer_validation.py` 负责源到实际 tokenizer 内容，`model_semantics.py` 负责受支持计算语义与覆盖字段边界。
- `llm_quant/tests/test_glmasr_audio_conversion.py`、`test_glmasr_contract.py`：完整音频映射、BF16 存储和依赖/配对身份回归；仓库根 `tests/test_glmasr_pair_validation.py` 覆盖独立解析、结构/字节和损坏/错配负例。
- 仓库根 `tests/test_glmasr_tokenizer_validation.py`、`test_glmasr_model_semantics.py`：在源/配对摘要和权重不变时篡改实际 GGUF tokenizer/计算字段，覆盖合法描述与等效默认、错误类型及 CLI 结构化拒绝。
- `llm_quant/glmasr_nano/metrics.py`、`data_identity.py`、`normalization_v2.json` 及 `llm_quant/tests/test_glmasr_metrics.py`：人工标签 CER/WER 的 schema v2 计分和配对；绑定预期manifest、来源、顺序、实际音频/PCM和人工参考身份。有限规范化v2使用NFC、明确全半角/引号映射、ASCII英文大小写及保护数字的句读白名单，保留原样辅助结果；旧v1提案/结果保留。重复序列化身份严格比较类型，必需实现/Unicode/政策/代码身份不可缺失。按split/语言/子集汇总主/辅助S/D/I、可大于1的rate及配对新增/减少错误数；模型/预测可不同。v2 实现与判例已按开发集口径审查。
- `llm_quant/glmasr_nano/numeric_equivalence.py`、`normalization_v3.json`、`metrics_v3.py`、`critical_spans_v3.py`：
  显式离线数值等价版本，使用精确有理数、类型/单位和局部歧义保留；人工标签、HF/native一致性和关键span共用typed单位。
  `v3-numeric-r1`对中文单位增加有限数量语境，拒绝将词内形似单位前缀直接当量值；原始有符号/带单位列表及畸形小数在v2句读处理前局部保留。
  正常中文人工分词空白兼容；旧v2与历史v3结果保留，修复后重绑实现闭包、参考标注和新候选，不沿用旧accepted。
  `text_normalization_v4.py`、`normalization_v4.json`、`metrics_v4.py`、`critical_spans_v4.py`提供独立v4字/词/MER合同：
  对称数值预处理生成可读规范文本，实际字符/词序列使用固定RapidFuzz最小编辑和corpus micro；typed元数据不作一个CER字。
  显式mixed base profile复用有限数字解析器，默认旧v2/r1入口不变；保护空白/字面转义有碰撞控制，原始结果/身份保留。
  formal显式选择v4并绑定计数合同、规范坐标及新候选，旧v2/v3保持；MER仅合成验证，不代表真实混合识别质量通过。
  `v4-r1`对双语数字候选按重叠分量进行语义去重与完整系数/倍率包含证明，完整单位/语境及所有来源保留；
  无法证明的冲突局部字面保留为unsupported，不让合法MER数量表达因内部候选重叠异常，也不伪造未输出候选的canonical坐标。
  原始/v2/新文本、单位分母/对齐/解析依据及未支持片段均保留，旧v2源码和默认行为不变。
  `acceptance`通过bundle.evaluation_version显式选择，并核对完整实现闭包、迁移标注及新四卡身份；原生数学/权重/二进制不改。
  v4-r1 计数修复及其冻结开发结果的重算已通过该修复范围的独立复验。质量预算、姓名风险与正式留出集仍单独处理。
- `llm_quant/glmasr_nano/acceptance/`：独立正式合同、HF worker、全覆盖计分/逐occurrence关键
  消费者及无加载计划入口。复用已审有限规范化、身份和对齐核心；批准、真实确认来源、
  预算/姓名事实与风险、独立审查、数据/标注/模型/代码/构建/配置任一缺失或变化均拒绝。
  dry-run只核验元数据/SHA并输出计划，不导入推理引擎或调用driver；合成授权不能执行推理。
  参考侧提案和未来输出歧义的人工裁决分开，所有生产模板保持未批准，不改旧dev入口语义。
  HF源目录当前文件集合与冻结清单exact、native有效配置含环境完整匹配；人工输出裁决的确认
  来源绑定完整record摘要，包含group/候选/对齐/理由及人类字段，不能跨配置重放。
  `host_environment.py`将实际host解释器物理路径/字节SHA、Python/Unicode、无子进程平台指纹、
  实现及字节序与冻结合同核对；runner及score读取producer前核验，observer/score使用已验解释器。
  host合同的schema检查可用于HF容器，但实际host核验只在host入口执行，不要求容器Python等于host。

**官方接缝。** decoder 使用成对 `REEX_GLM_ASR BEGIN/END`；新增 mmproj 注册使用通用成对 `REEX BEGIN/END` 标记：

- `conversion/__init__.py`：`TEXT_MODEL_MAP` 将新版架构路由到 `llama` 模块。
- `conversion/llama.py`：`LlamaModel` 注册新版架构；`set_vocab()` 对新版架构复用 `_set_vocab_glmedge()`，保留旧架构分支。
- `conversion/__init__.py` 的 `MMPROJ_MODEL_MAP` 和 `conversion/ultravox.py`：以最短注册表项/import 接入自有现代音频模块，不扩写旧 GLMA 实现。

验证范围：decoder 既有 BF16/Q8 短前向证据与新增离线结构验证分别记录；现代 BF16
配对的结构/存储不代表原生图、完整 ASR、识别精度或 HF 数值对齐已验收。

---

## 原生音频适配模块

**做什么。** 通用能力选项 `REEX_AUDIO_ADAPTERS` 默认 OFF，隔离新增音频 loader 和
计算图适配模块。当前实现现代 GLM-ASR 的 BF16 存储验证、Conv1d、LayerNorm、精确
GELU、partial split-half RoPE、全窗口非因果 attention、四帧 stack 和两层 projector。
RoPE 频率按源公式分别做 F32 power 和 reciprocal。音频图按既有 `GGML_REEX_LUT`
构建选项选择旋转表的 sin/cos，以及专用 CUDA softmax 和 LayerNorm 中的非线性运算。
开启时 softmax 的指数与每项归一化除法、LayerNorm 的指定除法与平方根倒数使用 REEX 实现；
关闭时使用精确对照路径。专用 softmax 保留原 warp 规约，LayerNorm 保留 Welford 统计、
FMA 和仿射变换顺序。GELU_ERF 使用原生 erf。带私有标记的节点在 CUDA 图提交入口校验算法编号；
普通节点继续使用各自的分发路径，公开 op/type ABI 沿用原定义。
激活使用 F32 临时容器，在 HF 对应边界显式 BF16 RNE；H200 GEMM 使用 BF16 操作数
与 F32 累加，LayerNorm/非线性等在 F32 容器中计算，并非全链路 BF16 算子。
未选择量化时权重保持 BF16，不覆盖旧 GLMA 的绝对位置、额外 norm 或 BOI/EOI 行为。
M3 输入适配接入波形与文本边界，独立开发工具支持完整生成；ASR 质量仍按单独评测合同验收。
音频编码器及投影层的 Linear 支持 BF16-scale Q8_0_64/Q4_0_64，卷积、norm、bias 保持 BF16。

**自有文件。** `tools/reex_mtmd/reex_glmasr_nano_loader.{h,cpp}` 核验完整 490 张量及
语义/配对声明，加载独有头部。现代入口在同一已打开输入流上按实际 type/block 校验文件长度、
完整 payload 区间及摘要字段格式，并逐次检查 host/device 上传前的读取完整性，拒绝截断、重叠及 offset 溢出；
纯 metadata 测试仍独立于实际 payload 校验。`reex_glmasr_nano_graph.{h,cpp}` 实现图和舍入边界；
`reex_glmasr_nano_probe.cpp` 导出固定 mel 检查点；`reex_glmasr_nano_loader_test.cpp`
覆盖合法及篡改合同。独立回归工具 `reex_audio_adapter_regression.cpp` 由另一默认 OFF
的 `REEX_AUDIO_ADAPTER_TESTS` 控制，可在适配能力关闭时构建，不参与共享运行路径。
准确三角函数定义在 `ggml/include/reex/ggml-reex-precise-trig.h` 和
`ggml/src/ggml-cuda/reex/reex_precise_trig.cuh`；F32 softmax 和仿射 LayerNorm 分别在
`ggml-reex-softmax-f32.h`、`ggml-reex-layer-norm-f32.h` 及 CUDA 自有
`reex_softmax_f32.{cu,cuh}`、`reex_layer_norm_f32.{cu,cuh}`。
两份规约实现保留对应 PyTorch 源码的 BSD 归属，许可证在相邻
`reex_softmax_f32.LICENSE`。softmax 的自有 CUDA 文件关闭 FTZ；LayerNorm 自有文件
另启准确 division/sqrt，不改变其他 CUDA 文件的编译精度。LayerNorm ADD 保留原输入
和 gamma 的直接依赖，防止 allocator 在重计算前复用这些存储；CPU 继续执行普通
NORM/MUL/ADD。三个 `reex_*_test.cpp` 工具验证真实后端、选择合同及普通路径。

**官方接缝。** 根 `CMakeLists.txt` 登记能力与独立测试选项；`tools/mtmd/CMakeLists.txt`
控制自有模块源列表/宏/探针 target；`mtmd-impl.h` 增加受控架构表项；`mtmd-model.cpp` 和 `mtmd-graph.cpp` 通过
短调用接入 profile/完整校验/头部加载/图分发/输出维度和计数。音频适配器使用独立编译单元，
能力关闭时不编译或引用新 runtime 模块。模型名用于适配与运行时架构识别，
不作为编译选项。
`ggml/src/ggml-cuda/CMakeLists.txt` 控制自有 kernel 源列表、定义和逐文件精度选项；
`unary.cu`、`softmax.cu` 及 `ggml-cuda.cu` 只保留受控分发和融合排除接缝，避免
Snake、MoE softmax 或 multi-ADD 融合吞掉显式精度选择。
MoE 分发同时检查直接路由起点和 delayed 路由中间的 SOFT_MAX 标记，已选择精度时
拒绝相应融合；未标记路由保持既有融合。独立 `reex_softmax_moe_fusion_test.cpp` 构造
真实可融合 direct/delayed 图与 OUTPUT 控制，不为生产运行库引入 profiler 依赖。

M3输入适配位于自有 `reex_glmasr_nano_audio.{h,cpp}`、`reex_glmasr_nano_prompt.{h,cpp}`、
`reex_glmasr_nano_mtmd.{h,cpp}`，同由默认OFF通用能力控制。前者复用原有FFT/filter，
按原始波形先切30秒窗、逐窗补齐及reflect STFT，明确有效mel/投影前缀；实际最多保留
21窗（630秒）并警告截断，与源processor的实际窗口数一致。后两者核验实际文本/音频
配对、词表/模板/EOG合同，规范化完整源音频span，先计算完整投影再裁剪有效行，并对
训练及实际decoder上下文做预检。零有效token窗口不建零长度解码图，音频首尾仍是文本token。
`mtmd.cpp`仅保留受控现代初始化、有效行/编码分发、span和配对调用；
`mtmd-helper.cpp`仅保留实际上下文预检。未新增公开token/ftype编号或替换旧模型预处理。
CLI自有 `reex_glmasr_nano_cli.{h,cpp}` 复用common消息与Jinja，准备默认转写请求和
typed-audio消息；`mtmd-cli.cpp`仅保留受控调用、源span规范化及整prompt上下文预检。
`reex_glmasr_nano_audio_test.cpp`、`reex_glmasr_nano_prompt_test.cpp` 和
`reex_glmasr_nano_input_probe.cpp` 分别验证前端、合同及实际MTMD/decoder输入；探针的
Jinja仅链接原有common工具库，不作为音频运行库新增依赖。

M4独立开发工具 `reex_glmasr_nano_asr_probe.cpp` 在同一通用能力开启时按target构建，
复用现有MTMD/llama API完成真实文件到冻结规范PCM校验、显式greedy和多步decode。
默认dev/probe入口在加载模型前拒绝holdout，逐条记录`min(500,C-L)`有效预算、EOG/输出上限/
context上限、输入截断和失败。独立teacher-forced context读取同一HF前缀，保存实际
logits和带位置的decoder检查点；合法末层空裁剪明确N/A，不把空点当数值达标。
工具链接原有common/hash，不新增共享图或kernel，官方仅CMake短target登记；
`tools/reex_mtmd/reex_glmasr_nano_asr.md`描述入口和证据边界。

**GLM-ASR-Nano 量化与校验。** 文本与音频 GGUF 共用 `llama-quantize --pure`。公共量化器沿用原有的选层和打包算法。
输入带有 GLM-ASR 配对身份且目标为 `Q8_0_64` 或 `Q4_0_64` 时，量化器核对源 BF16 类型，
写入实际存储类型及 `reex.glmasr.quant.scale_dtype=bf16`，并从本次音频输出的权重区计算 SHA-256。
两种块格式每 64 个权重占 66 或 34 字节。单侧量化只使用输入文件中已有的来源和配对信息。[命令与构建选项](../../llm_quant/glmasr_nano/README.md#量化文本和音频-gguf)

即使线性层使用 Q4/Q8，文本归一化权重仍可为 BF16。`src/llama-model-loader.cpp` 对
`LLM_ARCH_LLAMA` 的输出、注意力和前馈归一化参数按 `build_norm()` 的实际顺序选择缓冲区，
同时检查 BF16 转 F32 以及后续 F32 乘法或加法。CPU 覆盖和自动分配共用此检查，
无需放宽 CPU 或 CUDA 对混合类型二元算子的限制。

- `src/llama-quant.cpp` 调用 `src/reex/llama-reex-glmasr-quant.{h,cpp}` 准备元数据、限制音频单文件输出，
  并在回写文件头前通过 `vendor/hash/hash.{h,cpp}` 的流式 SHA-256 重载计算音频载荷摘要。
  `src/CMakeLists.txt` 登记离线量化实现。GLM-ASR Q64 导出要求 `GGML_USE_REEX_Q64` 和
  `GGML_REEX_BF16_SCALE`，不依赖音频运行时开关。
- `llm_quant/glmasr_nano/` 下的 `capture_text.py` 和 `audio_calibrate.py` 分别采集文本和音频校准统计量。
  `export_text_q64.py` 和 `audio_gptq.py` 复用 `block_gptq.py` 导出 Q4/Q8。音频 GPTQ 必须携带
  v3 计划，绑定校准清单摘要、V/O 旋转策略、源文件及张量摘要。`audio_quant_plan.py` 与
  `tools/reex_mtmd/reex_audio_quant_plan.cpp` 共同校验该格式，旧版 v1/v2 清单不能声明 GPTQ。

`reex_glmasr_nano_loader.cpp` 根据 `general.file_type` 和已知层的名称、形状检查每个实际张量。
新版量化音频文件须声明 BF16 缩放格式，加载器检查权重区摘要字段的格式。旧量化音频文件仍由
`reex_audio_quant_plan.cpp` 校验 v1/w8a8 或 v2/w4a8 清单及其来源和摘要。各格式在加载时都检查
文件范围和实际读取字节数，不再扫描权重计算 SHA-256。权重内容由 `verify_audio_weights` 离线核对。
加载器对通过校验的线性权重设置
`GGML_TENSOR_FLAG_REEX_VISION_Q64`，`reex_audio_q64_linear.h` 检查标记、block64 布局以及
F32 激活和输出容器。CUDA 执行沿用动态 A8/MMVQ 路径。
配对加载时，`reex_glmasr_nano_prompt.cpp` 和 `llama-reex-audio-model.cpp` 核对共同来源、
词表 ID 顺序、模板、EOG、文本权重类型和形状。旧文本量化文件按原 BF16 缩放约定读取。

**SpinQuant 与音频 V/O 旋转。** 离线脚本位于 `llm_quant/glmasr_nano/`。
加载旋转权重时须使用支持对应元数据的运行库。

- `fit_spin.py` 和 `spin.py` 训练、编码文本残差旋转 R1。开启 `REEX_AUDIO_ADAPTERS` 时，
  `tools/mtmd/mtmd.cpp` 通过 `tools/reex_mtmd/reex_glmasr_nano_rotation.h` 读取 R1，
  对裁剪后的有效音频投影行应用同一旋转。
- `text_rotations.py` 和 `export_text_r234.py` 将文本 R2 融入 V/O 权重，按配置导出含 R3/R4 的
  `Q4_0_64` 文本模型。纯文本解码也需要 R3/R4，因此运行时由 `GGML_USE_REEX_Q64` 控制。
  `src/llama-model.cpp` 调用 `src/reex/llama-reex-glmasr-spin.{h,cpp}` 解析旋转元数据、
  核对解码器维度并登记 R4 的 FFN down 输入 H64 变换。`src/llama-kv-cache.cpp` 对 RoPE 后的 Q/K 启用 R3 H128，
  移位时先撤销 K 的旋转，完成 RoPE 后再恢复，含 BF16 KV 路径。
  关闭 Q64 时，`load_tensors()` 调用 `src/reex/llama-reex-glmasr-guard.h`，
  在分配权重前拒绝带 GLM-ASR 身份的 R3/R4 或 Q4/Q8 块长 64 模型。
  该检查不影响只读词表、`no_alloc` 和离线量化。
- 音频编码器可选固定 V/O 旋转或由 `fit_audio_vo.py` 学习逐头旋转。`audio_gptq.py` 在导出时
  将旋转融入 V/O 权重并同步变换 O 的校准统计量，保持 V 偏置不变。

**双侧 SageAttention。** `REEX_SAGE_A8W8` 提供编译支持。文本 `LLAMA_REEX_SAGE_A8W8` 和
音频 `LLAMA_REEX_SAGE_AUDIO` 独立控制 QK、PV，默认均关。音频另需 `REEX_AUDIO_ADAPTERS`。
`tools/reex_mtmd/reex_glmasr_nano_graph.cpp` 标记音频注意力并检查各层 CUDA 覆盖，
保留原缩放和 softmax。`src/reex/reex_sage_attention.{h,cpp}` 与
`ggml/src/ggml-cuda/reex/reex_sage_full_mm.cu` 支持 BF16 K/V 输入，含文本 BF16 KV 缓存。
带标记的 QK/PV `MUL_MAT` 节点通过 `ggml/include/reex/reex_sage_mm.h` 约定的
`REEX_SAGE_MM_MASK_SRC`（`src[4]`）传递掩码。上游将 `src[2]`、`src[3]` 用作操作数
缩放参数，掩码占用这些位置会触发额外缩放并产生 NaN。同步时用
`tests/reex/src/test-reex-glmasr-bf16-graph.cpp` 检查归一化权重加载和掩码位置。
`tools/mtmd/CMakeLists.txt` 在启用音频、CUDA 和 Sage 时登记 `reex-glmasr-sage-test`。

**独立评测。** `llm_quant/glmasr_nano/audio_logits/` 提供变长音频输入/profile/完整 HF BF16 prefix 和
原始 F32 全词表分布合同，复用文本 F64 KL/Top-1 数值核心，不改变文本 32 块协议。
`reex_glmasr_nano_asr_probe.cpp` 以显式参数消费完整共同历史和正文/EOG mask，保留普通
greedy 转写；各样本 ordinary/teacher 分别 reset、执行音频图、同步和读回 strict 集合及计数，
记录真实音频权重 flag、F32 activation/dst 与 embedding 置入证据，不混文本 Q64 命中。
`tools/mtmd/CMakeLists.txt` 仅为该独立探针条件链接既有 CUDA 统计能力；未新增共享数学路径。
完整 D/A/DA dev 测量是工程事实，不批准 M4 holdout、量化质量预算或后续发布。

文本/音频评测另有显式 `product-hardware-sage-fullattn-v1` 数值组。自有
`tools/reex_profile_contract.h` 与离线 `llm_quant/logits_precision/profiles.py` 共享合同词汇，
原结构组语义及输入摘要不变。产品组核实际 LUT/SFU/TANH/高精度DIV、BF16 pipeline、
GDN step、Q64/BF16 scale 与 Sage 编译支持，并要求 Sage 运行开启、group64、FA关闭。
请求 F16 K/V 后沿既有 Sage 默认策略使用主缓存 Q8_0 K/F16 V；TC prefill 使用自有 INT8
sidecar 与 F32 scale，small-query 路径按当前实现动态定点计算。不增加 BF16 KV bridge，
不改变 Sage 量化/点积数学、类型号或公开 ABI。HF 仍执行原生 BF16/eager/BF16 KV，
由独立 `reference_execution_profile` 如实记录，不能将其标成执行产品 REEX 数学。
两独立评测 target 的 CMake 局部定义暴露实际构建 flags；Sage scheduler ask 图观察记录
layer/kind/epoch/shape/type，结合真实 CUDA trace 证明路径，不把图观察或去重日志行数当
逐层 GPU hit 计数。

历史 v1 构建导出的 LLAMA 图没有启用共享 BF16 舍入，音频旋转表和专用规约使用原精确路径。
当前 LLAMA 图直接随 `GGML_REEX_BF16_PIPELINE` 启用指定边界的舍入；v2 配置记录这一变化。
v3 同时记录上述音频 LUT 行为。文本和音频评测分别校验所属配置及实际构建能力。
配置标识用于标注和核验一次测量，计算路径由构建与运行设置决定。
各版本的比较方式见[量化与评测说明](GLM_ASR_NANO.md)。

新增自有`reex_acceptance_permit.{h,cpp}`仅静态编入该独立工具，沿用默认OFF的通用能力；
`tools/mtmd/CMakeLists.txt`只增加受控源登记。显式`--acceptance-permit`验证结构化确认链、
确切bundle/decision payload/独立审查、实际模型/数据/配置、self executable与/proc加载库后，
才接受未改写split的正式holdout输入；没有许可仍执行原dev/probe限制。
`--check-acceptance-permit`在backend/model之前返回，仅合成测试允许伪授权，实际推理拒绝test_fixture。
未新增shared API、图、权重、dtype或采样路径。验收准备的组合候选使用新工具可执行文件与
同组已审snapshot05共享库，实际来源和SHA逐文件固定，不把全新库重编差异称为数值通过。
正式native许可当前只接受冻结自由生成配置，不接受未绑定teacher-only/reference选项。
显式正式模式不调用backend目录搜索：拒绝任何已设置的`GGML_BACKEND_PATH`，只接受冻结常规文件目录
及已链接CUDA/CPU registry；初始化backend后、模型加载前复核实际库与registry闭包。旧dev/probe仍沿用原搜索行为。
合成双check可验证backend初始化和后置闭包，始终不加载模型；无加载Python计划器不调用该native工具。

数值及开关/旧路径回归按独立阶段证据审核，不能据实现或单项测试宣称完整 ASR 通过。
固定mel已在包含正确原有后端差异例外的M2约定范围通过，旧197/55及not_met保留；
诊断注入不替代普通图，例外不自动外推到M4新输入或产品配置。M4当前仅开发和dev验证，
正式质量预算及holdout验收尚未通过。

---

## llm_quant、vision_quant 与 GGUF sidecar

**做什么。** 官方 `convert_hf_to_gguf` 之前的文本塔与视觉塔权重量化预处理；
另有 `vision_quant/scripts/generate_image_data.py` 从 Arrow 数据导出固定 JPEG 子集和
带 SHA256 的 calibration JSONL，作为视觉量化校准数据辅助工具，不生成
vision-perplexity dataset。

视觉导出公开模式为 `w8a8` 和 `w8w4a8`。默认校准是
block-64/FP16-scale/W8A8/BF16-fallback/no-padding；block size 固定为 64。可选
`--vision-quant-pad` 对架构 adapter 选中的所有未对齐视觉 Linear 补输入列，mtmd 根据
逐 tensor plan 对对应 MatMul 激活补零。不传 flag 时未对齐目标使用 fallback dtype。

新部署 sidecar format 为 `vision-quant-plan`；GGUF 使用 `reex.vision.quant.*`
policy 和完整 tensor arrays，不再写四个固定 contract。calibration/sidecar 只量化权重；
strict Q64 Linear runtime 对激活做动态 A8，Attention MatMul 仍为浮点（独立 Sage 视觉
开关的行为见上一节）。FP16-scale/BF16-scale plan 分别要求
`GGML_REEX_BF16_SCALE=OFF/ON` build，错配会被 loader 拒绝。

| 方法        | 产物                            | 之后                                                       |
| ----------- | ------------------------------- | ---------------------------------------------------------- |
| GPTQ        | HF staging + packed Q64 sidecar | 转换器**直接写** Q64 GGUF，禁止再 `llama-quantize` |
| AWQ         | 融了 scale/clip 的浮点 HF       | F16 GGUF →`llama-quantize`                              |
| SmoothQuant | 平滑后的浮点 HF                 | 同上                                                       |
| SpinQuant   | R1/R2/R4 旋转（可再接 GPTQ）    | 视是否 GPTQ                                                |
| Vision PTQ  | 校准视觉权重与 scale 的 sidecar | 转换器直接写 Q8_0 / Q8_0_64 / Q4_0_64 mmproj GGUF          |

Vision GPTQ 的 Q8 sidecar 可写新 plan 并导出；Q4 GPTQ sidecar 当前仅供离线分析，
只允许 BF16 scale，Vision converter 明确拒绝导出。mixed GGUF 的 Q4 来自 PTQ4ViT
W8W4A8 plan sidecar，不是 GPTQ Q4 sidecar。

算法细节在 `llm_quant/README.md`、`llm_quant/docs/` 和 `vision_quant/README.md`。

**自有文件。**

- 包：`llm_quant/`（`gptq/`、`awq/`、`smoothquant/`、`spinquant/`、`adapters/`）
- 视觉包：`vision_quant/`（校准、PTQ4ViT、Q8_0_64、`q4_0_64.py`、`plan.py`、sidecar、GGUF adapter、测试与文档）；`sidecar.py` 校验 policy、source-plan digest/coverage、logical/stored shape 和每 tensor format
- 配对消融：`derive_paired_sidecar.py` 按 semantic role 把量化 tensor 移到 fallback；`check_ab_identity.py` 从 sidecar/GGUF plan 推导允许差异；`paired_bootstrap.py` 分析 VLPPL002 配对 delta；测试位于 `vision_quant/tests/test_ablation_tools.py`
- strict tensor-flag 回归位于 `tests/reex/src/test-reex-q64-strict-dispatch.cpp`；旧固定 contract helper 已删除
- 校准图片工具：`vision_quant/scripts/generate_image_data.py`；离线测试位于 `vision_quant/tests/test_generate_image_data.py`
- 根脚本：`export_gptq_hf.py`、`export_awq_hf.py`、`export_nvfp4_hf.py`、`export_spinquant_hf.py`、`export_awq_r1learned_qwen35.py`、`optimize_spinquant_r1.py`、`validate_gptq_gguf.py`

**官方接缝。**

- `conversion/base.py` 的 GPTQ 接缝：

  - 惰性加载 `llm_quant.gptq.gguf_adapter.GPTQGGUFAdapter`
  - 有 sidecar 时用它的 `file_type`
  - `prepare_tensors` 优先写出 packed 权重，并要求 sidecar 被完整消费
- `--reex-outtype-all`（默认关）：打开后转换器不再强制任何张量为 F32（1D、norm、路由器、SSM、bias 都跟 `--outtype`）。关开关时与官方相同。取代已删除的 `--reex-bf16-gate-inp`。
- 孤立实验「HF 原生 F32 → BF16」：`scripts/reex/gguf_store_native_f32_as_bf16.py` 从已有 BF16 GGUF 只改写 `blk.*.ssm_a` / `blk.*.ssm_norm.weight`。
- 运行时 C1（只为能跑，**不是** BF16 计算）：`llama-graph.cpp` `build_norm` 以及 `qwen35.cpp` / `qwen35moe.cpp` 的 `ssm_dt`/`ssm_a`/`ssm_conv1d` 使用处，若权重不是 F32 则 `ggml_cast` 到 F32。各接缝有 `TODO(--reex-outtype-all C2)`：应改成 kernel 直接吃 BF16（`F32×BF16→F32` / `SSM_CONV`），不要物化 F32 副本。
- `conversion/base.py` 的 `REEX_VISION_QUANT` 接缝：

  - 接收并加载 `VisionQuantGGUFAdapter`，校验模型来源和目标 outtype
  - 在官方 tensor 映射与量化前覆盖校准后的 HF 视觉权重
  - 增加 `MOSTLY_Q8_0_64` 分支，按 source plan 直接写 Q8/Q4 packed bytes，要求 sidecar/source plan 被完整消费，并为最终 GGUF tensor 重新生成 resolved plan
- `conversion/qwen3vl.py` 的 `REEX_VISION_QUANT` 接缝：识别本架构的 attention/MLP/projector/deepstack Linear 和 semantic role；basic-quantization 对任意未对齐目标 Linear 按 policy fallback 或补零
- `conversion/youtuvl.py`：第二个 vision plan adapter，复用共享 selected-Linear mode/fallback/padding helper，证明 converter 不依赖 Qwen name allowlist
- `convert_hf_to_gguf.py` 的 `REEX_VISION_QUANT` 接缝：

  - 官方 `--outtype` 增加 `q8_0_64`（整段参数包在 `REEX_VISION_QUANT BEGIN/END`）
  - CLI 增加 `--vision-quant-sidecar`、`--vision-quant-mode`、`--vision-scale-dtype`、`--vision-fallback-dtype` 和 `--vision-quant-pad`；旧 vision contract/precision/pad-ffn 参数已删除，不兼容
- `tools/mtmd/mtmd-model.cpp`、`mtmd-graph.cpp`、`mtmd-graph.h`、`mtmd-model.h` 和 `tools/mtmd/CMakeLists.txt`：校验 plan 数组覆盖实际 GGUF tensor set/type/shape；按 `(logical K, stored K)` 动态补 activation；在实际 weight tensor 上设置 strict Q64 flag。官方 temporal merge 移到 `mtmd_graph::build_inp_temporal_merge()` 基类入口，保留原始输入、两个 Conv2D 输出及相加结果的 REEX BF16 roundtrip；FlashAttention 的 K/V 按视觉 pipeline 选 BF16/F16，mask 统一使用官方 F16 输入合同
- `ggml/include/ggml.h`、CUDA strict dispatch/trace：增加 `GGML_TENSOR_FLAG_REEX_VISION_Q64`；不再按 Qwen name 或全局 registry 分类
- `tests/reex/CMakeLists.txt`：登记 Q4/Q8 tensor-flag strict dispatch 与 stats 回归
- `convert_hf_to_gguf.py` 的 MTP CLI 接缝：`--no-mtp` 为 help/error 中的 canonical spelling，`--no-nextn` 保留为写入同一 `no_mtp` dest 的兼容 alias。
- `gguf-py/gguf/constants.py`：`Q8_0_64` / `MOSTLY_Q8_0_64 = 517`（Q64 私有号段 516–529）

AWQ/SmoothQuant 不经过 sidecar 接缝。Vision PTQ 是离线显式 CLI 工作流，不修改默认推理或无 sidecar 的转换行为。
校准图片导出脚本只属于 `vision_quant` 自有文件，无官方接缝，也无 CMake 开关。

实验说明：[Qwen3.5-35B-A3B-HF转BF16_GGUF全量分阶段实验.md](Qwen3.5-35B-A3B-HF转BF16_GGUF全量分阶段实验.md)

---

## llama-perplexity：prefill + decode 评测

**做什么。** 默认 `llama-perplexity` 整段大 batch 前向，计分也走 prefill kernel。`--reex-ppl-prefill-decode`（默认关；属规则 1 的 CLI 例外，不包 CMake 宏）改成每个 chunk：前半用 `-b/-ub` prefill 写 KV，再对官方后半（`n_ctx/2-1`，`-c 4096` 即 2047）做 `n_tokens=1` decode 计 PPL/KL。加速用更少 `--chunks`。关开关等于官方。阶段 A serving 数字见实验文档，不要和 prefill 门禁表混列。

**自有文件。** `tools/perplexity/reex_ppl_prefill_decode.h`、`reex_ppl_prefill_decode.cpp`（`tools/reex/` 被 `REEX_TURBOQUANT` 挡住，不能放那边）。

**官方接缝。**

- `common/common.h`、`common/arg.cpp`：`--reex-ppl-prefill-decode`
- `tools/perplexity/perplexity.cpp`：include、魔数/`n_scored` 读写、chunk 一次调用 `reex_ppl_eval_chunk`、`n_seq=1`；serving logits 魔数为 `RPDLOG01`，不能和官方 `_logits_` cache 混用
- `tools/perplexity/CMakeLists.txt`：把上述 cpp 加入 `llama-perplexity-impl`

---

## 原始文本 Logits 评测

**做什么。** 独立默认 OFF 的 `REEX_TEXT_LOGITS` target 选项构建 `llama-text-logits`，
读取显式冻结的完整 token chunks、BOS、位置/目标 mask、词表及 bulk profile，逐块清 KV 并以
相同 teacher-forced prefix 保存原始 F32 全词表 logits。正式文本协议严格要求 32x4096、
每块2048至4094共2047评分位置，实际输入131072/评分65504，不按可用数据自动缩减。
合成协议测试明确单列。原 `llama-perplexity` 的 uint16 压缩参考/近似 KL/Same top p 格式和行为保持。
新工具没有 sampler，不改生成 top_p，不支持音频或冒充完整 ASR；未修改共享运行时数学和公开 ABI。

**自有文件。** `tools/reex-text-logits/reex_text_logits.cpp` 和同目录 CMake/README；
模型前 `--self-test` / `--validate-input` 验证完整协议，词表-only 检查实际 ID 顺序和 BOS。
真实运行核验实际模型/输入 SHA、词表、容量、构建和运行 profile，原始输出按位置保存 F32LE 及摘要，
拒绝 NaN/Inf、错位置或不完整块。词表-only 不加载 hparams，其容量占位不能代替实际 GGUF/源配置容量。

离线自有 `llm_quant/logits_precision/` 的 `dataset.py`、`hf_reference.py`、`metrics.py` 分别冻结
通用文本及源 tokenizer、原生 HF BF16 decoder 参考和原始 F32 全词表比较。参考/HF/native 的 token IDs、
BOS、mask、词表与同一 profile 真实绑定，模型和 producer 可以不同。HF 完整来源模型以 BF16 加载，
仅 language_model 前向；保留源 RMSNorm/softmax 内部 F32 规约，不外部升 F32 计算。
HF 实际返回 BF16 logits 时无损扩展到 F32 容器保存，没有额外压缩参考步骤。
指标采用稳定 log-softmax/F64，KL 方向 reference||candidate，原始 argmax 并列取低 ID；
无 epsilon、低概率过滤或负 KL 归零，逐位置/块与 token-micro 结果及所有不一致完整保留。
输入/producer/实际 imports、HF 映射库、模型/数据和产物身份单独冻结，不复用旧 candidate accepted。
`llm_quant/tests/test_logits_precision.py`、`test_logits_dataset.py` 覆盖独立分布及协议正负控制。

**官方接入。** 根 `CMakeLists.txt` 仅登记默认 OFF target 选项；`tools/CMakeLists.txt` 仅受控
`add_subdirectory(reex-text-logits)`，均为短成对 REEX 标记。未选 target 不增加该工具或共享运行路径。
新工具显式链接既有 `vendor::hash`，没有新增公共库 API。阈值和 Top-k 的 k 未批准时只报告测量，
不代表 M4 ASR、M6完整组合、音频 Q4 或产品发布通过。

---

## llama-vision-perplexity：多模态 VLPPL 评测

**做什么。** `REEX_VISION_PERPLEXITY`（默认 OFF）控制独立工具 `llama-vision-perplexity`。工具读取 MTMD 多模态 JSONL，冻结文本、图像、chunk 顺序与 decoder position，以 teacher forcing 评估最终 assistant gold answer。主指标为完整答案 token 的 `T_ans`，诊断指标包含首个答案决策位 `T_first`，以及最终图像之后到答案结束的全部文本预测位 `T_post`。`VLPPL002` 保存逐 score row 的 FP32 全词表 logits，可生成 reference，也可计算精确 `KL(reference || candidate)`、Same-top、NLL/PPL 与概率偏移；候选与 reference 的样本、token、图像/MTMD chunk 和位置布局不一致时直接拒绝比较。

同目录的 dataset bundle 工具构建、校验、抽样和打包可复现的 `vlppl-dataset-v1`，固定 JSONL、媒体内容哈希和顺序。`vision_quant/scripts/compare_vlppl.py` 可流式比较两份匹配的 `VLPPL002`，不把完整文件载入内存。`VLPPL002` 的整数和 FP32 字段使用 native endian，仅支持同端序平台生成与比较，不可跨端序移植。

**自有文件。**

- `tools/reex-vision-perplexity/`：C++ 评测工具、CMake、README、dataset bundle 工具及其测试；可执行文件名保持 `llama-vision-perplexity`
- `vision_quant/scripts/compare_vlppl.py`：离线流式 reference/candidate 比较工具
- `vision_quant/tests/test_compare_vlppl.py`：Python 比较工具回归测试

**官方接缝。**

- 根 `CMakeLists.txt`：登记默认 OFF 的 `REEX_VISION_PERPLEXITY`
- `tools/CMakeLists.txt`：仅开关开启时加入 `tools/reex-vision-perplexity/`
- `common/common.h`：登记 `LLAMA_EXAMPLE_VISION_PERPLEXITY`
- `common/arg.cpp`：登记 CLI/completion，复用 MTMD/mmproj、模板、输出、warmup 与 reference/KL 参数；专用 `-f` 只写 `prompt_file`，不调用 `read_file`；reasoning 默认 OFF，仍允许显式覆盖

---

## 测试、脚本、文档

**自有、不合进官方语义。**

- 测试：`tests/reex/`、`tests/oracle/`
- DIV 精度诊断：`tests/reex/src/test-reex-div-precision.cpp` 先将测试适配器与真实 CPU/CUDA
  `GGML_OP_DIV` 做位级校验，再对当前 reciprocal LUT 的 `fast`、一/二次 NR 和
  一/二次 NR + 商余差补偿报告 cosine、MSE、MAE 和 ULP 分布；输入 suite 覆盖
  `[1,2)`、安全宽指数、全部 normal 指数、随机 finite/subnormal 输入、subnormal 与
  overflow 聚焦范围、RN halfway 和特殊/边界值，并按 normal、subnormal、零、非有限
  参考值分别计数。另有无 native-div 的 DIV 专用归一化模式：尾数域查 LUT、NR、
  一/二次商补偿、FP32 尾项/FP64 精度上界、精确整数中点选择、特殊值规则和整数 RNE
  pack；`nr1-bound` 穷举全部 `2^23` 个分母尾数并对残差界和定向商做 CPU/CUDA
  交叉检查，`norm_nr1_exact1` 验证单次相邻中点选择。CUDA 诊断 kernel/API
  位于 `ggml/src/ggml-cuda/reex/reex_lut.{cu,test.h}`；普通诊断 variant 不直接改变生产
  DIV，`production` variant 则位级比对 `GGML_REEX_LUT_DIV_HIGH_PRECISION` 的真实 helper。
  该文件只构建诊断 target，不登记 CTest pass/fail 门禁。
- 脚本：`scripts/reex/`（验证入口 `reex_validate.sh`、LUT 矩阵与数据集辅助脚本、`gguf_store_native_f32_as_bf16.py`）。同步工具与测试统一放在下述 skill 的 `scripts/` 中。
- 文档：`docs/reex/`（本目录）

同步 skill：[`skills/reex/reex-upstream-sync/`](../../skills/reex/reex-upstream-sync/SKILL.md) 保存可安装的技能源码；其 `scripts/` 包含 `sync_official.py` 入口、snapshot/trial/resolutions/validation 模块及测试，`assets/` 包含验证配置示例。技能编排官方远端目标核实、独立缓存 clone/fetch、旧同步分支归档或恢复，以及语义迁移、候选验证与方案修订；已有官方工作区只读，驱动本身不 fetch。功能合同与来源 manifest 仍在本项目文档中维护，不包含定时调度，无官方源码接缝。流程和调用方式见 [sync.md](sync.md)。

**官方接缝。** `tests/CMakeLists.txt` 只 `add_subdirectory(reex)`；`tests/reex/CMakeLists.txt` 按开关加内部测试，并在 `GGML_REEX_LUT` 下登记
`test-reex-div-precision` 诊断 target；各层 CMake 已在对应模块列出。

---

## 构建开关一览

定义在 `ggml/CMakeLists.txt` 和根 `CMakeLists.txt`。

| 开关                                                            | 默认      | 模块                                                    |
| --------------------------------------------------------------- | --------- | ------------------------------------------------------- |
| `GGML_USE_REEX_Q64`                                           | ON        | Q64 及 GLM-ASR 文本 R3/R4 旋转                         |
| `GGML_REEX_BF16_SCALE`                                        | ON        | Q64 Legacy 权重及 CUDA 激活 `d/s` 用 BF16               |
| `GGML_REEX_LUT`                                               | ON        | LUT                                                     |
| `GGML_REEX_LUT_SEGMENTS`                                  | 16        | LUT 段数                                                |
| `GGML_REEX_LUT_NATIVE_*`                                      | OFF       | 单算子退回 native                                       |
| `GGML_REEX_LUT_FP32_OUTPUT` / `GGML_REEX_LUT_QUADRATIC_FIT` | OFF       | LUT 数值形态                                            |
| `GGML_REEX_LUT_SFU`                                           | ON        | DSP SFU 定点 LUT；要求`GGML_REEX_LUT`                 |
| `GGML_REEX_LUT_SFU_TANH`                                      | ON        | 专用 tanh LUT（sigmoid/silu 跟）；要求 SFU LUT          |
| `GGML_REEX_LUT_DIV_HIGH_PRECISION`                             | ON        | DSP SFU RCP + NR1 + exact-select RN DIV；要求 SFU LUT   |
| `GGML_REEX_GEMM` / `GGML_REEX_GEMM_ACTIVATION`              | OFF / Q16 | GEMM                                                    |
| `GGML_REEX_BF16_PIPELINE`                                     | ON        | 层间 BF16 总线                                          |
| `GGML_REEX_BF16_FMA`                                          | OFF       | BF16`__hfma2`（decode mmvf + 2D/3D SIMT GEMM）     |
| `GGML_REEX_GDN_STEP_BF16`                                     | ON        | GDN state BF16；BF16×BF16 走 `reex_gdn_bf16_mm`（HFMA2） |
| `GGML_REEX_LINEAR_ATTN_FIXED_SIM`                             | OFF       | Linear Attention 定点仿真：S/V/conv/QK INT8，Decode δ INT16；要求 BF16 scale |
| `REEX_TURBOQUANT`                                             | OFF       | TurboQuant                                              |
| `REEX_SAGE_A8W8`                                              | ON        | 文本及音频 SageAttention A8W8，运行时分别启用          |
| `REEX_SAGE_VISION`                                            | OFF       | 视觉 SageAttention                                      |
| `REEX_VISION_PERPLEXITY`                                      | OFF       | MTMD 多模态 VLPPL 评测工具                              |
| `REEX_TEXT_LOGITS`                                           | OFF       | 独立原始 F32 文本 logits 评测工具                       |
| `REEX_AUDIO_ADAPTERS`                                         | OFF       | 原生音频 loader/图/输入适配、显式数学和投影输出 R1     |
| `REEX_AUDIO_ADAPTER_TESTS`                                    | OFF       | 独立旧音频/视觉图兼容探针                               |
| `REEX_HW_CONVERT` / `REEX_GEMM_DATAGEN`                     | OFF       | 离线工具                                                |
| `REEX_Q64_HW_DUMP`                                            | 关        | 编译期 MMVQ dump                                        |

运行时 / CLI（不进 CMake）：`REEX_Q64_PSUM_BITS`、`LLAMA_REEX_Q64_TRACE`、`LLAMA_REEX_PAD_TRACE`、`REEX_DUMP_*`、`REEX_CUSTOM_UNIFIED_SPLIT`、`REEX_TQ_*`、`LLAMA_REEX_SAGE_A8W8`、`LLAMA_REEX_SAGE_AUDIO`、`LLAMA_REEX_SAGE_GROUP`、`LLAMA_REEX_SAGE_VISION`、`--reex-ppl-prefill-decode`、`--reex-outtype-all`、`--vision-quant-sidecar`、`--vision-quant-mode`、`--vision-scale-dtype`、`--vision-fallback-dtype`、`--vision-quant-pad`。

离线架构选择（不进 CMake）：`GlmAsrForConditionalGeneration` 语言解码器及现代音频
转换，由精确架构选择；`llm_quant.glmasr_nano.export/verify` 为显式离线配对/校验入口，
不新增离线编译选项。历史配对元数据的 `REEX_GLM_ASR_NANO` 身份字符串保留；原生
扩展使用通用 `REEX_AUDIO_ADAPTERS`，不能将历史字符串当作 CMake 选项。

---

## 合官方时优先看的接缝文件

实现隔离在 `reex/` 的，整目录拷过去即可。下面这些官方文件每次都要对照移植：

1. `ggml/include/ggml.h`（类型号、`GGML_OP_REEX_WHT`、`GGML_OP_REEX_FIXED_QUANT_ROUNDTRIP`、`GGML_TYPE_COUNT`）、`ggml/include/ggml-reex-sage.h`
2. `ggml/src/ggml.c`、`ggml-quants.c`
3. `ggml/src/ggml-cpu/ggml-cpu.c`、`ggml-cpu.cpp`、`ops.cpp`
4. `ggml/src/ggml-cuda/ggml-cuda.cu`、`mmvq.cu`、`mmvf.cu`、`common.cuh`、`mmq.cu`/`mmq.cuh`、`convert.cu`、`getrows.cu`、`cpy.cu`、`set-rows.cu`、`fattn.cu`/`fattn-*.cuh`、`gated_delta_net.cu`、`ssm-conv.cu`、`unary.cu`/`unary.cuh`、`rope.cu`、`norm.cu`、`mean.cu`、`reduce_rows.cuh`、`softmax.cu`、`topk-moe.cu`
5. `src/llama-quant.cpp`、`llama-model-loader.cpp`、`llama-kv-cache.cpp`、`llama-graph.cpp`、`llama-graph.h`、`llama-context.cpp`、`llama-model.cpp`
6. `src/models/models.h`（GDN 归一化 helper）、`qwen35.cpp`、`qwen35moe.cpp`、`qwen3next.cpp`、`qwen3moe.cpp`、`delta-net-base.cpp`
7. `common/arg.cpp`、`common/common.cpp`、`common/debug.cpp`、`common/common.h`
8. `tools/CMakeLists.txt`、`tools/quantize/quantize.cpp`、`tools/perplexity/perplexity.cpp`、`tools/perplexity/CMakeLists.txt`
9. `conversion/base.py`、`conversion/__init__.py`、`conversion/llama.py`、`conversion/ultravox.py`、`convert_hf_to_gguf.py`、`gguf-py/gguf/constants.py`
10. 各层 `CMakeLists.txt`（含 `ggml/CMakeLists.txt`、`ggml/src/CMakeLists.txt`、CPU/CUDA、`src/`、`tests/CMakeLists.txt`）
11. `tools/mtmd/mtmd-graph.h`、`mtmd-impl.h`、`mtmd-model.cpp`、`mtmd-graph.cpp`、`mtmd-subcontext.cpp`、`CMakeLists.txt`、`mtmd.cpp`、`mtmd-helper.cpp`、`mtmd-cli.cpp`、`models/qwen3vl.cpp`
12. `vendor/hash/hash.h`、`vendor/hash/hash.cpp`（GLM-ASR 单文件音频量化的流式载荷摘要）

更新日期：2026-12-28。

## 2026-09-16 上游同步的接口迁移

已同步官方 `e13469a323147aed0c93f5b4efde10fcc379e977`；[manifest](official-merge-log/official-baseline.json) 已记录该基线。完整迁移记录见 [本期日志](official-merge-log/20260916-e13469a.md)。

- FLASH_ATTN_EXT 官方稀疏注意力上限使用 op_params[4]；REEX Sage Vision 标记迁移到 [5]，调用者继续使用 setter/getter。
- TurboQuant 向量注意力实例接入官方 K/V 类型选择器；RoPE 的 LUT/BF16 钩子保留官方 offset 与 inplace 语义。
- KV cache 的官方 name_tag 参数之后追加可选 REEX cparams；混合缓存与 ISWA 调用点同步迁移。
- 官方量化按行分块读取；REEX SSM conv 的小张量先转置，再复用分块量化并写入交换后的 GGUF 维度。普通张量保留官方内存上限机制。
- indexed-hybrid 构造继续透传 REEX cparams 与自定义 split；视觉两次 offset RoPE 后统一 BF16 舍入，保留官方 debug 与 REEX 导出两种格式。
- 小模型同步门禁的 KL 仅在同步后计算：BF16 对同步前 BF16 logits，Q8_0_64 对同步前 Q8_0_64 logits，不使用基线自身 KL。

## 2026-10-09 上游同步的接口迁移

已同步官方 `5e1d74043eb84f5f82471a1c5d4c8171a4c0fcba`；[manifest](official-merge-log/official-baseline.json) 记录该基线。完整迁移与验证见 [本期日志](official-merge-log/20261009-5e1d740.md)。

- 官方 batch API 迁到 `llama_batch_ext` / `common_batch`；REEX prefill-decode PPL/KL helper 与 vision-perplexity 文本路径使用 `llama_process(..., batch.get())`。
- 官方 GDN CUDA 每个 warp 处理 4 个 state column；REEX BF16/LUT/fixed/Q8 state 逻辑按 `lanes_per_col` 子组归约，禁止跨 column 混合量化 scale。
- 官方 MMVQ shared-expert fusion、FWHT helper 与 MMVF `warp_size` 接口已接入；Legacy Q64 no-PDL、strict vision Q64 和各 REEX 薄分发保留。
- Norm/RoPE 采用官方超大 channel/sample grid 循环，REEX div/rsqrt 在 reduction 后执行；unary 统一采用官方 BF16 与 arbitrary-stride 分发。
- MoE cache slots、training-aware K/V、NextN crop、HRM_TEXT/CLEF 预算和 OpenJev 注册已迁移；Qwen3.5 继续使用 REEX 较高图节点预算。
- `llama-perplexity` 保留官方 stdout KL 统计，并额外向 stderr 写唯一 `Mean KLD` 摘要，维持冻结同步驱动的机器可读门禁。
