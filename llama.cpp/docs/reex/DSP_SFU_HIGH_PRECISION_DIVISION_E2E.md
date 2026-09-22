# DSP SFU 高精度 FP32 除法设计与验证

更新日期：2026-08-31。

本文只回答三个问题：高精度除法怎么实现、单算子精度是否成立、端到端效果如何。端到端主实验只保留 reciprocal LUT，其他 LUT 全部关闭。

## 1. 高精度除法方案

### 1.1 设计目标

硬件已有一套 DSP SFU reciprocal LUT。现有 fast DIV 为：

```text
q_fast = numerator * reciprocal_lut(denominator)
```

它能覆盖模型常规范围，但没有 reciprocal 精度补偿、完整 FP32 缩放和最终 RN 舍入。高精度模式的目标是：

- 保留 DSP SFU LUT，不换成 CUDA native divide；
- 有限数据通路不使用 FP64；
- 覆盖 normal、subnormal、zero、overflow、Inf 和 NaN；
- 最终结果符合 FP32 round-to-nearest, ties-to-even；
- 高精度模式由独立宏控制，默认 fast 行为不变。

新增宏：

```text
GGML_REEX_LUT_DIV_HIGH_PRECISION
```

依赖关系：

```text
GGML_REEX_LUT_DIV_HIGH_PRECISION
    => GGML_REEX_LUT=ON
    => GGML_REEX_LUT_SFU=ON
    => GGML_REEX_LUT_NATIVE_RECIPROCAL=OFF
```

两种 REEX DIV 模式为：


| 模式                 | 数据通路                                                  |
| ------------------ | ----------------------------------------------------- |
| high-precision OFF | `a * selected_reciprocal_LUT(b)`                      |
| high-precision ON  | DSP SFU seed + NR1 + RNE pack + exact neighbor select |




### 1.2 总体数据通路

```text
FP32 a, b
  -> classify / special-value bypass
  -> normalize |a|, |b| to ma, mb in [1, 2)
  -> 128-entry DSP SFU reciprocal LUT: r0 ~= 1/mb
  -> NR1: e = FMA.RN(-mb, r0, 1)
           r1 = FMA.RN(r0, e, r0)
  -> quotient candidate: qm = MUL.RN(ma, r1)
  -> integer exponent restore + RNE pack
  -> exact comparison with candidate and one adjacent midpoint
  -> ties-to-even, sign and special-value mux
  -> FP32 q
```

关键设计决策是：NR1 只提高 reciprocal；要得到正确的最终 `RN(a/b)`，仍必须使用 numerator 对商候选做一次精确邻值选择。只计算一个高精度 reciprocal 后广播乘法，不能保证每个 quotient 都正确舍入。

### 1.3 分类与归一化

先从原始位模式拆出 sign、exponent 和 fraction。特殊值旁路为：


| 输入条件                                    | 输出                            |
| --------------------------------------- | ----------------------------- |
| 任一输入为 NaN                               | canonical qNaN `0x7fc00000`   |
| `0/0`、`Inf/Inf`                         | canonical qNaN                |
| `Inf/finite_nonzero`、`finite_nonzero/0` | 带 `sign(a) XOR sign(b)` 的 Inf |
| `0/finite_nonzero`、`finite/Inf`         | 带结果符号的 zero                   |


有限非零输入统一写成：

```text
|a| = ma * 2^Ea
|b| = mb * 2^Eb
ma, mb in [1, 2)
```

normal 输入补 hidden bit；subnormal 输入先对 fraction 做 CLZ 和左移，再修正指数。LUT 始终只接收 `[1,2)` 的 denominator mantissa，避免原始极端指数在 NR 前造成 zero、Inf 或 FTZ。

### 1.4 DSP SFU reciprocal 和 NR1

RCP 表固定为 128 行，索引使用 fraction 高 7 bit，本段局部坐标使用低 16 bit。每行包含 `c0/c1/c2` 三个定点系数，执行现有 DSP SFU 二次插值：

```text
index = fraction[22:16]
xl    = fraction[15:0]
xl2   = ((xl * xl) >> 17) & 0x7fff
poly  = c0 + ((-c1 * xl) >> 13) + ((c2 * xl2) >> 15)
r0    = pack_sfu_rcp(poly)
```

插值中的有符号扩展、算术右移、27-bit wrap 和输出 bit slice 都属于硬件数值协议，不能在 RTL 优化时改变。

一次 Newton-Raphson（牛顿–拉夫逊迭代） 使用两次 single-rounding FP32 FMA：

```text
e  = FMA.RN(-mb, r0, 1.0)
r1 = FMA.RN( r0,  e, r0)
```

不能随意改写成 MUL + ADD；如果硬件没有 FP32 FMA.RN，必须按真实中间位宽重新建立误差界。

全部 `2^23` 个 denominator mantissa 扫描得到：

```text
max |1 - mb*r0| / 2^-24 = 1.63558721542
max |1 - mb*r1| / 2^-24 = 0.999999880791 < 1
```

因此当前固定 SFU 表经过 NR1 后，商候选最多偏离正确结果一个相邻 FP32 值，不需要 NR2 或多次邻值循环。

### 1.5 候选 pack 与 exact-select-once

尾数候选为：

```text
qm = MUL.RN(ma, r1)
Eq = Ea - Eb
qc = pack_rne(qm * 2^Eq)
```

指数恢复使用整数 RNE pack，不使用可能 FTZ 的浮点 `ldexp`：

- normal：重写 exponent；
- subnormal：右移 significand，并使用 guard/round/sticky 和 LSB 做 ties-to-even；
- underflow：产生 signed zero；
- overflow：先产生 Inf 候选，再由 exact select 判断应为 max-finite 还是 Inf。

最终修正不执行除法。将 FP32 幅值表示成 dyadic：

```text
|a| = Sa * 2^A
|b| = Sb * 2^B
M   = Sm * 2^Mexp
```

真实商与候选或中点的比较转化为：

```text
Sa * 2^(A-B) ? (Sb * Sm) * 2^Mexp
```

输入 significand 最多 24 bit，中点 significand 最多 25 bit，右侧乘积最多 49 bit，可用 64-bit 整数数据通路完成。选择步骤为：

1. 精确比较真实商和 `qc`，确定修正方向；
2. 构造 `qc` 与相邻值的精确中点；
3. 比较真实商和中点；
4. 中点相等时按 candidate LSB 执行 ties-to-even；
5. 最多移动一个 FP32 邻值。

zero/min-subnormal、min-normal 下边界、2 的幂下边界和 max-finite/Inf 必须使用各自的 midpoint 公式，不能统一套普通 normal ULP。

### 1.6 建议硬件流水级


| 流水级   | 工作                              | 主要资源                            |
| ----- | ------------------------------- | ------------------------------- |
| C0    | sign/exponent/fraction 拆分和特殊值分类 | 比较器、优先级逻辑                       |
| C1    | normal/subnormal 归一化，计算 `Ea-Eb` | CLZ、桶形移位、指数加减                   |
| C2    | 128-entry RCP LUT 和定点二次插值       | ROM、定点乘加和移位                     |
| C3-C4 | NR1                             | 一个 FP32 FMA 复用两拍，或两个 FMA        |
| C5    | quotient MUL.RN 和整数 RNE pack    | FP32 MUL、G/R/S pack             |
| C6-C7 | candidate 比较、midpoint 比较        | 可复用的 `24x25` 整数乘法器、约 50-bit 比较器 |
| C8    | ties-to-even、符号和特殊值 mux         | 加减 1、选择器                        |


面积优先实现可复用一个 FP32 FMA/MUL 单元和一个整数乘法器。吞吐优先实现可以共享 denominator 的 classify、normalize、LUT 和 NR 状态，但每个 numerator 仍要独立执行 candidate MUL、pack 和 exact select。

### 1.7 软件接口与模型接入

共享实现和两个窄接口为：

```text
CPU : ggml_div_lut_f32_REEX(a, b)
CUDA: ggml_cuda_div_reex(a, b)
```


| 职责                | 文件                                                                                     |
| ----------------- | -------------------------------------------------------------------------------------- |
| CPU/CUDA 共用硬件算术核心 | `[ggml/include/reex/ggml-reex-sfu-div.h](../../ggml/include/reex/ggml-reex-sfu-div.h)` |
| CPU wrapper       | `[ggml/src/ggml-cpu/reex/reex_div.cpp](../../ggml/src/ggml-cpu/reex/reex_div.cpp)`     |
| CUDA wrapper      | `[ggml/src/ggml-cuda/reex/reex_div.cuh](../../ggml/src/ggml-cuda/reex/reex_div.cuh)`   |
| CMake 依赖检查        | `[ggml/CMakeLists.txt](../../ggml/CMakeLists.txt)`                                     |


只替换 `GGML_OP_DIV` 不够：

- Qwen3.5-9B 主图基本没有显式 `GGML_OP_DIV`；
- sigmoid/SiLU、softmax、FlashAttention 和 RMSNorm 都在 kernel 内形成商；
- Qwen3.5-35B-A3B 的 MoE `DIV` 会被 CUDA top-k fusion 消费。

因此本轮统一接入范围包括：

```text
GGML_OP_DIV / CPU-CUDA vector DIV
mean / Norm / GroupNorm / RMSNorm / RMSNorm backward
sigmoid / SiLU / SwiGLU-OAI
softmax
FlashAttention common / vec / tile / MMA / partial-combine
top-k MoE fusion
fused RMSNorm + RoPE
RoPE / MRoPE / YaRN optional device quotient
DSV4 hyper-connection normalization
```

两个目标 Qwen 在本轮 BF16、default-RoPE 配置下的 device quotient 已统一。仍保留 native `/` 的边界只有：

- host 建图或 kernel launch 时计算一次的常量，例如 `1/sqrt(head_dim)`；
- 本轮关闭的动态量化和量化格式 scale；
- 整数 shape、stride、tile 和 index 除法，它们不属于 FP32 divider。



## 2. 单算子实验



### 2.1 实验目的与配置

单算子实验依次验证三个问题：

1. 当前 DSP SFU seed 经 NR1 后，候选是否最多相差一个 ULP；
2. exact-select-once 是否能在完整 FP32 范围恢复正确 RN；
3. 最终生产 helper 和真实 CPU/CUDA `GGML_OP_DIV` 是否走同一实现。

测试程序：

```text
tests/reex/src/test-reex-div-precision.cpp
```

指标：Cosine、MSE、MAE、Mean/Percentile/Max ULP、bit exact 和 semantic exact。输入 suite 包括：


| suite           | 输入范围                               |
| --------------- | ---------------------------------- |
| normalized      | `a,b` 尾数位于 `[1,2)`                 |
| safe-wide       | 宽 exponent，但参考商保持 normal           |
| wide            | normal/subnormal/zero/overflow 混合  |
| subnormal-focus | 输入或输出集中在 subnormal/underflow 边界    |
| overflow-focus  | max-finite/Inf 舍入边界                |
| full-finite     | 随机完整有限 FP32 bit pattern            |
| edge            | `0`、subnormal、normal 边界、Inf、NaN 组合 |
| rn-boundary     | halfway、ties-to-even 和相邻值定向样例      |




### 2.2 三轮实验口径

三轮实验不能混为同一个 “Max ULP” 结论：


| 实验                 | 输入量                                     | 验证对象                                | 结论                                   |
| ------------------ | --------------------------------------- | ----------------------------------- | ------------------------------------ |
| `nr1-bound`        | `2^23` 个 denominator × 11 个定向 numerator | NR1 后 quotient candidate            | candidate Max ULP = 1；大于 1 ULP 数量为 0 |
| `norm_nr1_exact1`  | 每 backend `50,332,484` 个正式输入            | 诊断版 normalize + NR1 + exact1        | CPU/CUDA 最终 Max ULP = 0              |
| `production` final | 每 backend `6,292,292` 个输入               | 真实 CPU/CUDA DIV 和 production helper | high 最终 Max ULP = 0                  |


前面所说的 “Max ULP = 1” 指 exact select 之前的候选；“Max ULP = 0” 指 exact select 之后的最终商，口径并不矛盾。

最终 production 命令：

```bash
<build>/bin/test-reex-div-precision \
  --backend both \
  --suite all \
  --variant production \
  --samples 1048576 \
  --label <sfu-fast-production-final|sfu-high-production-final>
```



### 2.3 最终结果

下表将 fast 和 high 放在同一口径下直接比较。每个指标均按 `CPU / CUDA` 排列；
`semantic exact` 将不同 NaN payload 视为相同的 NaN 语义。


| suite           | 模式       | Cosine（CPU / CUDA）                        | MSE（CPU / CUDA）           | MAE（CPU / CUDA）           | Mean ULP（CPU / CUDA）  | Max ULP（CPU / CUDA）             | semantic exact（CPU / CUDA） |
| --------------- | -------- | ----------------------------------------- | ------------------------- | ------------------------- | --------------------- | ------------------------------- | -------------------------- |
| normalized      | SFU fast | `0.9999999999999998 / 0.9999999999999998` | `2.1994e-15 / 2.1994e-15` | `2.3625e-08 / 2.3625e-08` | `0.2852 / 0.2852`     | `2 / 2`                         | `71.500% / 71.500%`        |
| normalized      | SFU high | `1 / 1`                                   | `0 / 0`                   | `0 / 0`                   | `0 / 0`               | `0 / 0`                         | `100% / 100%`              |
| safe-wide       | SFU fast | `0.9999999999999991 / 0.9999999999999991` | `3.2141e19 / 3.2141e19`   | `4.5159e8 / 4.5159e8`     | `0.2843 / 0.2843`     | `2 / 2`                         | `71.593% / 71.593%`        |
| safe-wide       | SFU high | `1 / 1`                                   | `0 / 0`                   | `0 / 0`                   | `0 / 0`               | `0 / 0`                         | `100% / 100%`              |
| wide            | SFU fast | `0.9999999999999991 / 0.9999999999999991` | `3.4515e59 / 3.4515e59`   | `2.5858e28 / 2.5858e28`   | `2.3829e6 / 2.4098e6` | `1,078,250,106 / 1,078,250,106` | `78.296% / 74.066%`        |
| wide            | SFU high | `1 / 1`                                   | `0 / 0`                   | `0 / 0`                   | `0 / 0`               | `0 / 0`                         | `100% / 100%`              |
| subnormal-focus | SFU fast | `0.9924125 / 0.9333498`                   | `4.8413e-79 / 4.1266e-78` | `2.7922e-41 / 6.4609e-40` | `1.9303e4 / 4.6044e5` | `24,254,308 / 24,254,308`       | `95.889% / 9.611%`         |
| subnormal-focus | SFU high | `1 / 1`                                   | `0 / 0`                   | `0 / 0`                   | `0 / 0`               | `0 / 0`                         | `100% / 100%`              |
| overflow-focus  | SFU fast | `0.9999999999999997 / 0.9999999999999997` | `6.0486e61 / 6.0486e61`   | `3.8223e30 / 3.8223e30`   | `0.2977 / 0.2977`     | `2 / 2`                         | `81.409% / 81.409%`        |
| overflow-focus  | SFU high | `1 / 1`                                   | `0 / 0`                   | `0 / 0`                   | `0 / 0`               | `0 / 0`                         | `100% / 100%`              |
| full-finite     | SFU fast | `0.99946136 / 0.99946136`                 | `1.9987e71 / 1.9987e71`   | `2.4663e33 / 2.4663e33`   | `2.3642e6 / 3.5296e6` | `1,079,139,542 / 1,090,389,922` | `78.221% / 73.930%`        |
| full-finite     | SFU high | `1 / 1`                                   | `0 / 0`                   | `0 / 0`                   | `0 / 0`               | `0 / 0`                         | `100% / 100%`              |
| edge            | SFU fast | `0.9918371 / 0.9918371`                   | `5.7437e73 / 5.7437e73`   | `1.1253e36 / 1.1253e36`   | `4.1724e7 / 1.6141e8` | `1,073,741,823 / 1,258,291,198` | `62.245% / 53.571%`        |
| edge            | SFU high | `1 / 1`                                   | `0 / 0`                   | `0 / 0`                   | `0 / 0`               | `0 / 0`                         | `100% / 100%`              |
| rn-boundary     | SFU fast | `0.9999999999999996 / 0.9999999999999996` | `6.5589e-15 / 6.5589e-15` | `3.6680e-08 / 3.6680e-08` | `1.9358e6 / 1.9358e6` | `8,388,608 / 8,388,608`         | `38.462% / 15.385%`        |
| rn-boundary     | SFU high | `1 / 1`                                   | `0 / 0`                   | `0 / 0`                   | `0 / 0`               | `0 / 0`                         | `100% / 100%`              |


fast 在 normal 结果上主要为 0-1 ULP，最坏 2 ULP；完整范围的大 ULP 来自
subnormal、underflow、overflow 和特殊值语义。CUDA fast 受 `-use_fast_math` FTZ
影响，subnormal 明显差于 CPU。high 在所有 suite、CPU/CUDA backend 的有限结果上
均为 Max ULP=0；`edge` 的 semantic exact 为 100%，bit exact 为 85.204%，差异只来自
生产 helper 将所有 NaN 规范为 canonical qNaN。

单算子结论：当前固定 DSP SFU 表使用 `NR1 + integer RNE pack + exact-select-once` 已能恢复完整 FP32 RN 商，不需要 NR2、FP64 或 native CUDA divide。

完整日志：

```text
/tmp/reex_div_e2e_logs/sfu-fast-single-op-final.log
/tmp/reex_div_e2e_logs/sfu-high-single-op-final.log
```

详细误差推导和更大样本历史实验见：

- `[CUDA_DIVISION_NR_ANALYSIS.md](CUDA_DIVISION_NR_ANALYSIS.md)`
- `[CUDA_DIVISION_ROUNDING_MODES_RESEARCH.md](CUDA_DIVISION_ROUNDING_MODES_RESEARCH.md)`



## 3. 端到端实验



### 3.1 实验问题与变量控制

本轮只研究 reciprocal LUT 和高精度补偿。`exp/log/rsqrt/sqrt/sin/cos` 均回到 CUDA native math，不再使用 LUT。


| 变体                   | `GGML_REEX_LUT` | native reciprocal | 其他五类 native fallback | 高精度 DIV | 用途                                                 |
| -------------------- | --------------- | ------------------- | ------------- | -------------------- | -------------------------------------------------- |
| native BF16          | OFF             | 不适用                 | 不适用           | OFF                  | 原生基准                                               |
| no-LUT route control | ON              | ON                  | ON            | OFF                  | 量化 REEX 公共路由本身的差异，不使用任何 LUT                        |
| DIV-only fast        | ON              | OFF                 | ON            | OFF                  | 只保留 DSP SFU reciprocal LUT，执行 `a * rcp_lut(b)`     |
| DIV-only high        | ON              | OFF                 | ON            | ON                   | 只保留 DSP SFU reciprocal LUT，增加 NR1、RNE pack 和精确邻值选择 |


这里“其他五类 native fallback”具体为：

```text
GGML_REEX_LUT_NATIVE_EXP=ON
GGML_REEX_LUT_NATIVE_LOG=ON
GGML_REEX_LUT_NATIVE_RSQRT=ON
GGML_REEX_LUT_NATIVE_SQRT=ON
GGML_REEX_LUT_NATIVE_SIN_COS=ON
```

DIV-only fast/high 另有：

```text
GGML_REEX_LUT_SFU=ON
GGML_REEX_LUT_NATIVE_RECIPROCAL=OFF
```

因此从 LUT 选择维度看，唯一启用的表是 reciprocal LUT。no-LUT route control 是实验后补充的控制组：它表明 `GGML_REEX_LUT=ON` 即使不使用任何 LUT，也不保证与 `GGML_REEX_LUT=OFF` 逐位一致，因为部分 kernel 会改写除法表达式或执行位置。

### 3.2 模型与数据

两份模型均采用 `--reex-outtype-all` 的全 tensor BF16 口径：


| 模型              | GGUF                                                                              | bytes          | SHA-256                                                            | F32/BF16 tensor 数 |
| --------------- | --------------------------------------------------------------------------------- | -------------- | ------------------------------------------------------------------ | ----------------- |
| Qwen3.5-9B      | `/mnt/data1/share/models/Qwen/Qwen3.5-9B/GGUF/Qwen3.5-9B-BF16-all.gguf`           | 18,405,156,608 | `1d551ab9679be82f77b8e01de4de12f48d60889a0773bca129a3ded961ac5243` | `0 / 442`         |
| Qwen3.5-35B-A3B | `/mnt/data1/share/models/Qwen/Qwen3.5-35B-A3B/GGUF/Qwen3.5-35B-A3B-BF16-all.gguf` | 71,021,493,888 | `4a61f4d6fc29866cf46d51315a70bc84f5e37866ca675179eec869ff0b0140b4` | `0 / 753`         |


数据集：

```text
/mnt/data1/share/datasets/model_evaluation/CCI2-Data/data/cci2-00000-of-00178.ppl32x4096.raw
/mnt/data1/share/datasets/model_evaluation/wikitext-103-v1/test-00000-of-00001.raw
```

当前 `llama-perplexity` 不提供 `--no-nextn` 运行参数。普通 PPL 构造 target 主图，不启用 `graph_mtp`，GGUF 中附带的 NextN tensor 不参与本轮前向。

### 3.3 构建和公共运行配置

四套均从 commit `dc8497b9a23a4b64042711c47349c73af8d859bf` 的同一工作树构建。

公共配置：

```text
CMAKE_BUILD_TYPE=Release
CMAKE_CUDA_ARCHITECTURES=90-real
GGML_CUDA=ON
GGML_NATIVE=OFF
GGML_USE_REEX_Q64=ON
GGML_REEX_GEMM=OFF
GGML_REEX_BF16_PIPELINE=OFF
GGML_REEX_BF16_FMA=OFF
GGML_REEX_LINEAR_ATTN_FIXED_SIM=OFF
REEX_TURBOQUANT=OFF
REEX_SAGE_VISION=OFF
```

Q64 统一编译为 ON 是为规避仓库既有链接依赖；两个模型只有 BF16 tensor，不执行 Q64。Sage A8W8 按仓库配置被编译，但 `LLAMA_REEX_SAGE_A8W8` 未设置，运行时关闭。


| 变体                   | build 目录                     | `llama-perplexity` SHA-256                                         |
| -------------------- | ---------------------------- | ------------------------------------------------------------------ |
| native               | `/tmp/reex_div_e2e_baseline` | `81f4317f36c1417aec15147fa4671897480c952ae58eb73ee261219b185d3955` |
| no-LUT route control | `/tmp/reex_divonly_nolut`    | `8c5ad266d45f71f5e3078e19b0d195d8546c2be2cb746ec795e5dedfaf5b942c` |
| DIV-only fast        | `/tmp/reex_divonly_fast`     | `be30cf7fc49146d026bb7a3f6212c60c55b2f456e1bbf8479f82a67e92299de1` |
| DIV-only high        | `/tmp/reex_divonly_high`     | `733ae13e345ec54e88baf1f43e5541ab0a87bbaa7e98242ef7e4819c89c7994c` |


公共运行参数严格固定为：

```text
-ngl 99 -c 4096 --chunks 32 -b 2048 -ub 512 -t 8 -fa auto
```

PPL/KLD 比较命令模板：

```bash
CUDA_VISIBLE_DEVICES=0 <build>/bin/llama-perplexity \
  --kl-divergence \
  --kl-divergence-base <native.kld> \
  -m <bf16.gguf> \
  -f <dataset.raw> \
  -ngl 99 -c 4096 --chunks 32 \
  -b 2048 -ub 512 -t 8 -fa auto
```

每个模型和数据集先由 native 构建生成一份基准 logits，再用同一份基准比较 control、fast 和 high。`.kld` 使用压缩 logits，程序打印的 `Mean PPL(base)` 会轻微偏离独立 native PPL；表中 native PPL 使用无压缩的 standalone 结果，KLD 比较仍使用完全相同的基准文件。

### 3.4 实验前接口覆盖结论


| 模型              | 图 DIV                | kernel 内 quotient                            | fusion 边界                           | 结论                               |
| --------------- | -------------------- | -------------------------------------------- | ----------------------------------- | -------------------------------- |
| Qwen3.5-9B      | 主图未发现显式 DIV          | sigmoid/SiLU、RMSNorm、softmax/FATTN 已接 helper | RMSNorm+RoPE 已接 helper              | 不依赖 `GGML_OP_DIV` 也能命中高精度路径      |
| Qwen3.5-35B-A3B | MoE `norm_w` 会生成 DIV | sigmoid/SiLU、RMSNorm、softmax/FATTN 已接 helper | top-k MoE 和 RMSNorm+RoPE 均已接 helper | binary 和 fusion route 都不会绕过高精度路径 |


正式 kernel 不加入原子调用计数器，因为它会改变 softmax/FATTN 调度。覆盖判定使用源码接缝、模型构图、fusion 匹配和 route 日志共同完成。

### 3.5 PPL、KLD 和 token 概率结果

全部正式任务均使用 `ctx=4096, chunks=32`，正常退出且没有 CUDA error、NaN 或 OOM。KLD、RMS Δp 和 Same top p 均相对 native 压缩 logits 基准计算。


| 模型              | 数据集          | 变体             | PPL                    | Mean KLD              | RMS Δp           | Same top p        |
| --------------- | ------------ | -------------- | ---------------------- | --------------------- | ---------------- | ----------------- |
| Qwen3.5-9B      | WikiText-103 | native         | `7.629176 ± 0.081320`  | 基准                    | 基准               | 基准                |
|                 |              | no-LUT control | `7.627183 ± 0.081285`  | `0.000450 ± 0.000211` | `0.530 ± 0.139%` | `99.681 ± 0.022%` |
|                 |              | DIV-only fast  | `7.629567 ± 0.081325`  | `0.000964 ± 0.000243` | `0.738 ± 0.119%` | `99.638 ± 0.023%` |
|                 |              | DIV-only high  | `7.629167 ± 0.081302`  | `0.000910 ± 0.000309` | `0.697 ± 0.122%` | `99.669 ± 0.022%` |
| Qwen3.5-9B      | CCI2         | native         | `12.183028 ± 0.138627` | 基准                    | 基准               | 基准                |
|                 |              | no-LUT control | `12.185168 ± 0.138668` | `0.000138 ± 0.000054` | `0.239 ± 0.034%` | `99.643 ± 0.023%` |
|                 |              | DIV-only fast  | `12.183826 ± 0.138656` | `0.000239 ± 0.000065` | `0.260 ± 0.034%` | `99.664 ± 0.023%` |
|                 |              | DIV-only high  | `12.181865 ± 0.138603` | `0.000189 ± 0.000039` | `0.261 ± 0.032%` | `99.646 ± 0.023%` |
| Qwen3.5-35B-A3B | WikiText-103 | native         | `6.1083 ± 0.05859`     | 基准                    | 基准               | 基准                |
|                 |              | no-LUT control | `6.110965 ± 0.058634`  | `0.004554 ± 0.000489` | `1.951 ± 0.109%` | `98.473 ± 0.048%` |
|                 |              | DIV-only fast  | `6.087620 ± 0.058311`  | `0.007275 ± 0.000720` | `2.353 ± 0.119%` | `98.234 ± 0.051%` |
|                 |              | DIV-only high  | `6.101795 ± 0.058504`  | `0.007320 ± 0.000641` | `2.419 ± 0.126%` | `98.188 ± 0.052%` |
| Qwen3.5-35B-A3B | CCI2         | native         | `10.9140 ± 0.12188`    | 基准                    | 基准               | 基准                |
|                 |              | no-LUT control | `10.906588 ± 0.121803` | `0.003067 ± 0.000386` | `1.376 ± 0.085%` | `98.261 ± 0.051%` |
|                 |              | DIV-only fast  | `10.920756 ± 0.122006` | `0.003501 ± 0.000274` | `1.549 ± 0.095%` | `98.043 ± 0.054%` |
|                 |              | DIV-only high  | `10.899154 ± 0.121647` | `0.003930 ± 0.000476` | `1.668 ± 0.104%` | `98.067 ± 0.054%` |


这里的 `Same top p` 是每个 token 的 argmax/Top-1 一致率，不是 nucleus sampling 的 `top_p=0.95`。

### 3.6 结果解释

首先，LUT 变量已经收敛：fast/high 中只有 reciprocal 使用 DSP SFU LUT，其他五类 LUT 均关闭。上一轮“全部 SFU LUT 打开”的数字不再用于最终除法归因。

其次，no-LUT route control 相对 native 仍有非零差异，且 35B 更明显。这不是隐藏的其他 LUT，而是 `GGML_REEX_LUT` 公共接线会让部分 kernel 从原表达式切换到统一 helper；例如 native softmax/FATTN 的部分路径使用一次 native reciprocal 后广播乘法，而 high 路径对每个 numerator 执行正确舍入除法。数学目标更精确并不意味着与原实现的逐步舍入轨迹相同。

high 相对 fast 的观测变化为：


| 模型 / 数据集               | PPL high vs fast | native-KLD 幅值变化 | RMS Δp 变化 | Same top p 变化 |
| ---------------------- | ---------------- | --------------- | --------- | ------------- |
| 9B / WikiText-103      | `-0.00524%`      | `-5.60%`        | `-5.56%`  | `+0.031 pp`   |
| 9B / CCI2              | `-0.01610%`      | `-20.92%`       | `+0.38%`  | `-0.018 pp`   |
| 35B-A3B / WikiText-103 | `+0.23285%`      | `+0.62%`        | `+2.80%`  | `-0.046 pp`   |
| 35B-A3B / CCI2         | `-0.19781%`      | `+12.25%`       | `+7.68%`  | `+0.024 pp`   |


表中的 KLD 是 high 和 fast 各自相对同一 native 基准的幅值变化，并不是直接计算的 `KLD(high || fast)`。四组结果没有显示高精度模式在端到端指标上单向占优；PPL 和 Top-1 变化也都小于程序打印的 chunk 统计量。端到端实验只能说明模型敏感度，不能替代第 2 节的完整 FP32 单算子结论：DIV-only high 的正式输入仍为 Max ULP = 0。

完整日志位于：

```text
/tmp/reex_div_e2e_logs/kld-divonly/
```



### 3.7 MoE 路由边界定点实验

为解释 35B-A3B 上 high 的 native-KLD 不总是低于 fast，进一步对 CCI2 中包含
最大 high-KLD token 的第 23 个 4096-token block 做了定点实验。原始 token 区间为
`[90112, 94208)`；最小 fixture 重新 tokenize 后的 token 数量和 FNV-1a hash
`03de538ac63b33df` 均与原数据一致。

该实验只评估这个 block，因此下面的 Mean KLD 是单 block 结果，不能与 3.5 节的
32 chunks 累计均值直接比较：


| 模式            | Mean KLD   | Max KLD     | 99.9% KLD  | PPL        |
| ------------- | ---------- | ----------- | ---------- | ---------- |
| DIV-only fast | `0.006637` | `2.169960`  | `1.271117` | `7.036825` |
| DIV-only high | `0.027896` | `18.210880` | `5.508121` | `7.034328` |


关闭 CUDA graph、在 fused top-k 热路径内同步回读，以及在非 fused argsort 完成后
同步回读，三种运行的 KLD 均逐值保持上述结果。这排除了 CUDA graph 非确定性和
`cb_eval` 打断 fusion 两个干扰因素。每个 target token 使用预测它的
`state_pos = target_pos - 1` 对齐到对应 microbatch 和 router 行。

Qwen3.5-35B-A3B 的 router 没有 selection bias，softmax 又保持 logit 次序，因此
可以直接使用原始 router logit 的第 8 名减第 9 名作为 top-k margin。high 的五个
最大 KLD token 均发生了 expert 集合翻转：


| target position | high KLD    | 首次翻转层 | fast 丢失 / high 新增 expert | fast margin | high margin | L0-L37 中集合不同的层数 |
| --------------- | ----------- | ----- | ------------------------ | ----------- | ----------- | --------------- |
| `3347`          | `18.210880` | `L9`  | `213 / 126`              | `0.006873`  | `0.007101`  | `25`            |
| `3289`          | `15.668686` | `L12` | `163 / 167`              | `0.003169`  | `0.006076`  | `24`            |
| `3317`          | `5.598171`  | `L12` | `8 / 24`                 | `0.013327`  | `0.002204`  | `24`            |
| `3175`          | `3.641436`  | `L16` | `80 / 74`                | `0.009465`  | `0.012317`  | `16`            |
| `3234`          | `1.402034`  | `L14` | `26 / 8`                 | `0.009192`  | `0.035642`  | `21`            |


这里的“首次翻转”已同时检查生产 fallback 的 L0-L2 和 fused 的 L3-L37；五个
token 在 L0-L2 的 expert 集合完全相同。全 block 的路由差异从 L0 的
`16/4096` 增长到 L37 的 `764/4096`，`3459/4096` 个 token 至少在 L0-L37
的一层发生过 expert 集合变化。在 L3-L37 fused 数据中，每个曾翻转 token 的首次
观测翻转处，两套结果较小的 top-8/top-9 margin 中位数为 `0.001624`，`97.10%`
小于 `0.01`。

MoE 不是最初的连续数值误差来源，而是离散放大器。上述五个 token 在 L0-L2 虽然
expert 集合相同，router score 已经不同；到 L3 时原始 logits 的最大绝对差为
`0.00666-0.01082`。差异先由前面的除法数据流进入隐藏状态，随后在很小的 top-k
margin 上改变 expert ID；一次翻转又会让后续层接收不同的专家输出，形成级联。

这也解释了 high 为何不保证更接近 native 端到端结果：

- high 保证的是每个独立 FP32 `a/b` 的 IEEE RN 正确性；
- native softmax、FlashAttention 和 top-k MoE 的部分路径实际先计算一次
`inv_sum = 1/sum`，再对所有 numerator 执行 `numerator * inv_sum`；
- high 则对每个 numerator 独立执行正确舍入的 `numerator/sum`，其舍入轨迹本来就
不要求与 native 的“倒数广播乘法”逐位一致；
- fast 保留相同的倒数广播拓扑，某些 token 上 LUT 误差会偶然更接近 native，经过
BF16 边界和 MoE top-k 离散选择后，局部偶然优势可能被放大为 KLD 尾部差异。

因此，端到端 native-KLD 衡量的是“与当前 CUDA 数据流有多像”，不是 divider 的
IEEE 正确性。当前结果不否定 high 的单算子 Max ULP=0，也不支持删除 NR1、RNE pack
或 exact-select。若硬件目标还包括逐步复现 CUDA，应另设“高精度 reciprocal 一次、
广播 MUL.RN”的兼容模式做对照；它和正确舍入的通用除法是两个不同规格。

清理观测代码后的最终复现日志为：

```text
/tmp/reex_route23_fast_final_clean.log
/tmp/reex_route23_high_final_clean.log
```
