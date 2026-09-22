# REEX CUDA 除法精度补偿分析

> 状态说明：本文保留高精度除法从默认关闭实验项演进到产品能力的分析过程。
> 当前产品合同已经完成全范围验证，并将
> `GGML_REEX_LUT_DIV_HIGH_PRECISION` 默认设为 ON；当前配置以
> [OUR_CHANGES.md](OUR_CHANGES.md) 为准。

## 结论

当前 REEX 除法与 CUDA 快速除法只有**计算拓扑**相同：先查 LUT 得到近似倒数，再乘分子。它不一定具有 CUDA `div.approx.f32` 的精度。

- NVIDIA PTX 规定 `div.approx.f32` 按 `a * (1/b)` 计算，并在规定除数范围内保证最大 2 ULP。
- REEX 默认配置（16 段线性拟合、LUT 核心输出先舍入到 FP16）实测可达到约 13029 ULP，不能称为 CUDA fast divide 的精度等价实现。
- 默认多项式 LUT 约只有 10 位可靠初始精度，**一次 Newton–Raphson 不够**；建议使用“两次倒数 NR + 一次商余差补偿”。
- `GGML_REEX_LUT_SFU` 的 RCP 初值已经达到最大 1 ULP，建议使用“一次倒数 NR + 一次商余差补偿”。
- 对当前实际参考的“63 段 + 二次拟合 + FP32 output”和 SFU 两套配置，8M 组以
  归一化值为主体的 FP32 单算子实验均表明“一次倒数 NR + 一次商余差补偿”已经与 host IEEE FP32 参考
  位一致；第二次 NR 没有带来额外收益。这个结果不外推到较弱的 LUT 配置或完整 FP32 域。
- 只细化倒数仍不等于精准除法。即使倒数已经是最接近的 FP32 值，`a * round(1/b)` 也可能与 `round(a/b)` 相差 1 ULP；必须继续使用商的余差修正。
- 本仓库 CUDA target 全局使用 `-use_fast_math`。高精度路径必须显式使用 `fma.rn.f32`。
  `div.rn.f32` 只是一条软件保底基线，不是硬件 LUT 除法的必需组成；无 native-div 目标可用
  “尾数域除法 + 特殊值规则 + 整数 RNE pack”覆盖完整范围，见第 16 节。

第一阶段曾建议实现一个默认关闭的 `GGML_REEX_LUT_DIV_HIGH_PRECISION` 开关，只改变真正的 `GGML_OP_DIV` 调用点，不无条件改变共享 reciprocal helper。当时的合理契约是“普通有限输入达到 faithful/correct-near-rounded 精度”；完成全范围位级验证后，该开关已进入默认开启的产品合同。

## 1. 当前实现

CUDA 二元除法当前在 [`binbcast.cu`](../../ggml/src/ggml-cuda/binbcast.cu) 中执行：

```cpp
return a * ggml_cuda_reciprocal_lut_mixed_fp16_reex(b);
```

CPU 对应路径位于：

- [`binary-ops.cpp`](../../ggml/src/ggml-cpu/binary-ops.cpp)
- [`vec.h`](../../ggml/src/ggml-cpu/vec.h)

倒数核心位于：

- CUDA：[`reex_lut.cuh`](../../ggml/src/ggml-cuda/reex/reex_lut.cuh)
- CPU：[`reex_lut_normalized.cpp`](../../ggml/src/ggml-cpu/reex/reex_lut_normalized.cpp)
- DSP SFU：[`ggml-reex-sfu-lut.h`](../../ggml/include/reex/ggml-reex-sfu-lut.h)

默认多项式路径先把输入归一化到 `[1, 2)`，查分段线性/二次表，然后重建指数。未启用 `GGML_REEX_LUT_FP32_OUTPUT` 时，LUT 核心输出会先做一次 FP16 RNE roundtrip。这使初值误差明显大于 NVIDIA `rcp.approx.f32` 的误差。

倒数 helper 还被 sigmoid、softmax、attention、RoPE、MoE 归一化等路径共享。因此直接在 helper 内加入 NR 会同时改变大量组合算子的数值和性能，而不只是 `GGML_OP_DIV`。

## 2. CUDA 语义与本仓库构建语义

NVIDIA PTX ISA 区分：

```ptx
div.approx.f32  d, a, b;  // 快速近似
div.full.f32    d, a, b;  // 全范围近似，会缩放操作数
div.rn.f32      d, a, b;  // IEEE round-to-nearest-even
```

官方规定：

- `div.approx.f32` 计算 `d = a * (1/b)`；当 `|b|` 位于 `[2^-126, 2^126]` 时最大误差为 2 ULP。
- `div.full.f32` 通过缩放操作数覆盖完整输入范围，最大误差为 2 ULP，但不完全符合 IEEE 754。
- `div.rn.f32` 提供 IEEE 754 RNE 语义。
- `rcp.approx.f32` 在完整输入范围内最大误差为 1 ULP。

但本仓库 [`ggml/src/ggml-cuda/CMakeLists.txt`](../../ggml/src/ggml-cuda/CMakeLists.txt) 使用：

```cmake
set(CUDA_FLAGS -use_fast_math -extended-lambda)
```

NVIDIA NVCC 文档明确说明 `--use_fast_math` 隐含：

```text
--ftz=true --prec-div=false --prec-sqrt=false --fmad=true
```

因此，“默认 CUDA C++ `/` 是精准除法”只适用于未关闭 precise division 的默认编译设置，不能直接套用到本仓库。

本机 CUDA 13.0、目标 `sm_120` 的编译对照也验证了这一点：

- 不使用 `-use_fast_math` 时，普通 FP32 `/` 的常规有限数路径包含 `MUFU.RCP`、倒数 NR、商余差补偿和异常检查。
- 使用本仓库 `-use_fast_math` 后，普通 `/` 变成：

```text
MUFU.RCP
FMUL.FTZ
```

这项 SASS 结果只说明 CUDA 13.0 对 `sm_120` 的实际 lowering，不是所有 CUDA 版本和架构的固定 ABI。

## 3. Newton–Raphson 倒数补偿

令 LUT 初值为：

```text
r0 ~= 1 / b
```

定义乘法残差：

```text
e0 = 1 - b*r0
```

一次 Newton–Raphson 更新为：

```text
r1 = r0 * (2 - b*r0)
   = r0 + r0*(1 - b*r0)
```

若在精确算术中 `e0 = 1 - b*r0`，则：

```text
1 - b*r1 = e0^2
```

也就是每次迭代理论上把误差平方，正确位数约翻倍。约 10 位精度的初值经过一次迭代约变成 20 位，经过两次才足以覆盖 FP32 的 24 位有效精度。

### 3.1 必须用 FMA 形式

推荐写成：

```cpp
float e = fma_rn(-b, r, 1.0f);
r       = fma_rn( r, e, r);
```

而不是：

```cpp
r = r * (2.0f - b * r);
```

原因是后者会先舍入 `b*r`，再做接近 1 的相减，残差中的有效位容易丢失。PTX `fma.rn.f32` 对乘积和加法只在最后舍入一次，正适合计算这种小残差。

本仓库启用了 `-use_fast_math`，建议新增与现有 `ggml_cuda_fmul_rn_ieee_reex` 同风格的显式 PTX helper：

```cpp
static __device__ __forceinline__ float ggml_cuda_fma_rn_ieee_reex(
        float a, float b, float c) {
    float result;
    asm("fma.rn.f32 %0, %1, %2, %3;"
        : "=f"(result) : "f"(a), "f"(b), "f"(c));
    return result;
}
```

CPU 对照应使用 `std::fma`，并保持与 CUDA 相同的运算顺序。

## 4. 为什么只做 NR 仍不够

倒数的正确舍入值乘以分子，不一定等于除法的正确舍入值：

```text
RN(a * RN(1/b)) != RN(a/b)
```

例如 `a = 10.0f`、`b = 3.0f`：

```text
r0 = 0x3eaaaaab  // 最接近 1/3 的 FP32
r1 = 0x3eaaaaab  // 一次 FP32 NR 后位模式不变

q0 = RN(10*r1) = 0x40555556  // 3.3333334922790527
RN(10/3)       = 0x40555555  // 3.3333332538604736
```

因此原调研文档中用理想高精度中间值展示 NR 的例子，不能代表实际 FP32 指令序列。真实 FP32 路径还需要商余差补偿。

## 5. 商余差补偿

先得到初步商：

```text
q0 = a*r
```

再用 FMA 计算余差：

```text
rem = a - b*q0
```

真实商满足：

```text
a/b = q0 + rem/b ~= q0 + rem*r
```

所以补偿商为：

```cpp
float q0  = fma_rn(a, r, 0.0f);
float rem = fma_rn(-b, q0, a);
float q1  = fma_rn(r, rem, q0);
```

CUDA 13.0、`sm_120` 下，未启用 fast math 的普通 FP32 `/` 在常规有限数路径中实测为：

```text
MUFU.RCP  r0, b
FCHK      ..., a, b
FFMA      e,   -b, r0, 1
FFMA      r1,  r0, e,  r0
FFMA      q0,  a,  r1, 0
FFMA      rem, -b, q0, a
FFMA      q1,  r1, rem, q0
```

`FCHK` 命中的特殊值或危险指数进入更长的缩放/修正路径。这说明 CUDA 的常规路径并非“只做一次 NR”，而是“倒数 NR + 商余差补偿”；完整范围还需要单独处理。

## 6. 针对当前 LUT 的位级实验

### 6.1 方法

实验严格复现当前默认 LUT 的运算顺序：

- 16 段线性 reciprocal 表；
- FP32 `b*x` 后 FP32 `+c`，禁止收缩为 FMA；
- LUT 核心结果做 FP16 RNE roundtrip；
- 对 `[1, 2)` 内全部 `2^23` 个 FP32 尾数穷举倒数；
- 对归一化正数 `a,b in [1,2)` 做 2000 万组确定性伪随机除法；
- 参考值为 host IEEE FP32 RNE `/`。

这是针对当前表和普通归一化输入的实验，不是对所有符号、指数、特殊值的完整证明。

### 6.2 默认多项式 LUT

倒数穷举结果：

| 路径 | 最大 ULP | 最大相对误差 | 与参考位一致 |
| --- | ---: | ---: | ---: |
| LUT `r0` | 8900 | `7.834e-4` | 998 / 8388608 |
| 一次 NR `r1` | 6 | `7.147e-7` | 4192909 / 8388608 |
| 两次 NR `r2` | 1 | `1.192e-7` | 8388593 / 8388608 |

除法随机结果：

| 路径 | 最大 ULP | 与参考位一致 |
| --- | ---: | ---: |
| 当前 `a*r0` | 13029 | 2532 / 20000000 |
| 一次 NR 后 `a*r1` | 11 | 8534264 / 20000000 |
| 一次 NR + 商余差补偿 | 1 | 19999990 / 20000000 |
| 两次 NR 后 `a*r2` | 1 | 14589391 / 20000000 |
| 两次 NR + 商余差补偿 | 0 | 20000000 / 20000000 |

这组数据说明：默认 LUT 不能只加一次 NR；推荐两次 NR 后再补偿商。

### 6.3 DSP SFU LUT

SFU reciprocal 对 `[1,2)` 尾数穷举：

| 路径 | 最大 ULP | 与参考位一致 |
| --- | ---: | ---: |
| SFU `r0` | 1 | 7620372 / 8388608 |
| 一次 NR `r1` | 0 | 8388608 / 8388608 |

归一化随机除法中：

- 当前 `a*r0` 最大 2 ULP；
- 一次 NR 后只乘仍可能有 1 ULP；
- 一次 NR + 商余差补偿在上述样本中与参考位一致。

因此 SFU 路径的一次 NR 已足够细化倒数，但仍需商余差补偿。

## 7. 软件最小改动接入方式

本节记录使用精准慢路径的最小软件改动方案。对于不能接受 native divide 的硬件探索，
应采用第 16 节的联合归一化方案，而不是本节的回退。

### 7.1 开关和作用域

第一阶段新增的选项如下；当前产品默认值已经改为 ON：

```cmake
option(GGML_REEX_LUT_DIV_HIGH_PRECISION
       "ggml: compensate REEX LUT division with NR and quotient residual"
       ON)
```

约束：

```cmake
if (GGML_REEX_LUT_DIV_HIGH_PRECISION AND NOT GGML_REEX_LUT)
    message(FATAL_ERROR "GGML_REEX_LUT_DIV_HIGH_PRECISION requires GGML_REEX_LUT=ON")
endif()
```

把宏以 target-local 方式传给 CPU/CUDA backend。显式关闭时保持 fast DIV 对照路径。

不建议第一版直接在 `ggml_*_reciprocal_lut_*` 内无条件加入 NR，因为该 helper 同时服务于 sigmoid、softmax、attention 等算子。高精度 DIV 应在真实除法调用点展开补偿序列，符合 [`OUR_CHANGES.md`](OUR_CHANGES.md) 的“热路径替换写在调用点”规则。

可以抽取显式 `fma.rn` 和 `div.rn` 这种低层算术原语，但不要新增覆盖整个热路径的 `REEX_DIV()` 通用包装宏。

### 7.2 CUDA 普通有限数路径

建议逻辑如下；最终代码应直接放在 `binbcast.cu::op_div` 的 REEX 接缝中：

```cpp
float r = ggml_cuda_reciprocal_lut_mixed_fp16_reex(b);

// 特殊值、倒数为 0/Inf、危险的溢出/下溢中间值走精准慢路径。
if (!ordinary_finite_division(a, b, r)) {
    return ggml_cuda_div_rn_ieee_reex(a, b);
}

// 第一次 NR：两条 RN FMA。
float e = ggml_cuda_fma_rn_ieee_reex(-b, r, 1.0f);
r       = ggml_cuda_fma_rn_ieee_reex( r, e, r);

#if REEX_DIV_NEEDS_NR2
// 默认 16 段 polynomial/FP16-core 初值约 10 位，需要第二次 NR；当前
// 63 段 quadratic/FP32-output 和 SFU 配置的单算子实验不需要这一轮。
e = ggml_cuda_fma_rn_ieee_reex(-b, r, 1.0f);
r = ggml_cuda_fma_rn_ieee_reex( r, e, r);
#endif

float q0 = ggml_cuda_fma_rn_ieee_reex(a, r, 0.0f);
if (!safe_intermediate(q0, a)) {
    return ggml_cuda_div_rn_ieee_reex(a, b);
}

const float rem = ggml_cuda_fma_rn_ieee_reex(-b, q0, a);
return ggml_cuda_fma_rn_ieee_reex(r, rem, q0);
```

精准慢路径应显式写 PTX：

```cpp
static __device__ __forceinline__ float ggml_cuda_div_rn_ieee_reex(
        float a, float b) {
    float result;
    asm("div.rn.f32 %0, %1, %2;"
        : "=f"(result) : "f"(a), "f"(b));
    return result;
}
```

不能写普通 `a/b` 作为精准回退，因为本仓库的 `-use_fast_math` 会把它降成 `MUFU.RCP + FMUL.FTZ`。

### 7.3 CPU 对照路径

在 `binary-ops.cpp::op_div` 使用相同的 NR 次数与运算顺序：

```cpp
float e = std::fma(-b, r, 1.0f);
r       = std::fma( r, e, r);
// 默认 polynomial 再迭代一次
float q0  = std::fma(a, r, 0.0f);
float rem = std::fma(-b, q0, a);
return std::fma(r, rem, q0);
```

异常/危险范围在 CPU 上可回退普通 `a/b`。`vec.h` 中的 F32/F16 除法定义也应保持同一模式，避免未来调用后出现两套 REEX DIV 语义。

## 8. 特殊值与全范围问题

NR 不能无条件作用于所有输入。例如 `b=0` 时 LUT 倒数为 Inf，随后 `fma(-0, Inf, 1)` 会产生 NaN，破坏有限非零数除零应得到 Inf 的语义。

至少需要覆盖：

- `a` 或 `b` 为 NaN；
- `+0/-0`；
- `+Inf/-Inf`；
- subnormal 输入与结果；
- 倒数先溢出，但 `a/b` 本身有限；
- 倒数先下溢为 0，但 `a/b` 本身非零；
- 初步商位于溢出/下溢舍入边界。

第一阶段最稳妥的做法是：普通有限安全区走 LUT 补偿，其他情况显式 `div.rn.f32` 回退。

如果目标硬件不允许任何 native divide，而要完整模拟 `div.full`/精准除法，则需要第二阶段的联合归一化路径：

1. 分别把 `a`、`b` 拆成符号、`[1,2)` 尾数和指数；
2. 只对归一化的 `b` 尾数查 reciprocal LUT；
3. 在尾数域做 NR、初步商和余差补偿；
4. 用 `exp_a-exp_b` 一次性重建商的指数；
5. 对最终 subnormal、overflow 和 RNE 边界单独舍入；
6. 特殊值走显式结果表。

这种做法避免先物化 `1/b` 时的溢出/下溢，但实现和验证成本明显高于第一阶段。

## 9. 正确舍入的边界

“两次 NR + 商余差补偿”在当前归一化随机实验中达到 0 ULP，但这还不是完整 FP32 域的证明。

建议明确区分两个目标：

- **高精度/faithful 模式**：有限安全区要求不超过 1 ULP；两次 NR + 商补偿足够有余量。
- **IEEE `div.rn.f32` 等价模式**：所有输入要求位一致，必须完成特殊值、全指数、subnormal、overflow、underflow 和 halfway tie 的验证；必要时增加最终相邻浮点数选择/舍入修正。

若产品只需要“加入 CUDA 精准除法中的补偿思想”，开关名应使用 `HIGH_PRECISION` 或 `COMPENSATED`，在门禁完成前不要命名为 `IEEE_DIV`。

## 10. 修改文件清单

实现时建议修改：

1. `ggml/CMakeLists.txt`
   - 登记 `GGML_REEX_LUT_DIV_HIGH_PRECISION`，产品默认 ON；
   - 校验依赖 `GGML_REEX_LUT`。
2. `ggml/src/ggml-cuda/CMakeLists.txt`
   - 给 `ggml-cuda` 添加 target-local compile definition。
3. `ggml/src/ggml-cpu/CMakeLists.txt`
   - 给 CPU backend 添加相同 definition。
4. `ggml/src/ggml-cuda/reex/reex_lut.cuh`
   - 增加显式 `fma.rn.f32`、`div.rn.f32` 低层 helper；
   - 不无条件改变 reciprocal helper 的语义。
5. `ggml/src/ggml-cuda/binbcast.cu`
   - 在 `op_div` 的现有 REEX BEGIN/END 接缝中加入补偿序列。
6. `ggml/src/ggml-cpu/binary-ops.cpp`
   - 对齐 CPU `op_div`。
7. `ggml/src/ggml-cpu/vec.h`
   - 对齐遗留 F32/F16 vector divide 定义。
8. `tests/reex/src/test-reex-div.cpp`（建议新增）
   - 独立验证 fast/compensated/special/full-range 行为。
9. `tests/reex/CMakeLists.txt`
   - 只在对应开关打开时登记测试。
10. `docs/reex/OUR_CHANGES.md`
    - 更新 LUT 模块的“做什么 / 自有文件 / 官方接缝”、开关表和测试说明。

所有官方文件改动继续使用成对的 `REEX BEGIN/END` 标记；默认关开关时保持官方/当前路径不变。

## 11. 测试建议

### 11.1 位级正确性

CUDA target 使用 `-use_fast_math`，测试 oracle 不能在 device 端写普通 `/`。可选择：

- host 侧预先生成 IEEE FP32 参考位；或
- device 侧显式内联 `div.rn.f32`。

至少加入以下定向用例：

- `10/3`：能发现“倒数已正确但商仍差 1 ULP”；
- `a=0x3fe6a73b, b=0x3f89f35e`；
- `a=0x3fcce68f, b=0x3faaa2a2`：能覆盖一次 NR + 一次商补偿仍差 1 ULP 的默认 LUT 样本；
- 四种符号组合；
- `+0/-0`、Inf、NaN；
- min/max normal、min/max subnormal、max finite；
- 相同极小数相除应为 1，而不能因倒数先溢出而得到 Inf；
- overflow、underflow 与 halfway tie 邻域。

### 11.2 分层门禁

建议分三层：

1. `[1,2)` 全尾数穷举 reciprocal，分别验证 `r0/r1/r2`；
2. 分层抽样 `a/b`，覆盖每个指数、符号和边界尾数；
3. 模型级 PPL/KLD 与吞吐测试，确认高精度 DIV 的真实收益和代价。

现有 `test-reex-lut` 主要验证单输入 reciprocal/rsqrt，`test-backend-ops` 的 DIV 输入集中在 `[0.9,1.1]` 且误差门限较宽，不能替代新的位级 DIV 测试。

### 11.3 SASS 与性能

用 `cuobjdump --dump-sass` 检查：

- 高精度普通路径确实出现预期数量的 `FFMA`；
- 没有被 `-use_fast_math` 重新拆成不符合预期的 FTZ 运算；
- 精准慢路径保留异常/范围处理；
- 分别测默认 polynomial 的两次 NR 和 SFU 的一次 NR。

默认 polynomial 高精度路径相对当前 `LUT + FMUL` 增加约 6 个 FMA 类算术操作：两轮 NR 共 4 个 FMA，商余差补偿再增加 2 个 FMA。SFU 路径少一轮 NR，增加约 4 个 FMA。最终吞吐影响仍需以 kernel benchmark 为准。

## 12. 对原 CUDA 除法调研文档的建议修订

原文总体分层是正确的，但建议补充三点：

1. 把“典型精准路径”明确写成“倒数 NR + 商余差补偿”，不要让读者误以为只要把倒数细化到 FP32 再乘即可。
2. 修订 `10/3` 例子：实际 FP32 NR 后 reciprocal 位模式可能不变，必须展示 `q0/rem/q1`。
3. 加入构建选项上下文：CUDA 默认 precise divide 与 `--use_fast_math/--prec-div=false` 的结果不同；分析具体工程时必须先检查编译参数。

## 13. 一手资料

- [NVIDIA PTX ISA：Floating Point Instructions `div`](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-div)
- [NVIDIA PTX ISA：Floating Point Instructions `rcp`](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-rcp)
- [NVIDIA PTX ISA：Floating Point Instructions `fma`](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-fma)
- [NVIDIA NVCC：`--use_fast_math`](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/#use-fast-math-use-fast-math)
- [NVIDIA NVCC：`--prec-div`](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/#prec-div-true-false-prec-div)
- [NVIDIA CUDA Programming Guide：Built-in arithmetic operators](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html#built-in-arithmetic-operators)
- [NVIDIA CUDA Math API：Single Precision Intrinsics](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html)

## 14. 当前两套 LUT 的单算子 DIV 实验

### 14.1 实验配置

2026-08-27 使用新增诊断 target `test-reex-div-precision`，通过真实
`GGML_OP_DIV` 分别运行 CPU 和 CUDA backend。CUDA 设备为 NVIDIA H200 NVL，
compute capability 9.0，CUDA Toolkit 13.0。

两套构建配置为：

| 名称 | 配置 |
| --- | --- |
| `s63_quad_fp32` | `GGML_REEX_LUT=ON`、`GGML_REEX_LUT_SEGMENTS=63`、`GGML_REEX_LUT_QUADRATIC_FIT=ON`、`GGML_REEX_LUT_FP32_OUTPUT=ON`、`GGML_REEX_LUT_SFU=OFF` |
| `sfu` | `GGML_REEX_LUT=ON`、`GGML_REEX_LUT_SFU=ON`；段数、quadratic 和 FP32-output 开关不参与 SFU 计算 |

第一套采用仓库现有 `build_reex_lut_matrix.sh` 的固定 FP32-output 口径。如果实际产品配置
关闭 `GGML_REEX_LUT_FP32_OUTPUT`，它是另一套数值配置，不能直接引用本表。

输入共 8388608 组：除第一个定向用例固定为 `10/3` 外，其余均为确定性伪随机正 normal
FP32，分子、分母位于 `[1,2)`。这种输入隔离尾数/LUT 误差，并避免 MSE、MAE 被大指数值
支配。参考值为 host IEEE
FP32 `/`。本实验没有覆盖零、Inf、NaN、subnormal 和极端指数。

运行命令：

```bash
/tmp/reex_div_s63_quad/bin/test-reex-div-precision \
  --samples 8388608 --label s63_quad_fp32 --backend both --suite normalized

/tmp/reex_div_sfu/bin/test-reex-div-precision \
  --samples 8388608 --label sfu --backend both --suite normalized
```

诊断程序先把测试适配器的 `fast` 输出与真实 CPU/CUDA `GGML_OP_DIV` 逐元素做
位级比较；两端都通过。补偿组直接调用当前构建实际编译的 reciprocal LUT，不使用另造的
近似模型。实验包含五种路径：

| 路径 | 计算序列 |
| --- | --- |
| `fast` | `q = a*r0`，即当前生产除法 |
| `nr1` | 一次 `e=fma(-b,r,1); r=fma(r,e,r)` 后乘法 |
| `nr2` | 两次倒数 NR 后乘法 |
| `nr1_qcomp` | 一次 NR，再做 `rem=fma(-b,q,a); q=fma(r,rem,q)` |
| `nr2_qcomp` | 两次 NR，再做相同商余差补偿 |

CUDA 补偿 kernel 显式使用 `fma.rn.f32`，避免本工程 `-use_fast_math` 改变残差计算语义；
CPU 使用相同顺序的 `std::fma`。这些模式只存在于诊断接口，尚未改变生产
`GGML_OP_DIV`。

### 14.2 实验结果

CPU 与 CUDA 的每一项聚合指标完全相同，所以下表各路径只列一行。

#### 14.2.1 63 段 + quadratic + FP32 output

| 路径 | Cosine | `1-Cosine` | MSE | MAE | Mean ULP | P50 | P90 | P99 | P99.9 | Max ULP | 位精确率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fast` | `0.999999999999979267` | `2.0733361e-14` | `3.2025770e-14` | `1.3394068e-7` | `1.5510093` | 1 | 3 | 5 | 7 | 11 | `20.797384%` |
| `nr1` | `0.999999999999997413` | `2.5865811e-15` | `2.0728222e-15` | `2.2353639e-8` | `0.27082431` | 0 | 1 | 1 | 1 | 1 | `72.917569%` |
| `nr2` | `0.999999999999997413` | `2.5866895e-15` | `2.0728268e-15` | `2.2353674e-8` | `0.27082455` | 0 | 1 | 1 | 1 | 1 | `72.917545%` |
| `nr1_qcomp` | `1` | `0` | `0` | `0` | `0` | 0 | 0 | 0 | 0 | 0 | `100%` |
| `nr2_qcomp` | `1` | `0` | `0` | `0` | `0` | 0 | 0 | 0 | 0 | 0 | `100%` |

#### 14.2.2 DSP SFU LUT

| 路径 | Cosine | `1-Cosine` | MSE | MAE | Mean ULP | P50 | P90 | P99 | P99.9 | Max ULP | 位精确率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fast` | `0.999999999999997280` | `2.7199380e-15` | `2.1953061e-15` | `2.3588711e-8` | `0.28488445` | 0 | 1 | 1 | 1 | 2 | `71.532321%` |
| `nr1` | `0.999999999999997413` | `2.5866895e-15` | `2.0728268e-15` | `2.2353674e-8` | `0.27082455` | 0 | 1 | 1 | 1 | 1 | `72.917545%` |
| `nr2` | `0.999999999999997413` | `2.5866895e-15` | `2.0728268e-15` | `2.2353674e-8` | `0.27082455` | 0 | 1 | 1 | 1 | 1 | `72.917545%` |
| `nr1_qcomp` | `1` | `0` | `0` | `0` | `0` | 0 | 0 | 0 | 0 | 0 | `100%` |
| `nr2_qcomp` | `1` | `0` | `0` | `0` | `0` | 0 | 0 | 0 | 0 | 0 | `100%` |

### 14.3 解读

- 两套 `fast` 路径的 cosine 都非常接近 1；仅看 cosine 无法区分 2 ULP 与 11 ULP，
  MSE/MAE 也不如 ULP 分布直观。
- 63 段二次拟合的 `fast` 最大 11 ULP；一次 NR 后最大降为 1 ULP，MSE 降到原来的
  约 `1/15.45`，MAE 降到约 `1/5.99`。
- SFU 的 `fast` 已经是最大 2 ULP；一次 NR 后最大降为 1 ULP，但位精确率只从
  `71.53%` 提高到 `72.92%`。这印证“倒数变准后只做乘法”仍不能得到正确舍入商。
- 两套配置在 `nr1_qcomp` 下均达到 MSE/MAE/ULP 全零和 100% 位精确。当前样本上
  `nr2_qcomp` 与它完全相同，因此若只支持这两套配置，一次 NR 是更合理的成本点。
- `nr2` 相对 `nr1` 不保证单调改善：FP32 迭代已到舍入极限后，再迭代可能保持不变或
  在相邻表示间变化。最终的商余差补偿才是本轮达到 0 ULP 的关键。
- 上述 100% 只针对以 `[1,2)` 正 normal 随机值为主体并包含 `10/3` 的当前样本集，
  不能表述为完整 IEEE FP32 除法等价；扩大范围后的结果见下一节。
- 本轮到此只保留单算子诊断实现；待结果审核后，再决定生产开关、异常慢路径和端到端实验。

## 15. 扩大输入范围后的单算子实验

### 15.1 新增输入分层

诊断程序增加 `--suite normalized|safe-wide|wide|edge|all`。除第 14 节原有的
`normalized` 外，新增：

| Suite | 样本 | 范围与目的 |
| --- | ---: | --- |
| `safe-wide` | 8388608 | 正负号独立随机；分母指数和目标商指数均匀覆盖 `[-60,60]`，分子指数为两者之和；操作数、倒数中间值和参考商均保持 normal/finite |
| `wide` | 8388608 | 分子、分母独立均匀覆盖正负号、全部 254 个 normal 指数编码和 23 位尾数；参考商允许为 normal、subnormal、带符号零或 Inf |
| `edge` | 784 | 28 个代表值两两组合：`+/-0`、三档 subnormal、min normal 及相邻值、普通值、大有限值、max finite、`+/-Inf`、带符号 quiet NaN |

`wide` 的参考结果构成为：6292052 个 normal、362789 个 subnormal、702468 个零、
1031299 个非有限结果。Cosine/MSE/MAE/ULP 只在实际值和参考值都有限的样本上统计；
另外报告各参考类别的位命中数，以及把任意 NaN payload 视为等价的 semantic exact。

正式运行命令为：

```bash
for suite in safe-wide wide edge; do
  /tmp/reex_div_s63_quad/bin/test-reex-div-precision \
    --samples 8388608 --label s63_quad_fp32 --backend both --suite ${suite}
  /tmp/reex_div_sfu/bin/test-reex-div-precision \
    --samples 8388608 --label sfu --backend both --suite ${suite}
done
```

### 15.2 `safe-wide` 结果

CPU 与 CUDA 的全部指标相同。这里保留 `fast`、`nr1` 和 `nr1_qcomp`；`nr2` 对结论
没有改善，`nr2_qcomp` 与 `nr1_qcomp` 完全相同。

| 配置 | 路径 | Cosine | MSE | MAE | Mean ULP | P99 | Max ULP | 位精确率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 63 段二次 FP32 | `fast` | `0.999999999999986378` | `4.6541435e20` | `2.5523592e9` | `1.5508783` | 5 | 11 | `20.786762%` |
| 63 段二次 FP32 | `nr1` | `0.999999999999999122` | `3.0420543e19` | `4.2804368e8` | `0.27082741` | 1 | 1 | `72.917259%` |
| 63 段二次 FP32 | `nr1_qcomp` | `1` | `4.7314830e-55` | `5.7315675e-31` | `2.145767e-6` | 0 | 1 | `99.999785%` |
| SFU | `fast` | `0.999999999999999082` | `3.2063242e19` | `4.5007484e8` | `0.28478050` | 1 | 2 | `71.543133%` |
| SFU | `nr1` | `0.999999999999999123` | `3.0420543e19` | `4.2804360e8` | `0.27082682` | 1 | 1 | `72.917318%` |
| SFU | `nr1_qcomp` | `1` | `4.7314830e-55` | `5.7315675e-31` | `2.145767e-6` | 0 | 1 | `99.999785%` |

两套 `nr1_qcomp` 都有 8388590 / 8388608 位一致，剩余 18 个结果均只差 1 ULP。
因此扩大符号和安全指数后，合理契约应是 faithful（最大 1 ULP），不能继续宣称 0 ULP。
Cosine 显示为 1 也不能替代 ULP 门禁；跨指数聚合的 MSE/MAE 会被大数值样本支配。

### 15.3 `wide` 结果

下表的“有限位精确”分母为实际值和参考值都有限的 7357309 个样本；“非有限命中”分母
为参考结果非有限的 1031299 个样本。

| 配置 | Backend / 路径 | Cosine | MSE | MAE | Mean ULP | P99 | Max ULP | 有限位精确 | 非有限命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 63 段二次 FP32 | CPU `fast` | `0.999999999999986908` | `4.9199596e60` | `1.4048964e29` | `1.33096` | 5 | 12 | 2348495 | 1031299 |
| 63 段二次 FP32 | CUDA `fast` | `0.999999999999986908` | `4.9199596e60` | `1.4048964e29` | `2.438051e6` | 1517651 | 1079971844 | 2002146 | 1031299 |
| 63 段二次 FP32 | CPU/CUDA `nr1` | `0.999999999999999110` | `3.3353819e59` | `2.4812548e28` | `0.234506` | 1 | 4 | 5637854 | 1031299 |
| 63 段二次 FP32 | CPU/CUDA `nr1_qcomp` | `1` | `1.6199866e-17` | `7.1554293e-12` | `8.84155e-4` | 0 | 1 | 7350804 | 0 |
| SFU | CPU `fast` | `0.999999999999999054` | `3.5221229e59` | `2.6143030e28` | `2.411444e6` | 1 | 1079971844 | 5533872 | 1031299 |
| SFU | CUDA `fast` | `0.999999999999999054` | `3.5221229e59` | `2.6143030e28` | `2.438050e6` | 1517651 | 1079971844 | 5181851 | 1031299 |
| SFU | CPU/CUDA `nr1` | `0.999999999999999110` | `3.3352421e59` | `2.4811170e28` | `2.411444e6` | 1 | 1079971844 | 5619817 | 1031299 |
| SFU | CPU/CUDA `nr1_qcomp` | `1` | `1.2484351e-4` | `1.0366005e-4` | `2.411443e6` | 0 | 1079971844 | 7311719 | 0 |

关键分类结果：

- CUDA 生产 `fast` 乘法受 `-use_fast_math` 的 FTZ 影响，两套配置对 362789 个参考
  subnormal 结果均为 0 个位命中。补偿实验的显式 RN 乘法不会 FTZ。
- 63 段 `nr1_qcomp` 的 normal 命中为 6285615 / 6292052，subnormal 命中为
  362721 / 362789，所有有限误差最大 1 ULP，仍满足 faithful；零全部命中。
- SFU `nr1_qcomp` 的 normal 命中为 6252671 / 6292052，subnormal 命中为
  356580 / 362789，并出现极大 ULP。原因是极大分母的 SFU reciprocal 初值会先下溢为
  0；NR 的 `r <- r + r*(1-b*r)` 无法从 0 恢复。
- 两套无条件 `qcomp` 对 1031299 个非有限参考结果全部不匹配。典型原因是初步商
  `q0=Inf` 后继续算 `rem=fma(-b,q0,a)` 得到 NaN。因此补偿前必须做范围检查，危险输入
  回退显式 `div.rn.f32` 或使用联合归一化算法。

### 15.4 `edge` 定向结果

784 个样本的参考类别为 296 个 normal、72 个 subnormal、136 个带符号零和 280 个
Inf/NaN。混合极端数值时 MSE/MAE 没有良好可解释性，主表使用 semantic exact rate：

| 配置 / Backend | `fast` | `nr1` | `nr2` | `nr1_qcomp` | `nr2_qcomp` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 63 段二次 FP32 / CPU | `65.82%` | `75.51%` | `75.51%` | `66.07%` | `66.07%` |
| 63 段二次 FP32 / CUDA | `52.04%` | `67.35%` | `66.33%` | `57.40%` | `56.63%` |
| SFU / CPU | `62.24%` | `70.92%` | `71.94%` | `59.31%` | `57.91%` |
| SFU / CUDA | `53.57%` | `67.35%` | `67.35%` | `54.72%` | `52.55%` |

这组结果确认当前“先物化完整倒数”拓扑不能对零、Inf、NaN、subnormal 输入无条件执行
NR/商补偿；CPU/CUDA 在极端值上也不能假设自然位一致。软件可采用精准慢路径，而不允许
native divide 的硬件方案需要改变计算拓扑；对应实验见下一节。

## 16. 无 native divide 的归一化全范围实验

### 16.1 实现方法

新增五个只存在于诊断 adapter 的模式；它们的实现路径不包含 `/` 或 `div.rn`：

| 模式 | 计算 |
| --- | --- |
| `norm_fast` | 拆分 `a=ma*2^ea`、`b=mb*2^eb`，只查 `RCP(mb)`，整数 RNE pack |
| `norm_nr1` | `norm_fast` + 一次尾数域 NR |
| `norm_nr1_qcomp` | 一次 NR + 一次尾数域商余差补偿 |
| `norm_nr1_qcomp2` | 一次 NR + 两次商余差补偿 |
| `norm_nr2_qcomp` | 两次 NR + 一次商余差补偿 |

对有限非零输入，分子和分母先拆成 `[1,2)` 尾数与独立指数；subnormal 输入使用 CLZ
归一化。LUT、NR 和商补偿全部在尾数域进行：

```text
r   = RCP_LUT(mb)
e   = fma(-mb, r, 1)
r   = fma(r, e, r)
q0  = ma*r
rem = fma(-mb, q0, ma)
qm  = fma(r, rem, q0)
```

最后用 `ea-eb` 重建指数。normal 结果直接重写指数位；subnormal 使用整数右移及
guard/halfway/LSB 执行 RNE；overflow 生成 Inf。零、Inf、NaN、`0/0`、`Inf/Inf`
通过位分类和结果表处理。参考值仍只在 host oracle 中使用 IEEE FP32 `/`。

这一设计保持原 LUT 表和拟合参数不变，改变的是 DIV 对 reciprocal 的使用方式：SFU 只会
接收到 `mb in [1,2)`，因此不会在 NR 前把倒数下溢为 0 或溢出为 Inf。

### 16.2 `safe-wide` 精度

CPU 与 CUDA 的所有结果相同。两套配置在 `norm_nr1_qcomp` 下均从原方案的
8388590 / 8388608 提升到 8388608 / 8388608 位一致：

| 配置 | 模式 | Cosine | MSE | MAE | Mean ULP | P99 | Max ULP | 位精确率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 63 段二次 FP32 | `norm_fast` | `0.999999999999986378` | `4.6541435e20` | `2.5523592e9` | `1.5508783` | 5 | 11 | `20.786762%` |
| 63 段二次 FP32 | `norm_nr1` | `0.999999999999999122` | `3.0420543e19` | `4.2804368e8` | `0.27082741` | 1 | 1 | `72.917259%` |
| 63 段二次 FP32 | `norm_nr1_qcomp` | `1` | `0` | `0` | `0` | 0 | 0 | `100%` |
| SFU | `norm_fast` | `0.999999999999999082` | `3.2063242e19` | `4.5007484e8` | `0.28478050` | 1 | 2 | `71.543133%` |
| SFU | `norm_nr1` | `0.999999999999999123` | `3.0420543e19` | `4.2804360e8` | `0.27082682` | 1 | 1 | `72.917318%` |
| SFU | `norm_nr1_qcomp` | `1` | `0` | `0` | `0` | 0 | 0 | `100%` |

原路径的 18 个 1-ULP 误差来自在原始指数域计算余差，而不是 LUT 初值不足；移到尾数域后
全部消失。`norm_nr1_qcomp2` 和 `norm_nr2_qcomp` 与 `norm_nr1_qcomp` 完全相同，说明
当前两套配置不需要增加第二轮 NR 或商补偿。

### 16.3 `wide` 精度

CPU/CUDA 指标再次完全相同。`wide` 的各参考类别数量与第 15 节一致。

| 配置 | 模式 | Cosine | MSE | MAE | Mean ULP | P99 | Max ULP | 有限位精确 | 总 semantic exact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 63 段二次 FP32 | `norm_fast` | `0.999999999999986908` | `4.9199596e60` | `1.4048964e29` | `1.3303027` | 5 | 11 | 2348374 / 7357309 | `40.288842%` |
| 63 段二次 FP32 | `norm_nr1` | `0.999999999999999110` | `3.3353819e59` | `2.4812548e28` | `0.23259632` | 1 | 1 | 5646026 / 7357309 | `79.599917%` |
| 63 段二次 FP32 | `norm_nr1_qcomp` | `1` | `2.2152380e-93` | `1.5808466e-48` | `0.00112813` | 0 | 1 | 7349009 / 7357309 | `99.901056%` |
| SFU | `norm_fast` | `0.999999999999999054` | `3.5221229e59` | `2.6143030e28` | `0.24451481` | 1 | 2 | 5559714 / 7357309 | `78.570998%` |
| SFU | `norm_nr1` | `0.999999999999999110` | `3.3352421e59` | `2.4811170e28` | `0.23259591` | 1 | 1 | 5646029 / 7357309 | `79.599953%` |
| SFU | `norm_nr1_qcomp` | `1` | `2.2152380e-93` | `1.5808466e-48` | `0.00112813` | 0 | 1 | 7349009 / 7357309 | `99.901056%` |

`norm_nr1_qcomp` 的分类结果在两套 LUT 间完全相同：

- normal：6292052 / 6292052 位一致；
- subnormal：354489 / 362789 位一致，剩余 8300 个均差 1 ULP；
- 带符号零：702468 / 702468 位一致；
- Inf：1031299 / 1031299 命中；
- 最大有限误差：1 ULP；原 SFU 路径的十亿级 ULP 和 CUDA FTZ 问题均消失。

第二次 NR 和第二次商补偿对这 8300 个 subnormal 误差没有任何改善。当前边界已经从
“reciprocal 精度/指数先丢失”移动到“把已经舍入为 FP32 的 `qm` 再右移成 subnormal 时
缺少额外 guard/sticky 信息”。如果目标是 faithful，当前全范围结果已经达到最大 1 ULP；
如果目标是完整正确舍入，下一步应只探索最终 pack 的额外低位或精确相邻值选择。

### 16.4 `edge` 精度

`norm_nr1_qcomp` 的 CPU/CUDA 结果一致：

| 配置 | Semantic exact | normal | subnormal | zero | Inf/NaN |
| --- | ---: | ---: | ---: | ---: | ---: |
| 63 段二次 FP32 | 756 / 784 (`96.43%`) | 272 / 296 | 68 / 72 | 136 / 136 | 280 / 280 |
| SFU | 780 / 784 (`99.49%`) | 296 / 296 | 68 / 72 | 136 / 136 | 280 / 280 |

所有不一致仍不超过 1 ULP。两次 NR/商补偿均不改善这些定向边界。NaN 使用 canonical
quiet NaN，因此这里采用 semantic exact，而不要求 payload/sign 位与 host oracle 相同。

### 16.5 当前精度结论

- 不需要 native CUDA divide：归一化尾数路径已经完整处理普通数、subnormal 输入、零、
  overflow、Inf 和 NaN，并使 CPU/CUDA 一致。
- 对两套当前 LUT，最低有效组合都是“一次 NR + 一次商余差补偿”；更多迭代没有收益。
- normal 输出在 8M `wide` 随机集中全部位一致；全范围最大误差为 1 ULP。
- 63 段和 SFU 在补偿后得到完全相同的 `wide` 聚合结果，说明剩余瓶颈不是 LUT 初值。
- 尚不能声明完整 IEEE 正确舍入：随机 `wide` 中有 8300 个 subnormal 1-ULP，`edge`
  中也存在少量 1-ULP 边界。下一轮应只研究最终舍入，不再增加 NR/FMA 次数。

更新日期：2026-08-27。

## 17. 正确 RN 最终选择实验

### 17.1 问题与候选方案

第 16 节的 `norm_nr1_qcomp` 已显式使用 RN FMA 和整数 RNE pack，但 `wide` 仍有
8300 个 subnormal 结果差 1 ULP。本轮只扩展诊断 adapter，不改变生产 `GGML_OP_DIV`，
比较以下最终 RN 方案：

| 模式 | 目的 |
| --- | --- |
| `norm_nr1_qcomp` | 第 16 节基线：FP32 NR1 + FP32 qcomp + FP32 RNE pack |
| `norm_nr1_qcomp_f32x2` | 将 qcomp 的精确乘积/求和误差保留为一个 FP32 尾项，最终 subnormal pack 用尾项符号打破 halfway |
| `norm_nr1_qcomp_f64` | qcomp 使用 FP64 中间值，最后由整数逻辑一次性 pack 到 FP32；它是额外精度上界实验，不使用除法 |
| `norm_nr1_exact` | NR1 乘法候选后，不做 qcomp；用原始 FP32 尾数做精确相邻中点比较 |
| `norm_nr1_qcomp_exact` | NR1 + qcomp 候选后做相同精确中点比较，用于判断 qcomp 是否仍有价值 |

`f32x2` 使用 FMA 拆出乘积低项和 TwoSum 求和低项，再把 expansion 重新锚定到单次
FMA 的 `hi`。当前 pack 只在 `hi` 恰好落在 subnormal halfway 时读取 `lo` 的符号。

`exact` 路径不做 native 浮点或整数除法。它把输入表示为：

```text
a = Sa * 2^Ea
b = Sb * 2^Eb
```

对候选 `q` 及其相邻 FP32 的中点 `M = Sm * 2^Em`，比较：

```text
Sa * 2^(Ea-Eb)  ?  Sb * Sm * 2^Em
```

`Sa`、`Sb` 最多 24 位，中点最多 25 位，所以乘积不超过 49 位；当前 CPU/CUDA
诊断实现使用 64 位整数乘法、CLZ、移位和比较。若精确商位于中点，按候选尾数 LSB
选择偶数；零/min-subnormal 和 max-finite/Inf 边界使用各自的精确中点。

### 17.2 新增输入集

除第 16 节的 `safe-wide`、`wide`、`edge` 外，增加：

| Suite | 样本 | 参考结果构成 |
| --- | ---: | --- |
| `subnormal-focus` | 8388608 | normal 466587；subnormal 7456245；零 465776 |
| `overflow-focus` | 8388608 | normal 5243627；Inf 3144981 |
| `full-finite` | 8388608 | 输入指数编码覆盖 0--254，包含随机 subnormal 输入；参考 normal 6275357、subnormal 361708、零 711024、Inf 1040519 |
| `rn-boundary` | 52 | 构造 `0.5/1.5/2.5/... * min-subnormal`、max-subnormal/min-normal 中点、相邻输入及正负号 |

`safe-wide`、`wide`、三个新随机集都固定种子；`edge` 和 `rn-boundary` 为确定性组合。
正式随机集均使用 8388608 个样本，CPU 和 CUDA 逐模式运行。

### 17.3 正式结果

CPU/CUDA 的所有下列指标完全一致。`safe-wide` 和 `overflow-focus` 对全部模式均为
Cosine=1、MSE=MAE=0、Max ULP=0，因此主表列出能够区分方案的 suite：

| 配置 | 模式 | `wide` semantic exact | `subnormal-focus` exact | `full-finite` semantic exact | `edge` semantic exact | Max ULP |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 63 段二次 FP32 | `norm_nr1_qcomp` | 8380308 / 8388608 | 8233382 / 8388608 | 8380504 / 8388608 | 756 / 784 | 1 |
| 63 段二次 FP32 | `norm_nr1_qcomp_f32x2` | 8388608 / 8388608 | 8388608 / 8388608 | 8388608 / 8388608 | 760 / 784 | 1 |
| 63 段二次 FP32 | `norm_nr1_qcomp_f64` | 8388608 / 8388608 | 8388608 / 8388608 | 8388608 / 8388608 | 760 / 784 | 1 |
| 63 段二次 FP32 | `norm_nr1_exact` | 8388608 / 8388608 | 8388608 / 8388608 | 8388608 / 8388608 | 784 / 784 | 0 |
| 63 段二次 FP32 | `norm_nr1_qcomp_exact` | 8388608 / 8388608 | 8388608 / 8388608 | 8388608 / 8388608 | 784 / 784 | 0 |
| SFU | `norm_nr1_qcomp` | 8380308 / 8388608 | 8233382 / 8388608 | 8380504 / 8388608 | 780 / 784 | 1 |
| SFU | `norm_nr1_qcomp_f32x2` | 8388608 / 8388608 | 8388608 / 8388608 | 8388608 / 8388608 | 784 / 784 | 0 |
| SFU | `norm_nr1_qcomp_f64` | 8388608 / 8388608 | 8388608 / 8388608 | 8388608 / 8388608 | 760 / 784 | 1 |
| SFU | `norm_nr1_exact` | 8388608 / 8388608 | 8388608 / 8388608 | 8388608 / 8388608 | 784 / 784 | 0 |
| SFU | `norm_nr1_qcomp_exact` | 8388608 / 8388608 | 8388608 / 8388608 | 8388608 / 8388608 | 784 / 784 | 0 |

所有 `exact` 行在 `safe-wide`、`wide`、`subnormal-focus`、`overflow-focus`、
`full-finite`、`edge` 和 `rn-boundary` 上都是：

- Cosine=1；
- MSE=0；
- MAE=0；
- Mean/P50/P90/P99/P99.9/Max ULP 全为 0；
- normal、subnormal、带符号零、Inf/NaN 全部 semantic exact；
- CPU/CUDA 位级一致（NaN 仍按 semantic exact）。

`rn-boundary` 的 52 个构造输入在五种模式下都全部命中，确认当前整数 pack 的
ties-to-even、零/min-subnormal 和 binade transition 规则正确；它不能替代全输入证明。

### 17.4 结果解释

1. **`f32x2` 证明了 subnormal 根因。** 它将 `wide` 的 8300 个、`full-finite` 的
   8104 个和 `subnormal-focus` 的 155226 个 1-ULP 全部消除；63 段 `edge` 中的
   4 个 subnormal 错误也消失。这确认第 16 节的随机错误来自 qcomp 后过早舍入，再做
   subnormal pack 的双重舍入。
2. **仅增加中间精度不能定义完整 RN。** `f32x2` 和 FP64 都无法修复 63 段 `edge`
   的 24 个 normal 1-ULP；FP64 在 SFU 上也出现相同 24 个 normal edge。它们修复的是
   表示精度，不是“精确商位于哪个中点区间”的最终判定。
3. **精确候选选择是本轮唯一跨两套 LUT 全部 0 ULP 的方案。** 它直接比较原始输入的
   精确有理数与候选中点，因此不依赖 qcomp 的近似误差方向。
4. **有 exact-select 时，qcomp 在当前实验中无收益。** `norm_nr1_exact` 与
   `norm_nr1_qcomp_exact` 完全相同。直接 `norm_nr1` 候选在新增正式 suite 中均为
   Max ULP=1，所以精确中点选择只需在候选及相邻值间决策。

### 17.5 正确性边界与下一步

本小节记录第 17 轮结束时的判断；第 18 节已经完成这里提出的候选误差界扫描，并将
16 次诊断循环收缩为一次选择。

当前实验支持的最小正确 RN 拓扑是：

```text
normalize -> LUT reciprocal -> NR1 -> FP32 quotient candidate
          -> exact midpoint compare -> select q/q±1 -> special-value pack
```

但“当前全部样本 0 ULP”仍不是完整 FP32 输入空间的形式证明：

- 诊断 `exact` helper 为防新 LUT 初值较弱，最多允许 16 次相邻修正；当前独立
  `norm_nr1` 指标显示所有正式 suite 的候选 Max ULP=1，但还需要对两套 LUT 的 NR1
  误差界给出解析证明，才能把硬件实现固定为一次相邻选择。
- 若不能证明候选一定在 1 ULP 内，需保留越界检测和更慢的多步/整数 fallback。
- 本轮只验证 RN；RZ/RM/RP 可以复用相同精确比较信息，但 overflow/underflow 选择表
  仍需独立实现和测试。
- 本轮不评估 64 位乘法、CLZ、比较和控制选择的面积/时延；按约定留到精度结果审核后。

本轮仍未修改生产 `GGML_OP_DIV`，也未运行端到端实验。

## 18. NR1 候选界穷举与一次精确选择

### 18.1 实验问题和扫描方法

第 17 节的未决问题不是 exact midpoint compare 是否精确，而是 NR1 商候选是否对任意
FP32 输入都足够接近，允许硬件只比较一个相邻中点。本轮增加：

- `nr1-bound` suite：穷举 `[1,2)` 内全部 `2^23 = 8388608` 个 FP32 分母尾数；
- 对每个分母记录 LUT 初值和 NR1 后倒数 `r` 的精确残差
  `epsilon = 1 - b*r`，结果以 `u = 2^-24` 为单位；两个 24-bit FP32 数的乘积可由
  FP64 精确表示，且此处减法满足 Sterbenz 条件，所以统计残差不是近似 oracle；
- 对每个分母扫描 11 组 numerator：固定 `1`、`1+1 ULP`、`1.25`、`1.5`、
  `2-2 ULP`、`2-1 ULP`，以及 `b-2/b-1/b/b+1/b+2 ULP`，每套配置共
  `92274688` 个定向商；
- 若某个分母达到 `|epsilon| >= u`，再穷举该分母的全部 `2^23` 个 numerator 尾数；
- 新增 `norm_nr1_exact1`，只执行一次 exact midpoint select，用来验证最终硬件拓扑，
  不再依赖诊断代码原来的 16 次循环。

复现命令的关键参数为：

```text
--samples 8388608 --backend both --suite nr1-bound
--samples 8388608 --backend both --suite all --variant norm_nr1_exact1
```

### 18.2 倒数残差与定向商结果

CPU 和 CUDA 对原始 LUT、NR1 倒数和全部商候选均逐位一致：

| 配置 | LUT 初值 max `|epsilon|/u` | NR1 max `|epsilon|/u` | NR1 倒数非 exact | `|epsilon| >= u` 分母 | 定向商对数 | 商候选 >1 ULP | Max ULP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 63 段二次 FP32 | 10.8645677567 | 1（精确等号） | 22 | 1 | 92274688 | 0 | 1 |
| SFU | 1.63558721542 | 0.999999880791 | 0 | 0 | 92274688 | 0 | 1 |

63 段唯一达到等号的分母是：

```text
b = 0x3fffffff = 2 - 2^-23
r_NR1 = 0x3f000000 = 0.5
1 - b*r_NR1 = 2^-24 = u
```

对这个分母继续穷举全部 8388608 个 numerator 尾数：候选全部与正确除法相差恰好
1 ULP，`>1 ULP` 仍为 0，CPU/CUDA 逐位一致。SFU 没有需要进入这一步的分母。

63 段 NR1 的 22 个非 correctly-rounded reciprocal 不能直接解释为除法失败：除法只要求
`RN(a*r)` 足够接近 `RN(a/b)`，最终 exact-select 会用原始 `a/b` 的整数中点比较决定
正确相邻值。

### 18.3 为什么分母尾数穷举可以约束全部 FP32 指数

令归一化输入尾数为 `a,b in [1,2)`，精确归一化商为 `x=a/b in (0.5,2)`，NR1
倒数为 `r`，并令 `epsilon=1-b*r`，则：

```text
a*r = (a/b) * (b*r) = x * (1 - epsilon)
|a*r - x| = x * |epsilon|
```

当 `|epsilon| < u=2^-24`：

- `x in (0.5,1)` 时，`x*u < 2^-24 = ULP(x)`；
- `x in [1,2)` 时，`x*u < 2^-23 = ULP(x)`。

因此 `a*r` 与 `a/b` 相距严格小于一个局部 ULP；分别做 RN 后不可能跨过两个舍入
区间，商候选最多与正确结果相邻。63 段唯一的等号点满足 `b=2-2^-23, r=0.5`；
此时 `x<=1`，`x<1` 仍是严格小于一个 ULP，`x=1` 时候选正好是 1 的直接前驱，
所以仍只差 1 ULP。对该点的全 numerator 穷举与此推导一致。

任意 finite nonzero FP32（包括 subnormal 输入）经 CLZ 归一化后，分母尾数都属于上述
`2^23` 个值，符号和原指数不改变 reciprocal/NR1 尾数路径。指数恢复只做 2 的幂缩放：

- normal 结果保持相邻关系；
- 进入 subnormal 时，一个归一化 ULP 缩放后不超过 `0.5 * min-subnormal`，中间候选
  舍入和最终 RNE pack 不会把误差扩成两个最终 ULP；
- max-finite/Inf 处两个输出本身也是相邻边界，交给专用精确中点规则。

所以该扫描不是再次做普通随机抽样，而是“全部 denominator significand 穷举 +
numerator 的误差界约化 + 唯一等号分母的全部 numerator 穷举”。它把当前两套固定 LUT
的“一次选择所需 ±1 ULP 候选条件”从经验假设收敛成了穷举支持的解析结论。

### 18.4 一次选择实验发现并修复的 min-normal 中点问题

`norm_nr1_exact1` 第一次运行时，其他 suite 全部 0 ULP，但 `rn-boundary` 有 4/52 个
结果差 1 ULP。定位后发现不是 NR1 候选超过 1 ULP，而是诊断 exact-select 对
min-normal 向下中点套用了普通 2 的幂 binade 规则。

普通 2 的幂下方的 ULP 会减半；min-normal 下方却是 subnormal，间距与 min-normal
binade 相同。min-normal 和 max-subnormal 的正确中点是：

```text
((2^23) + (2^23 - 1)) / 2 * 2^-149
= (2^24 - 1) * 2^-150
```

原 16 次 helper 会在 min-normal 和 max-subnormal 间振荡，偶数次后恰好回到正确值，
因而掩盖了公式错误。CPU/CUDA 中点逻辑都已增加 `exponent_bits == 1` 专用分支。

修正后，`norm_nr1_exact1` 对每套 LUT、每个 backend 重新运行：

| Suite | 样本 | 63 段二次 FP32 | SFU |
| --- | ---: | ---: | ---: |
| `normalized` | 8388608 | 0 ULP | 0 ULP |
| `safe-wide` | 8388608 | 0 ULP | 0 ULP |
| `wide` | 8388608 | 0 ULP | 0 ULP |
| `subnormal-focus` | 8388608 | 0 ULP | 0 ULP |
| `overflow-focus` | 8388608 | 0 ULP | 0 ULP |
| `full-finite` | 8388608 | 0 ULP | 0 ULP |
| `edge` | 784 | 0 ULP | 0 ULP |
| `rn-boundary` | 52 | 0 ULP | 0 ULP |

合计每套 LUT、每个 backend 为 `50332484` 个输入，所有 suite 均有
Cosine=1、MSE=MAE=0、全部 ULP 分位和 Max ULP=0；CPU/CUDA 结果一致。

### 18.5 本轮结论和剩余边界

对当前两套固定 LUT，RN 的最小候选拓扑现在可以收缩为：

```text
normalize -> LUT reciprocal -> NR1 -> FP32 quotient candidate
          -> one exact midpoint compare -> select q/q±1 -> special-value pack
```

- 不需要 qcomp、第二次 NR、16 次修正循环或 native divide；
- finite 数值路径的 ±1 ULP 候选条件已由全分母尾数穷举和误差约化支持，一次
  exact-select 的所有现有全范围实验为 0 ULP；
- 若硬件里的 LUT 系数、FMA 舍入、乘法舍入或中间 FTZ 与本实验模型不同，必须重新跑
  `nr1-bound`，结论不能自动迁移到另一套实现；
- NaN 当前按 semantic exact 验证，若目标是与某个 CUDA 架构逐位复制 NaN payload/sign，
  还需要先定义该兼容规则；
- RZ/RM/RP 尚未实现和验证，本结论只针对 RN/RNE；
- 生产 `GGML_OP_DIV` 仍未修改，也未进行端到端实验。

下一步可以开始评估一次 exact-select 所需的 49-bit 乘法、CLZ、指数对齐比较和选择逻辑
的硬件面积、时延与流水切分。
