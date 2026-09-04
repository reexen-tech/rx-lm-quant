# CUDA 除法四种舍入模式调研

更新日期：2026-08-27。

## 1. 结论

CUDA 不会根据输入值自动在四种 IEEE 754 舍入模式之间选择。

- CUDA C++ 普通 FP32 表达式 `a / b` 在默认精确编译选项下使用
  round-to-nearest, ties-to-even（RN）。
- 其他方向必须由源码为单次运算显式指定：
  `__fdiv_rz`、`__fdiv_rd`、`__fdiv_ru`。
- 在 PTX 中，舍入方向直接编码在指令上：
  `div.rn.f32`、`div.rz.f32`、`div.rm.f32`、`div.rp.f32`。
- GPU 没有类似 CPU 浮点控制字的动态全局舍入模式。若程序需要运行时选择，编译器或
  程序必须根据 mode 分支到不同的指令/实现。
- `--prec-div=false`、`--use_fast_math` 和 `.ftz` 不会“选择另一种定向舍入”。它们
  分别改变精确/近似契约和 subnormal 行为，与四种舍入方向是不同维度。

对当前 REEX `GGML_OP_DIV`，建议先完成 RN，而不是立即把四种模式都接入生产路径。
同时应把最终 round/pack 设计成可接收 2-bit mode，避免将来支持 CUDA intrinsic/PTX
时重做前面的归一化、LUT、NR 和商补偿数据通路。

## 2. CUDA 在哪里选择舍入模式

### 2.1 CUDA C++ 层

NVIDIA Programming Guide 明确说明：CUDA 支持四种 IEEE 754 舍入模式，默认使用 RN，
其他模式通过 intrinsic 为**单个操作**选择。FP32 除法接口为：

```cpp
float q0 = a / b;          // 默认精确编译设置下为 RN
float q1 = __fdiv_rn(a,b); // round-to-nearest-even
float q2 = __fdiv_rz(a,b); // round-towards-zero
float q3 = __fdiv_rd(a,b); // round-down，朝 -Inf
float q4 = __fdiv_ru(a,b); // round-up，朝 +Inf
```

这里不是编译器观察 `a`、`b` 的符号或数值后自动选择模式。源码表达式或 intrinsic
已经确定语义；数据的符号只影响所选模式最后应该取哪个相邻浮点数。

### 2.2 PTX 层

现代 PTX 的精确 FP32 除法语法为：

```ptx
div.rn.f32 d, a, b;
div.rz.f32 d, a, b;
div.rm.f32 d, a, b;
div.rp.f32 d, a, b;
```

CUDA intrinsic 的 `rd`/`ru` 分别对应 PTX 的 `.rm`/`.rp`。PTX `div` 章节对精确
除法明确写的是 `Rounding modifiers (no default)`；PTX ISA 1.4 及以后还要求显式出现
`.approx`、`.full` 或某个 `.rnd`。因此 CUDA C++ 的“默认 RN”是前端在 lowering 时
选择并发出 `div.rn`，不是 PTX 执行时再猜测。

PTX 1.0--1.3 曾允许无修饰符 `div.f32` 并默认成 `div.approx.ftz.f32`，这是历史规则，
不能用于解释现代 CUDA C++ 普通 `/` 的默认语义。

### 2.3 SASS 层

PTX 只规定最终结果，不保证 `ptxas` 必须用哪条原生指令或哪一套内部序列。不同 GPU
可以把四个 PTX 变体展开成不同的 `MUFU.RCP + FFMA + 修正` 序列或内部 helper。

因此原调研文档中的“四种模式共享完全相同的主路径，只在最后一条指令不同”应降级为
**一种合理的硬件设计方案**，而不是 NVIDIA 对所有架构 SASS 的公开保证。

## 3. 四种模式的含义

假设先得到两个相邻的 FP32 候选值 `q_lo <= exact(a/b) <= q_hi`：

| CUDA intrinsic | PTX | 结果选择 |
| --- | --- | --- |
| `__fdiv_rn` | `.rn` | 选择最近者；恰好在中点时选择尾数 LSB 为偶数者 |
| `__fdiv_rz` | `.rz` | 选择绝对值较小、朝 0 的结果 |
| `__fdiv_rd` | `.rm` | 选择不大于精确商的最大 FP32，即朝 `-Inf` |
| `__fdiv_ru` | `.rp` | 选择不小于精确商的最小 FP32，即朝 `+Inf` |

只有商不精确时四种输出才可能不同。若 `a/b` 可以被 FP32 精确表示，四种模式输出相同。

“向上/向下”是按数轴方向，不是按尾数绝对值方向。例如负数的 RP 通常选择绝对值较小
的候选，负数的 RM 通常选择绝对值较大的候选。

## 4. 精确除法、近似除法和 FTZ 不应混为一类

PTX 将它们定义成不同接口：

```text
div.approx.f32       快速近似，不带四种正确舍入语义
div.full.f32         全范围近似，文档明确不支持 rounding modifier
div.{rn,rz,rm,rp}    IEEE 754 compliant rounding
```

NVCC 的 `--prec-div=true` 为默认值，使普通 FP32 `/` 使用 IEEE RN；
`--prec-div=false` 使普通 FP32 `/` 使用快速近似。`--use_fast_math` 隐含：

```text
--ftz=true --prec-div=false --prec-sqrt=false --fmad=true
```

`.ftz` 控制 FP32 subnormal 输入和结果是否清成保留符号的零。它不是第五种舍入模式；一个
显式定向指令也可以同时带 `.ftz`，例如 `div.rm.ftz.f32`。

### 4.1 本机 lowering 核对

使用 CUDA 13.0、`compute_90` 编译包含普通 `/`、四个 `__fdiv_*` 和 `__fdividef` 的
最小 kernel，观察到：

| 编译设置 | 普通 `a/b` | 四个 `__fdiv_*` |
| --- | --- | --- |
| 默认 | `div.rn.f32` | `div.{rn,rz,rm,rp}.f32` |
| `--prec-div=false --ftz=false` | `div.full.f32` | 仍为 `div.{rn,rz,rm,rp}.f32` |
| `--use_fast_math` | `div.approx.ftz.f32` | 保留各自方向，但增加 `.ftz` |

这是当前工具链的实际 lowering 证据，不替代 NVIDIA 对未来编译器和目标架构的语义保证。
它也说明 `--use_fast_math` 对显式 intrinsic 的影响应拆开理解：舍入方向仍然保留，但
全局 `--ftz=true` 会改变 subnormal 行为。

本工程 `ggml/src/ggml-cuda/CMakeLists.txt` 当前对 CUDA 使用 `-use_fast_math`；生产
REEX `op_div` 又显式实现成 `a * RCP_LUT(b)`。所以当前生产路径属于快速近似/FTZ 范畴，
并没有可由上层选择的四种正确舍入接口。

## 5. 当前工程是否需要实现四种模式

需要先确定目标契约：

| 目标 | 当前是否需要四种模式 |
| --- | --- |
| 只替换 llama.cpp 当前 `GGML_OP_DIV` 快速路径 | 不需要；上层没有 rounding-mode 参数 |
| 为普通 CUDA `float a/b` 提供高精度等价 | 先实现 RN 即可 |
| 支持 `__fdiv_rn/rz/rd/ru` | 需要四种模式 |
| 做完整 PTX `div.rnd.f32` 兼容执行单元 | 需要四种模式 |
| 只对标 `div.approx`/`div.full` | 不应宣称四种 correctly-rounded 语义 |

建议分两阶段：

1. **当前阶段：RN correctly-rounded/faithful 路径。** 先解决现有实验暴露的 subnormal
   pack 1-ULP 边界，明确普通 `GGML_OP_DIV` 的精度和 FTZ 契约。
2. **接口确有需求时：扩展 RZ/RM/RP。** 复用相同 LUT/NR/商补偿主路径，只扩展最终
   精确候选选择、overflow/underflow 和测试 oracle；不建立四份 LUT。

如果硬件团队现在已经确定 ISA 必须兼容 CUDA/PTX，建议现在就在微操作中预留 2-bit
rounding-mode 字段和独立 FTZ 位，但可以先只验证/启用 RN。其他模式也可以先由软件慢路径
实现，不必立即占用快速数据通路的完整面积。

## 6. 如何在当前归一化 LUT 路径上实现

四种模式可以共享：

```text
classify/normalize
    -> reciprocal LUT
    -> NR1
    -> quotient residual compensation
    -> exact/bracketing information
    -> round-and-pack(mode, ftz)
```

关键不是再做四套 NR，而是让最后一级拿到足够的未舍入信息。若 `Q` 是朝零截断的目标
精度尾数，`G/R/S` 是 guard/round/sticky 位，`inexact = G | R | S`，则尾数进位条件可写为：

| mode | magnitude increment |
| --- | --- |
| RN | `G && (R || S || (Q & 1))` |
| RZ | `false` |
| RP | `!sign && inexact` |
| RM | `sign && inexact` |

这张表成立的前提是 `Q` 真的是精确商的朝零截断候选，`inexact` 也不能由一个已经 RN
舍入过的 FP32 `qm` 猜测。当前 `norm_nr1_qcomp` 会先把尾数域商舍入成 FP32，再做
subnormal 右移；实验中的 8300 个 subnormal 1-ULP 正说明它缺少额外 guard/sticky。
在这个问题修复前，简单给现有 pack 增加四分支并不能得到四种 correctly-rounded 除法。

可选的正确性路径有两类：

- 在尾数商中多保留若干低位和 sticky，直到最终 exponent/subnormal pack 后只舍入一次；
- 用整数 significand/exponent 做精确余数比较。对候选 `q` 判断 `a - q*b` 的符号和是否
  为零；RN 还需要把精确商与相邻值中点比较。危险的 hard-to-round 输入进入整数慢路径。

第二种方式适合“常规 LUT 快路径 + 少量精确慢路径”的硬件，但是否接受慢路径取决于目标
吞吐和控制复杂度，需在下一阶段单独评估。

## 7. 还必须覆盖的边界

四种模式共享 NaN、`0/0`、`Inf/Inf`、带符号零、除零和符号 XOR 的分类框架，但精确有限
结果的 overflow/underflow 不能只复用当前 RN pack：

- overflow 时，RZ 返回相应符号的最大有限值；RP 对正结果趋向 `+Inf`，对负结果趋向
  `-max-finite`；RM 方向相反；RN 依据最近偶数边界选择。
- 极小且不精确的正结果，RP 可能需要 `+min-subnormal`，RZ/RM 可能得到 `+0`；负结果
  对称处理。
- `.ftz` 应作为独立控制：启用时 subnormal 输入/输出按 PTX 规则清为带符号零。
- NaN 测试应按语义匹配，不应要求 NVIDIA 未保证的 payload/sign 位精确一致。

测试时应分别以 CUDA `__fdiv_rn/rz/rd/ru` 或可靠的多精度 oracle 为参考。只修改 host
全局 `fenv` 不足以模拟 CUDA 的 per-instruction 模式，而且容易受到编译器常量折叠影响。

## 8. 一手资料

- [NVIDIA CUDA Programming Guide：Rounding](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html#rounding)
- [NVIDIA CUDA Programming Guide：IEEE 754 compliance](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html#cuda-and-ieee-754-compliance)
- [NVIDIA CUDA Programming Guide：Built-In Arithmetic Operators](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html#built-in-arithmetic-operators)
- [NVIDIA CUDA Math API：Single Precision Intrinsics](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html)
- [NVIDIA PTX ISA：Floating Point Instructions `div`](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-div)
- [NVIDIA PTX ISA：Rounding Modifiers](https://docs.nvidia.com/cuda/parallel-thread-execution/#rounding-modifiers)
- [NVIDIA NVCC：`--use_fast_math`](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/#use-fast-math-use-fast-math)
- [NVIDIA NVCC：`--prec-div`](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/#prec-div-true-false-prec-div)
