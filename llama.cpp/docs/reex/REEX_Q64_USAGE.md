# REEX block-64 量化使用指南

极简版:如何调用不同量化类型 + 不同位宽截断精度。

## 0. 先编译 + 转 FP16 GGUF(必做)

```bash
# 1) 编译(先做)
# CPU
cd /path/to/llama.cpp
cmake -B build_cpu -DGGML_USE_REEX_Q64=ON
cmake --build build_cpu --config Release -j
# GPU(Q64 + 多项式 LUT) — 默认 F32 层间激活(与 BF16 总线互斥,见下)
# GGML_USE_REEX=ON 才开 LUT; 默认多项式表、16 段。DSP SFU 见本节末「LUT / DSP SFU」。
cmake -B build_cuda -DGGML_CUDA=ON \
  -DGGML_USE_REEX_Q64=ON \
  -DGGML_USE_REEX=ON
cmake --build build_cuda --config Release -j



# 可选：需要同时编译 llama-cli / llama-perplexity / tests 时显式添加：
#   -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=ON

# 2) 检查是否成功
./build_cuda/bin/llama-cli --help
./build_cuda/bin/llama-quantize --help

### LUT / DSP SFU（编译期，换表必须重编）

LUT 与 Q64 正交：Q64 默认 ON；LUT 总开关 `GGML_USE_REEX` 默认 OFF。
开 LUT 后二选一：**多项式表**（默认）或 **DSP SFU 定点表**（`GGML_REEX_LUT_SFU`）。
同一 binary 不能两种并存；SFU 开了之后段数 / 二次拟合 / FP32 输出宏都不起作用。
接缝与实现见 [OUR_CHANGES.md](OUR_CHANGES.md)「LUT 激活近似」「DSP SFU LUT」「DSP SFU 专用 tanh LUT」。专用 tanh 表的 cmake 用法也写在那一节。

```bash
# native SFU（IEEE），对照基线
cmake -B build_nolut -DGGML_CUDA=ON -DGGML_USE_REEX_Q64=ON -DGGML_USE_REEX=OFF

# 多项式 LUT（63 段 + 二次拟合；段数只能 16/31/63）
cmake -B build_lut63 -DGGML_CUDA=ON \
  -DGGML_USE_REEX_Q64=ON \
  -DGGML_USE_REEX=ON \
  -DGGML_LUT_NUM_SEGMENTS_REEX=63 \
  -DGGML_REEX_LUT_QUADRATIC_FIT=ON

# DSP SFU LUT（Program/sfu 定点二次插值；必须同时 GGML_USE_REEX=ON）
# 默认 sigmoid/silu/tanh 仍是 exp+rcp 组合。专用 tanh 表见下一例。
cmake -B build_sfu -DGGML_CUDA=ON \
  -DGGML_USE_REEX_Q64=ON \
  -DGGML_USE_REEX=ON \
  -DGGML_REEX_LUT_SFU=ON

# DSP SFU + 专用 tanh LUT（sigmoid=(tanh(x/2)+1)/2，silu=x*sigmoid；要求已开 SFU）
cmake -B build_sfu_tanh -DGGML_CUDA=ON \
  -DGGML_USE_REEX_Q64=ON \
  -DGGML_USE_REEX=ON \
  -DGGML_REEX_LUT_SFU=ON \
  -DGGML_REEX_LUT_SFU_TANH=ON

# fullstack：SFU LUT + BF16 pipeline/GDN/scale + SAGE + Q64
cmake -B build_all -DGGML_CUDA=ON \
  -DGGML_USE_REEX=ON \
  -DGGML_REEX_LUT_SFU=ON \
  -DGGML_REEX_BF16_PIPELINE=ON \
  -DGGML_REEX_GDN_STEP_BF16=ON \
  -DGGML_REEX_BF16_SCALE=ON \
  -DREEX_SAGE_A8W8=ON \
  -DGGML_USE_REEX_Q64=ON
cmake --build build_all --config Release -j

# 可选：LUT 核心输出保持 FP32（仅多项式路径）
#   -DGGML_REEX_LUT_FP32_OUTPUT=ON
# 可选：单算子退回 native（多项式与 SFU 都生效）
#   -DGGML_REEX_SIN_COS_NO_LUT=ON
#   -DGGML_REEX_EXP_NO_LUT=ON
#   -DGGML_REEX_LOG_NO_LUT=ON
#   -DGGML_REEX_RECIPROCAL_NO_LUT=ON
#   -DGGML_REEX_RSQRT_NO_LUT=ON
#   -DGGML_REEX_SQRT_NO_LUT=ON
```

换过 `-D` 后换 build 目录，或清掉旧 CMake cache，避免留下上一次的 LUT 选项。

流程:

- **Q64 整网量化**: `HF (或 AWQ-HF) → f16.gguf → llama-quantize → Qx_*_64.gguf`

<!-- === REEX_SMOOTHQUANT BEGIN: SmoothQuant + Q64 链路说明 === -->

- **SQ-smooth + Q64**: `HF → llm_quant/smoothquant/scripts/export_smoothquant_hf.py → f16.gguf → llama-quantize Q*_64`。
  当前实验不使用 imatrix；量化时保留 `--token-embedding-type f16 --output-tensor-type f16 --leave-output-tensor`，不加 `--pure`。做对比实验时各组必须用同一套 flag。
  与论文 W8A8 的差异:权重 scale 是 block-64 而非 per-output-channel,激活是运行时每 64 元素在线量化
  而非 per-token;收益依赖最终格式，Q4_0_64 实测会退化，不能从 Q8 直接外推。端到端实验入口见
  `llm_quant/smoothquant/scripts/run_smoothquant_experiment.py`,
  细节见 [`llm_quant/README.md`](llm_quant/README.md)。

<!-- === REEX_SMOOTHQUANT END === -->

- **MoE FP4 混合**: `MXFP4_MOE` = f16.gguf → `llama-quantize MXFP4_MOE`(RTN); `NVFP4` = HF → `export_nvfp4_hf.py` → `convert_hf_to_gguf.py --outtype q8_0`(PTQ+校准)。二者均为 Expert FP4 + 其余 Q8_0。

## 1. 量化(选类型)

```bash
# 默认:主体为 <类型>,output.weight 常抬到 Q6_K_64
./build_cuda/bin/llama-quantize 输入-f16.gguf 输出.gguf <类型>

# 全张量同一类型(对照 / 严格 W4 时用)
./build_cuda/bin/llama-quantize --pure 输入-f16.gguf 输出.gguf <类型>
```

可选 `<类型>`(全部 block=64):

所有类型 block=64；`GGML_REEX_BF16_SCALE=OFF` 时 Legacy 的 `d`/`m` 及其 CUDA MMVQ 激活 `d/s` 为 FP16，
开启后这些 16-bit scale 均按 BF16 解释。Legacy 激活仍借用两个官方 `block_q8_1` 表示 64 元素，两个 block 共享 `d`；
布局、stride 和类型号不变。Legacy 每 64 元素一个 scale(无 sub-scale);
K-quant 超块=256、子块=64,全局 scale 量化子块 scale(scale 的 scale)。

> **存储语义(重要)**:除 Legacy 的非对称类型(`Q4_1_64`/`Q5_1_64`,带 fp16 `m`)
> 和 K-quant 的非对称类型(`Q2_K_64`/`Q4_K_64`/`Q5_K_64`,带 `dmin`+min)外,**所有对称量化的
> 权重(及对称 K-quant 的子块 scale)均以二进制补码(two's complement)有符号整数直接存储**,
> 反量化即 `x = d * q`(K-quant 为 `x = d * scale * q`),不再有任何 `q − mid` 零点偏移。
> 子字节(2/3/4/5/6 bit)按补码位段打包,读取时按位符号扩展 `(n^M)−M`(硬件免费),
> 不是算术减偏移。**此改动使旧 GGUF 数值不兼容,需重新量化。**

| 类型         | 位宽 | 对/非对称 | 全局 scale | sub-scale(每 64)     | 权重存储 / min                   |
| ------------ | ---- | --------- | ---------- | -------------------- | -------------------------------- |
| `Q4_0_64`  | 4    | 对称      | fp16       | —(每 64 一个 scale) | int4 补码 [−8,7],无零点         |
| `Q5_0_64`  | 5    | 对称      | fp16       | —                   | int5 补码 [−16,15],无零点       |
| `Q8_0_64`  | 8    | 对称      | fp16       | —                   | int8,无零点                      |
| `Q8_1_64`  | 8    | 对称      | fp16       | —                   | int8,无零点(另存 fp16 和`s`)   |
| `Q4_1_64`  | 4    | 非对称    | fp16       | —                   | uint4 + fp16`m`                |
| `Q5_1_64`  | 5    | 非对称    | fp16       | —                   | uint5 + fp16`m`                |
| `Q2_K_64`  | 2    | 非对称    | fp16`d`  | uint4                | uint2 + fp16`dmin` + uint4 min |
| `Q4_K_64`  | 4    | 非对称    | fp16`d`  | uint6                | uint4 + fp16`dmin` + uint6 min |
| `Q5_K_64`  | 5    | 非对称    | fp16`d`  | uint6                | uint5 + fp16`dmin` + uint6 min |
| `Q3_K_64`  | 3    | 对称      | fp16`d`  | int6 补码            | int3 补码 [−4,3],无零点         |
| `Q6_K_64`  | 6    | 对称      | fp16`d`  | int8 有符号          | int6 补码 [−32,31],无零点       |
| `Q2_K_64S` | 2    | 对称      | fp16`d`  | int4 补码            | int2 补码 [−2,1],无零点         |
| `Q4_K_64S` | 4    | 对称      | fp16`d`  | int6 补码            | int4 补码 [−8,7],无零点         |
| `Q5_K_64S` | 5    | 对称      | fp16`d`  | int6 补码            | int5 补码 [−16,15],无零点       |

## 2. 推理 / 跑分(选位宽截断)

用环境变量 `REEX_Q64_PSUM_BITS` 控制定点 Psum 截断到 B 位(不设或 `<=0` = 关闭):

```bash
# 不截断(默认)
./build_cuda/bin/llama-cli -m 模型.gguf -ngl 99 -p "hello" -st

# 截断到 8 位
REEX_Q64_PSUM_BITS=8 \
./build_cuda/bin/llama-perplexity -m 模型.gguf -ngl 99 \
    -f models/q64test/wikitext-2-raw/wiki.test.raw -c 512 --chunks 4
```

## 要点

- **`GGML_USE_REEX` / `GGML_REEX_LUT_SFU` / `GGML_REEX_LUT_SFU_TANH`**: LUT 编译期开关，见上面「LUT / DSP SFU」。默认关 LUT。只开 SFU、不开 `GGML_USE_REEX` 会 cmake 报错。`GGML_REEX_LUT_SFU_TANH` 要求已开 SFU；打开后 tanh/sigmoid/silu 改走 0–8 分段 tanh 表，不再用 exp+rcp 组合。
- **`GGML_REEX_BF16_PIPELINE`**: 默认 **OFF**; 开启后编译独立二进制(建议 `build_cuda_bf16`)。关闭时图/CUDA 走原 F32 路径,无 BF16 cast 节点;开启时在 Qwen3.5（`qwen35` dense / `qwen35moe` MoE）每一步计算后插入 F32→BF16→F32 roundtrip（与 `GGML_REEX_GDN_STEP_BF16` 同一数值边界），并编译对应 CUDA kernel。
- **`GGML_REEX_GDN_STEP_BF16`**: 默认 **OFF**。开启后 Qwen GDN（Qwen3-Next / 3.5 / 3.5-MoE）的 **canonical SSM state 存 BF16**，**conv recurrent `type_r` 为 `Q8_0`**（`n_embd_r` 须整除 32；`get_rows` 读出 F32，写回 `ggml_cpy` F32→Q8_0）。Prefill chunk-local GEMM 的 **W 端（K/V tile）在线动态 `Q8_0`（INT8 + per-32 scale）**，**Q/P 保持 BF16**；当前无原生 Q8×BF16 kernel，Q8 tile 反量化后再走 **BF16×BF16**（`reex_gdn_mul_mat_w8bf16`）。CUDA 上 `reex_gdn_mul_mat` / `w8bf16` 的 MAC 与 `GGML_REEX_BF16_FMA` 相同：packed `__hfma2`（`HFMA2.BF16_V2`），dst 仍 F32；kernel 在 `reex/reex_gdn_bf16_mm.cu`，支持 batched `ne[2]/ne[3]`。命中失败时回退 cuBLAS BF16×BF16。decay/`add`/`solve_tri` 仍用 F32 工作副本（CUDA elementwise 无 BF16）。`get_rows` 从 BF16 state cache 读出为 F32，写回 `ggml_cpy` F32→BF16。仍保留算子边界 F32→BF16→F32 roundtrip。可与 `GGML_REEX_BF16_PIPELINE` 独立或同时开启。Qwen GDN `ssm_conv1d.weight` 在量化 GGUF 中为 **`Q8_0_64`**（沿 channel 维 `{C, d_conv}`）；图里 `ggml_cast`+转置回 F32 `{d_conv, C}` 再进 `ggml_ssm_conv`。
- **`GGML_REEX_GDN_STATE_QUANT`**: 取值为 `OFF` 或 `Q8_0_64`。`Q8_0_64` 在每 token 的 F32 state update 后，沿每个 state column 的连续 64 个元素执行带 FP16/BF16 scale（由 `GGML_REEX_BF16_SCALE` 控制）的 Fake Quant roundtrip；量化 state 立即参与当前 token 输出并写回 cache。state 仍以 F32 tensor 存储，未 pack，也未使用整数 GEMV。`Q4_0_64` 取值已删除。
- **`GGML_REEX_LINEAR_ATTN_FIXED_SIM`**: 默认 **OFF**；仅覆盖 CUDA 上 Qwen3.5 dense/MoE 的 Linear Attention。投影、SSM Conv、L2/RMSNorm reduction 和 fused GDN 在每个 MAC 边界执行 INT16×INT8/Q4/Q8 数值仿真，数据仍保存在 F32 tensor 中，目的为先验证定点边界的精度，不代表已使用最终整数 CUDA 指令或 bit-exact accumulator。该开关要求同时启用 `GGML_CUDA=ON` 和 `GGML_REEX_BF16_SCALE=ON`，否则 CMake 直接报错；non-fused GDN 不在本阶段范围内。原生量化投影/Conv 仅接受对称 `Q4_0_64`、`Q8_0_64`；其他 quantized GGUF 类型会被显式拒绝。
- **`GGML_REEX_BF16_SCALE`**: 控制 Legacy Q64 权重、CUDA MMVQ 激活 staging 的 `d/s`，以及 Linear Attention fixed-sim 的 16-bit scale 解释。关闭时激活 staging 保持官方 `block_q8_1` 的 FP16 位模式；开启时 `d/s` 均经过 BF16 RNE，两个 32 元素 block 继续共享一个 64 元素 `d`。fixed-sim 必须为 **ON**。切换该选项会改变 Legacy Q64 权重 scale 的解释，GGUF 必须与构建配置匹配。
- **`GGML_REEX_LINEAR_ATTN_FIXED_SIM`**: 默认 **OFF**；仅覆盖 CUDA 上 Qwen3.5 dense/MoE 的 Linear Attention。**不覆盖** `in_proj_qkv` / `in_proj_z` / gate/decay / `out_proj`（这些投影始终走 Q64 `build_lora_mm`，即 W4/W8 × 动态 A8）。SSM Conv、L2/RMSNorm reduction 和 fused GDN 在每个 MAC 边界执行 INT16×INT8/Q4/Q8 数值仿真，数据仍保存在 F32 tensor 中，目的为先验证定点边界的精度，不代表已使用最终整数 CUDA 指令或 bit-exact accumulator。该开关要求同时启用 `GGML_CUDA=ON` 和 `GGML_REEX_BF16_SCALE=ON`，否则 CMake 直接报错；non-fused GDN 不在本阶段范围内。原生量化 Conv 仅接受对称 `Q4_0_64`、`Q8_0_64`；其他 quantized GGUF 类型会被显式拒绝。
- **`GGML_REEX_BF16_SCALE`**: 控制 Legacy Q64 以及 Linear Attention fixed-sim 的 16-bit scale 解释。fixed-sim 必须为 **ON**，scale 经过 BF16 RNE roundtrip。切换该选项会改变 Legacy Q64 scale 的解释，GGUF 必须与构建配置匹配。
- `-ngl 99` 走 GPU,`-ngl 0` 走 CPU,二者数值对齐(截断也对齐)。
- `B` 粒度统一为 **64 元素 Psum**;只截断整数 Psum,min 修正项不截断。
- 截断对所有类型、CPU 与 GPU(decode + prefill)同时生效;改 `B` 无需重新量化或重编译。

### Linear Attention fixed-sim 的 INT32 累加风险

当前仿真尚未固定最终 accumulator 位宽。Linear Attention 投影（含 `out_proj`）已不在 FIXED_SIM 范围内，走 Q64 W4/W8 × 动态 A8。按最坏整数码值估算剩余路径：

- GDN 的 `SᵀK/SᵀQ` reduction 维为 128，最坏约 `5.33e8`；Conv 最长 15 项约 `6.24e7`；INT8×INT8 Norm 的 128 项平方和约 `2.06e6`，均低于 INT32 上限。

## 3. 实测(qwen2.5-0.5b)

```bash
M=models/q64test/qwen2.5-0.5b-Q4_K_64.gguf
F=models/q64test/wikitext-2-raw/wiki.test.raw

# 跑分(单个类型)
./build_cuda/bin/llama-perplexity -m $M -ngl 99 -f $F -c 512 --chunks 8

# 位宽截断(B=8)
REEX_Q64_PSUM_BITS=8 ./build_cuda/bin/llama-perplexity -m $M -ngl 99 -f $F -c 512 --chunks 8

# GPU≡CPU 对齐验证(同一 B 两边结果应完全一致)
REEX_Q64_PSUM_BITS=8 ./build_cuda/bin/llama-perplexity -m $M -ngl 99 -f $F -c 512 --chunks 8  # GPU
REEX_Q64_PSUM_BITS=8 ./build_cuda/bin/llama-perplexity -m $M -ngl 0  -f $F -c 512 --chunks 8  # CPU

# 批量对比所有类型
for t in Q8_0_64 Q8_1_64 Q4_0_64 Q5_0_64 Q4_1_64 Q5_1_64 \
         Q4_K_64 Q5_K_64 Q6_K_64 Q2_K_64 Q3_K_64 Q4_K_64S Q5_K_64S Q2_K_64S; do
  ppl=$(./build_cuda/bin/llama-perplexity -m models/q64test/qwen2.5-0.5b-$t.gguf -ngl 99 \
        -f $F -c 512 --chunks 8 2>&1 | grep -oE "PPL = [0-9.]+" | tail -1)
  printf "%-12s %s\n" "$t" "$ppl"
done
```

### 实测结果(wikitext-2,`-c 512 --chunks 8`,f16 基线 = 15.55)

| 类型    | PPL   | 类型     | PPL   |
| ------- | ----- | -------- | ----- |
| Q8_0_64 | 15.70 | Q4_K_64  | 18.29 |
| Q8_1_64 | 15.70 | Q5_K_64  | 16.19 |
| Q6_K_64 | 15.72 | Q4_K_64S | 18.16 |
| Q5_1_64 | 16.19 | Q5_K_64S | 16.83 |
| Q5_0_64 | 16.63 | Q3_K_64  | 18.53 |
| Q4_1_64 | 18.05 | Q2_K_64  | 25.24 |
| Q4_0_64 | 18.21 | Q2_K_64S | 33.68 |

Psum 截断(Q4_K_64):off=18.29 → B=12/10/8≈18.2~18.4 → B=6=19.92 → B=4 崩溃。
GPU(`-ngl 99`)与 CPU(`-ngl 0`)在 B=8 下均为 **18.3640**,完全对齐。

## 4. 实测(Qwen3.5-35B-A3B,4×4090 layer split)

```bash
F16=/path/Qwen3.5-35B-A3B-f16.gguf
F=models/q64test/wikitext-2-raw/wiki.test.raw

# 量化(MoE,每类型约 5~10 分钟)
./build_cuda/bin/llama-quantize $F16 models/q64test_35b/Qwen3.5-35B-A3B-Q4_K_64.gguf Q4_K_64

# 跑分(多卡)
CUDA_VISIBLE_DEVICES=0,1,2,3 ./build_cuda/bin/llama-perplexity \
    -m models/q64test_35b/Qwen3.5-35B-A3B-Q4_K_64.gguf -ngl 99 -f $F -c 512 --chunks 8
```

### 结果(wikitext-2,`-c 512 --chunks 8`,f16 基线 = 6.1040,65G)

| 类型    | 大小 | PPL    | 类型     | 大小 | PPL          |
| ------- | ---- | ------ | -------- | ---- | ------------ |
| Q8_0_64 | 34G  | 6.1100 | Q6_K_64  | 26G  | 6.1305       |
| Q8_1_64 | 35G  | 6.1100 | Q5_K_64  | 22G  | 6.1530       |
| Q5_0_64 | 22G  | 6.1153 | Q4_K_64  | 18G  | 6.4427       |
| Q5_1_64 | 23G  | 6.2120 | Q4_K_64S | 18G  | 6.4983       |
| Q4_0_64 | 18G  | 6.4812 | Q3_K_64  | 6.1G | 8.0138       |
| Q4_1_64 | 19G  | 6.6158 | Q2_K_64  | 9.5G | 566.38(崩溃) |

- 8/6/5-bit 近无损;4-bit 退化 ~6%;3-bit 勉强可用;2-bit 崩溃(MoE 纯 2-bit 需 imatrix)。
- 单卡 ≡ 多卡(layer split)结果一致;`--split-mode row` 会破坏 64 元素 Psum 对齐,勿用。

### 位宽截断(Q4_K_64)

```bash
M=models/q64test_35b/Qwen3.5-35B-A3B-Q4_K_64.gguf
REEX_Q64_PSUM_BITS=8 CUDA_VISIBLE_DEVICES=0,1,2,3 ./build_cuda/bin/llama-perplexity -m $M -ngl 99 -f $F -c 512 --chunks 8  # GPU
REEX_Q64_PSUM_BITS=8 CUDA_VISIBLE_DEVICES=""        ./build_cuda/bin/llama-perplexity -m $M -ngl 0  -f $F -c 512 --chunks 8  # CPU
```

| 配置    | PPL    |
| ------- | ------ |
| 不截断  | 6.4427 |
| B=8 GPU | 6.4540 |
| B=8 CPU | 6.4768 |
