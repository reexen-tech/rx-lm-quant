# `src/reex/` — 本仓库 REEX 自研接入的 llama 层源码

本目录存放 REEX 在 llama 层（`src/llama-*`）的本地适配代码，与 upstream llama.cpp 隔离。

## SageAttention A8W8

**状态：** [`REEX_SAGE_STATUS.md`](REEX_SAGE_STATUS.md) · **实现（QK/PV/KV）：** [`REEX_SAGE_A8W8_TECH_IMPL.md`](REEX_SAGE_A8W8_TECH_IMPL.md) · 评测：`REEX_SAGE_A8W8_REPORT.md`。

### 一宏全开（给使用者）

总开关 **`REEX_SAGE_A8W8`**：ON 时编入并默认启用整条 NPU Tensor 定点路径（Prefill+Decode 的 KQ/PV，`INT8×INT8→INT32×scale`；Softmax 仍官方 FP；默认升 Q8 KV，group=64）。**无需**再设 `LLAMA_REEX_SAGE_A8W8=1`。

```
cmake -B build -DGGML_CUDA=ON -DREEX_SAGE_A8W8=ON ..   # 本仓库默认 ON
cmake --build build -j
# 推理：--flash-attn on；日志应有 reex_sage: A8W8 on (group=64; ...)
```

关：`-DREEX_SAGE_A8W8=OFF`（不编译）或运行时 `LLAMA_REEX_SAGE_A8W8=0`（对照官方）。细网格：`LLAMA_REEX_SAGE_GROUP=16`。

| 文件 | 角色 |
| --- | --- |
| `reex_sage_attention.{h,cpp}` | 开关、mul_mat 标记、Q8 KV、FA/full 门控 |
| `…/reex_sage_quant.cuh` | 量化合同 + `__dp4a` MAC |
| `…/reex_sage_fused_decode.{cuh,cu}` | 主 decode（P/V 与 prefill 同 `p_block`） |
| `…/reex_sage_fused_decode_1a.cu` | 1a：per-channel V decode |
| `…/reex_sage_v_pc_*` / `v_per_channel.*` | 1a V side-store（`set_rows` lazy） |
| `…/reex_sage_full_mm.{cuh,cu}` | prefill QK/PV（WMMA / dp4a） |
| `…/reex_sage_cpy.*` | Q8 copy / F16→Q8 |
| `…/reex_sage_fused_prefill.*` | 可选 fused prefill（默认关） |
| `…/reex_sage_golden.cu` | 独立 golden（不链库） |

**1a（可选）：** `LLAMA_REEX_SAGE_V_PER_CHANNEL=1` — decode 用持久 `v_payload[t,c]` + `scale_v[c]`，避免每步对 Q8 V 再量化。

配置（Softmax 保持 llama.cpp 官方实现）：

| llama.cpp 配置 | 图 | KV | QK/PV |
| --- | --- | --- | --- |
| `--flash-attn off` | full attention（`soft_max_ext`） | K 可 Q8_0，V 保持 F16 | tagged `reex_sage_full_qk/pv` |
| `--flash-attn on` + Q8 K/V + `q_len==1` | FA | Q8_0 K/V | fused decode（Q 先乘 attn scale） |
| `--flash-attn on` + Q8 K/V + 长 prefill | full attention | Q8_0 K/V | tagged `reex_sage_full_qk/pv`（默认更快） |
| `--flash-attn auto` | 官方 auto_fa 决定 | 默认 F16 时升为 Q8 K/V | 同上 |
| 用户 `-ctk/-ctv` | 尊重用户类型 | 仅纠正「量化 V + FA off」 | 按上表 |

官方文件只保留 `#ifdef REEX_SAGE_A8W8` + `// === REEX_SAGE BEGIN/END ===` 薄适配点，不要把算法实现写回 `cpy.cu` / `fattn.cu` / `llama-graph.cpp`。

调试（可选，默认都关）：

| 变量 | 作用 |
| --- | --- |
| `LLAMA_REEX_SAGE_A8W8=0` | 运行时关掉，对照官方 FA |
| `LLAMA_REEX_SAGE_GROUP=16` | P/V 用 16，不用默认 64 |
| `LLAMA_REEX_SAGE_F16_KV=1` | 不自动升 Q8 KV |
| `LLAMA_REEX_SAGE_TC=0` | 关闭 WMMA，回退 `__dp4a` |
| `LLAMA_REEX_SAGE_TRACE=1` | kernel 路径日志 |
| `LLAMA_REEX_SAGE_TIME=1` | CUDA event 计时（会 sync） |
| `LLAMA_REEX_SAGE_FUSED_PREFILL=1` | 长 prefill 走 fused（默认关，尚未更快） |
| `LLAMA_REEX_SAGE_V_PER_CHANNEL=1` | 1a per-channel V decode |
| `LLAMA_REEX_SAGE_V_SCALE_POLICY` | `grow_requant`（默认）/ `clip` / `reject` |

---

本目录同时存放 TurboQuant 在 llama 层的本地适配代码。

## 编译开关

`reex_sage_attention.*` 由 `-DREEX_SAGE_A8W8` 控制（本仓库默认 ON）。
TurboQuant 文件仍仅在 `cmake -DREEX_TURBOQUANT=ON` 时编进 `libllama`；OFF 时与 upstream 等价。

## 命名约定

- 文件名：`reex_turboquant_<功能>.{h,cpp}`，例如 `reex_turboquant_layer_spec.cpp`、`reex_turboquant_innerq.cpp`、`reex_turboquant_trace.h`。
- C++ 命名空间：`reex_turboquant::`。
- 不在本目录使用任何 `turbo_*`、`block_turbo*` 等可能与 TheTom / 上游撞名的符号。

## 模块清单（Phase 1-2 落地后填）

| 文件 | 角色 |
| --- | --- |
| `reex_turboquant_layer_spec.{h,cpp}` | `resolve_layer_spec(hparams, type_k, type_v, il)` 纯函数，依据用户全局 `-ctk` / `-ctv` 选择 + head_dim WHT 整除性，决定哪些层最终用 `TQ_K3 / TQ_V2 / TQ_V4`。 |
| `reex_turboquant_innerq.{h,cpp}` | InnerQ per-channel 方差统计与 scale_inv 张量构造。 |
| `reex_turboquant_trace.h` | `LLAMA_REEX_TRACE` 控制的轻量打点。 |

更多设计细节见 `docs/turboquant/01_设计与实现计划.md`。
