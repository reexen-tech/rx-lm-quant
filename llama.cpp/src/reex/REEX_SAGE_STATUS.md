# REEX Sage A8W8 — 状态（短）

更新：2026-08-24。  
实现细节（QK/PV 量反量化、KV 存取）：[`REEX_SAGE_A8W8_TECH_IMPL.md`](REEX_SAGE_A8W8_TECH_IMPL.md)  
长评测：[`REEX_SAGE_A8W8_REPORT.md`](REEX_SAGE_A8W8_REPORT.md)（含 35B-F16 第 11 节；**Decode `p_block` 对齐**第 12 节）。

## 主路径：完成

| 项 | 状态 |
| --- | --- |
| QK `Q₈×K₈→INT32×scale` | ✅ prefill `full_mm` + decode `fused_decode` |
| PV `P₈×V₈→INT32×scale` | ✅ prefill + decode 均 **per-block×channel**（`p_block=64`）；Softmax 仍官方浮点 |
| 图标记 / CUDA 拦截 | ✅ `reex_sage_mul_mat_a8w8` + `try_full_mm` / `try_fused_decode` |
| **一宏全开** | ✅ `-DREEX_SAGE_A8W8=ON`（默认）→ 编译+运行时全开；无需再设 env |
| 默认 | ✅ group=64；自动升 Q8 KV（FA on 时） |
| 限制 | `head_dim≤256`（超出拒绝，不回退）。Prefill 的 K 按 4096 分组计算，上下文长度跟随模型 |

对照：`LLAMA_REEX_SAGE_A8W8=0`。用法见 [`REEX_SAGE_A8W8_TECH_IMPL.md`](REEX_SAGE_A8W8_TECH_IMPL.md) 文首。

## 1a（per-channel V 旁路）：decode 可用

省掉 PV 每 tile 对 Q8_0 V 再量化；整段序列共享 `scale_v[c]`。

| 组件 | 文件 | 状态 |
| --- | --- | --- |
| Host ABI | `reex_sage_v_per_channel.*` | ✅ |
| Device store | `reex_sage_v_pc_{cuda,store}.*` | ✅ lazy `set_rows` |
| Decode kernel | `reex_sage_fused_decode_1a.cu` | ✅ |
| 入口 | `fattn.cu` 先试 1a | ✅ |

开关：`LLAMA_REEX_SAGE_V_PER_CHANNEL=1`（需 A8W8 编译 ON）。  
策略：`LLAMA_REEX_SAGE_V_SCALE_POLICY=grow_requant|clip`。

未做：1a prefill、空卡吞吐、生成样例、thu-ml 数值对齐。

## 关键文件

- llama：`src/reex/reex_sage_attention.*`，`README.md`
- CUDA：`ggml/src/ggml-cuda/reex/reex_sage_{quant,full_mm,fused_decode*,cpy,v_pc*}.*`
- 公开 C API：`ggml/include/ggml-reex-sage.h`
