# REEX Sage A8W8 技术实现（NPU Tensor 定点路径）

> 只覆盖满足**自研 NPU Tensor A8W8 统一定点矩阵乘**的实现：Prefill 与 Decode 两阶段的
> **KV cache 量化存取 → KQ A8W8 → PV A8W8**。Softmax 保持 FP。
> 定点合同：`INT8 × INT8 → INT32 → × scale`，且 scale 必须能提出归约维（否则非 NPU 合同）。
> MMQ 回退路径不满足该合同，本文不展开。目标仓库 `/mnt/data1/llq/rx-lm-quant/llama.cpp`。

## 如何打开（一宏全开，给使用者）

**编译总开关：`REEX_SAGE_A8W8`（本仓库默认 ON）。**  
打开后会同时：编入 Prefill/`full_mm` + Decode/`fused_decode` 内核、图侧标记、CUDA 拦截、默认升 Q8 KV，并在运行时默认启用整条 NPU 定点路径（KQ+PV）。无需再设环境变量。

```bash
# 推荐：默认即开
cmake -B build -DGGML_CUDA=ON -DREEX_SAGE_A8W8=ON ..
cmake --build build -j

# 跑推理时开 FA（Decode 走 fused；长 Prefill 走 tagged full_mm）
./build/bin/llama-cli -m $MODEL -ngl 99 --flash-attn on -p "..."
# 启动日志应出现：reex_sage: A8W8 on (group=64; ...)
```

| 开关 | 作用 |
|------|------|
| `-DREEX_SAGE_A8W8=ON` | **全开**编译 + 运行时默认启用（KQ/PV Prefill+Decode） |
| `-DREEX_SAGE_A8W8=OFF` | 不编入，与官方路径等价 |
| `LLAMA_REEX_SAGE_A8W8=0` | 同一二进制运行时关掉，对照官方 FA |
| `LLAMA_REEX_SAGE_GROUP=16` | 可选；P/V 块从默认 64 改为 16 |

限制：`head_dim≤256`，超出直接拒绝，不回退到其他 Attention。Prefill 的 K 按 4096 一组计算，上下文长度跟随模型，不再把 4096 当作上限。可选旁路（1a / fused prefill 等）见 [`README.md`](README.md)，**不是**主路径必开项。

## 0. 两阶段的 NPU 合同入口

| 阶段 | 触发 | Kernel 文件 | KQ / PV |
|------|------|------------|---------|
| **Prefill**（`Nq>1`） | tagged mul_mat → CUDA 拦截 | `reex_sage_full_mm.cu`（`reex_sage_try_full_mm`） | per-token QK；per-block×per-channel PV（WMMA/dp4a INT32） |
| **Decode**（`Nq=1`） | Flash 节点 → fattn 拦截 | `reex_sage_fused_decode.cu`（packed） | per-token QK；per-block×per-channel PV（dp4a INT32，与 Prefill 同 `p_block`） |

图侧：`src/llama-graph.cpp` 用 `reex_sage_mul_mat_a8w8(k,q,QK)` / `(v,kq,PV)` 打标记；
`ggml-cuda.cu` MUL_MAT → `reex_sage_try_full_mm`；`fattn.cu` → `reex_sage_try_fused_decode`。
总开关：编译 `REEX_SAGE_A8W8=ON`（默认全开）；`GROUP=64` 决定 `p_block`。

**符号**：`D` head_dim(=128)，`Dv` V 头维，`Nq/Nkv` query/KV 长度，`Hq/Hkv` head 数（`GQA=Hq/Hkv`），`p_block=64`。

---

## 1. KV cache：量化存储与读取反量化

### 1.1 结论（V 的两层）

```text
① 主 cache（持久）：按【行=token】写 Q8_0，沿 head_dim 每 32 维一个 block（行内 scale）
② PV 前侧车：按【列=channel】反量化为 float → 再 INT8（列向/分块 scale）→ 才进 A8W8
```

行方向 `d` 在归约维 token 上每行不同，**不能**直接做 PV；必须「列向反量化 → 再量化」。

### 1.2 写入：行方向 Q8_0（函数链）

```text
reex_sage_maybe_enable_q8_kv()          // llama-context：type_k/type_v → Q8_0
  → llama_kv_cache::cpy_v()             // llama-kv-cache.cpp，非转置分支
       view_2d(v_cur, n_embd_v_gqa, n_tokens)
       ggml_set_rows(ctx, v_cache_Q8_0, v_cur, v_idxs)
         → ggml_cuda_op_set_rows / ggml_cuda_cpy
              ggml_cpy_f32_q8_0_cuda / ggml_cpy_f16_q8_0_cuda   // cpy.cu
```

- 一行 = 一个 token 的 `n_embd_v_gqa`（含各 KV head 的 Dv）连续元素。
- 沿行内每 32 维：`d=amax/127`，`qs[i]=round(x/d)` → `block_q8_0`。
- Prefill 写多行；Decode 每步追加 1 行；**历史行永不改写**。
- K 同构：`cpy_k` → `set_rows` → 同上。

### 1.3 读取反量化（列向读出 float）

原语（Decode 直接用；Prefill 经 `reex_sage_load_v` → 对 Q8_0 走同类 dequant）：

```48:52:ggml/src/ggml-cuda/reex/reex_sage_quant.cuh
static __device__ __forceinline__ float reex_sage_dequant_q8_channel(
        const char * ptr, const size_t token_nb, const int t, const int c) {
    const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(ptr + t * token_nb) + (c / REEX_SAGE_QK);
    return float(blk->qs[c % REEX_SAGE_QK]) * __half2float(blk->d);
}
```

```41:48:ggml/src/ggml-cuda/reex/reex_sage_full_mm.cu
static __device__ __forceinline__ float reex_sage_load_v(
        const char * ptr, const ggml_type type,
        const size_t nb0, const size_t nb1,
        const int t, const int c, const int v_fa_layout) {
    return v_fa_layout
        ? reex_sage_load_xy(ptr, type, nb0, nb1, c, t)   // FA: [Dv, Nkv]
        : reex_sage_load_xy(ptr, type, nb0, nb1, t, c);  // 转置布局
}
```

`V_f[t,c] = qs[c%32] · d(c/32)`：读的是**该 token 行内** Q8_0 的 scale，不是列向 scale。

### 1.4 列向再 INT8 → sidecar（真正进 MAC）

量化原语：`reex_sage_quant_s8` / `reex_sage_quant_u7`（`reex_sage_quant.cuh`）。

| 阶段 | 求列向 scale | 再量化写 sidecar | 布局 |
|------|--------------|------------------|------|
| Prefill | `reex_sage_v_scale_kernel`（每 `p_block`×每 c） | `reex_sage_pack_v_kernel` | token-major `v8[t,c]`，`vs[blk,c]` |
| Decode | `decode_update_q8` 内 `pack_v_block`（每 `p_block`×每 c） | 同 kernel 写 `v8` | channel-major `v8[c*cap+t]`，`vs[blk,c]` |

Prefill 打包入口（host 一次 launch 两核）：

```1254:1278:ggml/src/ggml-cuda/reex/reex_sage_full_mm.cu
static void reex_sage_launch_v_pack(...) {
    reex_sage_v_scale_kernel<<<...>>>(v->data, v_scale, ...);  // 列向 amax → vs[blk,c]
    reex_sage_pack_v_kernel<<<...>>>(v->data, v_scale, v8, ...); // load_v→quant_s8→v8
}
```

`pack_v` 内核要点：`out[c] = quant_s8(load_v(..., t, c), vs[c])`（`vs` 取自 `t/p_block` 那一段）。

Decode append（只重 pack **当前 `p_block`**，已封口块不动）：

```109:156:ggml/src/ggml-cuda/reex/reex_sage_fused_decode.cu
    const auto pack_v_block = [&](const int t0, const int t1) {
        const int blk = t0 / p_block;
        // vs[blk,c] = amax(|V[t,c]|)/127；v8[c*cap+t] = quant_s8(...)
    };
    // mode==2: pack_k_token(last); pack_v_block((last/p_block)*p_block, last+1);
```

---

## 1.5 V：存 → 反量化 → 再量化 → PV（一图）

```text
【写】V_f32/f16
   llama_kv_cache::cpy_v → ggml_set_rows → ggml_cpy_f*_q8_0_cuda
   → 主 cache 行 Q8_0（每 token，沿 Dv 每 32 维一个 d）     ← 持久，历史不改

【读+列向再量化】Attention PV 前
   Prefill: try_full_mm(PV)
              → reex_sage_launch_v_pack
                   → v_scale_kernel: 对每个 (blk,c) 扫 t∈blk，load_v/dequant → vs[blk,c]
                   → pack_v_kernel:  V_f=load_v → v8=quant_s8(V_f, vs)
   Decode:  fused_decode
              → decode_update_q8: dequant_q8_channel → vs[blk,c] → v8（append 只动当前块）
              → decode_packed_kernel: 只读 sidecar，不再碰 Q8_0

【PV A8W8】
   Acc_blk = Σ_{t∈blk} int32(p8)·int32(v8);  O[c] = Σ_blk Acc_blk · ps[blk] · vs[blk,c]
```

两种 block 勿混：**存储** = Q8_0 沿 Dv×32；**PV 再量化** = Prefill 与 Decode 均 `p_block=64` 沿 token。

---


## 2. KQ A8W8 矩阵乘

数学 `S = (Q·attn_scale) · (K−μ)ᵀ`，归约维 = `D`。μ = 有效 KV 上 K 沿 token 维的均值（per-channel）。

**量化粒度**（满足 NPU：归约维 D 上 Q、K 各一个 scale，可提出）：

| 操作数 | 粒度 | scale | payload |
|--------|------|-------|---------|
| Q | per-token | `qs = amax(Q·attn_scale)/127` | `q8 = s8` |
| K | per-token | `ks[t] = amax(K[t])/127` | `k8[t] = s8(K raw)` |
| μ | per-channel | — | `k_mean[d]`，`q_dot_mean = Σ_d q[d]·μ[d]`（标量） |

**K smoothing 不烤进 k8**：`Q·(K−μ)=Q·K−Q·μ`，`Q·μ` 每行常量→累加后减一个标量。好处：K 增长时新 token 的 k8 不受历史 μ 影响，可增量 append。

**统一定点公式**：

```text
Acc[t] = Σ_d int32(q8[d]) · int32(k8[t,d])          # INT32（dp4a / WMMA）
S[t]   = float(Acc[t]) · qs · ks[t] − q_dot_mean (+ mask)
```

attn_scale 已进 Q，官方 softmax 收 `scale=1`（`reex_sage_softmax_scale`）。

### 2.1 Prefill（`full_mm.cu`）

`reex_sage_k_mean_kernel`(μ) → `reex_sage_pack_q_kernel`(q8 + q_dot_mean) →
`reex_sage_pack_k_kernel`(仅 `t_off` 后新 token → k8) → `reex_sage_full_qk_tc64_kernel`(WMMA INT8→INT32 − q_dot_mean) → 官方 softmax。

### 2.2 Decode（`fused_decode.cu`，`Nq=1`）

`reex_sage_decode_update_q8` 增量更新 k8/ks/μ；`reex_sage_decode_packed_kernel`：

```268:275:ggml/src/ggml-cuda/reex/reex_sage_fused_decode.cu
    for (int t = tid; t < n_use; t += int(blockDim.x)) {
        const int32_t acc = reex_sage_dot_i8(q8, k_base + t * D, D);
        float m = 0.0f;
        if (mask_data != nullptr) {
            m = __half2float(reinterpret_cast<const half *>(mask_data + t * mask_nb0)[0]);
        }
        logits[t] = float(acc) * q_scale * ks[t] - q_dot_mean + m;
    }
```

---

## 3. PV A8W8 矩阵乘

数学 `O = P · V`，归约维 = `Nkv`（或 `p_block` 分块），P 非负、V 有符号。

**为何 V 必须 per-channel**（NPU 合同关键）：若每 token 自带 `sv[t]`，则
`O[c]=Σ_t p8[t]·v8[t,c]·(ps·sv[t])`，`sv[t]` 提不出 `Σ` 外，无法一次反量化。
必须让同一通道 c 在归约维共享 `sv[c]`（或按 `p_block` 分块共享），才是统一定点：

```text
Acc[c] = Σ_t int32(p8[t]) · int32(v8[t,c])          # INT32（dp4a / WMMA）
O[c]   = float(Acc[c]) · scale_p · scale_v[c]
```

**量化粒度**：

| 操作数 | Prefill | Decode | 说明 |
|--------|---------|--------|------|
| P | **per-block**（`p_block=64`）`u7` | **per-block**（同 `p_block`）`u7` | `[0,127]` |
| V | **per-block×per-channel** `s8` | **per-block×per-channel** `s8` | 每块每列一个 `sv[blk,c]` |

Decode append 只重算**当前块**（`t∈[blk·p_block, last]`）的 `sv` 并从 Q8_0 再 pack；已封口的历史块不再 grow-requant 整列。

> 行方向 Q8_0 的 `d`（沿 Dv 每 32 维）**不能**直接当 PV 的归约维 scale——那样每 token `d` 不同、提不出 Σ。所以 PV 必须对 V 沿 **token/block 维** 重量化出 `sv[c]`，这正是 NPU 合同与 MMQ 回退的分界。

### 3.1 Prefill PV 调用链（`full_mm.cu`）

```text
llama-graph: reex_sage_mul_mat_a8w8(v, kq, PV)
  → ggml-cuda MUL_MAT → reex_sage_try_full_mm(tag=PV)
       → reex_sage_launch_v_pack          // §1.4：列向 vs + v8
       → reex_sage_full_pv_tc64_ktile_kernel
            现场 quant_u7(P, p_block) → WMMA INT8×INT8→INT32 → ×psc×vsc
       → reex_sage_pv_reduce_ktile_kernel
            按 ks=0..n_ksplit-1 固定顺序 left fold
```

当 `NK>64` 时，每个 K tile 先写独立 `part_o`，再由 reduce kernel 按固定 `ks` 顺序合并。workspace 以 256 MiB 为上限分 wave；跨 wave 仍按 `ks` 递增顺序累加。该路径不再由多个 CUDA block 对同一 F32 输出执行 `atomicAdd`，避免浮点归并顺序随 block 调度变化。`NK<=64` 时只有一个 writer，直接写输出。

### 3.2 Decode PV 调用链（`fused_decode.cu`）

```text
fattn: reex_sage_try_fused_decode
  → reex_sage_fused_decode
       → reex_sage_decode_update_q8       // dequant_q8 → vs[blk,c]/v8（按 p_block）
       → reex_sage_launch_decode
            → reex_sage_decode_packed_kernel
                 Softmax(FP) → per-block quant_u7(P) → dp4a(p8,v8) →
                 O[c]=Σ_blk Acc_blk · ps[blk] · vs[blk,c]
```

内核内 PV（sidecar 已是列向 INT8，scale 按块）：

```281:317:ggml/src/ggml-cuda/reex/reex_sage_fused_decode.cu
    const int n_p_blocks = (n_use + p_block - 1) / p_block;
    for (int b = tid; b < n_p_blocks; b += int(blockDim.x)) {
        // ps[b] = amax(P[t0:t1]) / 127
        p_scale[b] = fmaxf(amax / 127.0f, REEX_SAGE_F32_TINY);
    }
    ...
    p8[t] = reex_sage_quant_u7(logits[t], p_scale[t / p_block]);
    ...
            out += float(acc) * p_scale[b] * vs[b * DV + c];
```

**Decode 增量**：`update_q8` append 时只重算当前 `p_block` 的 `vs[blk,c]`，并从 Q8_0 重 pack 该块；历史已封口块保持各自 scale。

---

## 4. 端到端时序

**Prefill 一批**：写多行 Q8_0 → `k_mean/pack_q/pack_k` → `full_qk_tc64` −q_dot_mean → 官方 softmax → `v_scale/pack_v` → `full_pv_tc64_ktile` 写每个 K tile partial → `pv_reduce_ktile` 有序 left fold → O。

**Decode 一步**（单 head）：

```text
K_new,V_new → cpy→Q8_0 追加主 cache（历史不改）
update_q8: append k8/ks/μ；v8 按 p_block×channel pack（只动当前块）
KQ: Acc=Σ int32(q8·k8);  S[t]=Acc·qs·ks[t]−q_dot_mean+mask
Softmax(FP) → P → p8=u7(P, ps[blk])
PV: 每块 Acc=Σ int32(p8·v8);  O[c]+=Acc·ps[blk]·vs[blk,c]  → FFN
```

两阶段 PV 都是 `p_block=64`（或整列）分块、每块独立 scale 的统一 `INT8×INT8→INT32→×scale`，满足 NPU Tensor A8W8。

---

## 5. 源码锚点

| 主题 | 文件 · 符号 |
|------|-------------|
| 图标记 / softmax scale | `reex_sage_attention.cpp`：`reex_sage_mul_mat_a8w8`, `reex_sage_softmax_scale` |
| 拦截 | `ggml-cuda.cu`：`reex_sage_try_full_mm`；`fattn.cu`：`reex_sage_try_fused_decode` |
| 合同 + MAC | `reex_sage_quant.cuh`：`quant_s8/u7`, `dequant_q8_channel`, `dot_i8`, `dp4a` |
| KV 写入/反量化 | `cpy.cu`：`ggml_cpy_f32/f16_q8_0`, `cpy_blck_q8_0_f32`；`llama-kv-cache.cpp`：`cpy_k/cpy_v` |
| Prefill KQ | `full_mm.cu`：`k_mean_kernel`, `pack_q_kernel`, `pack_k_kernel`, `full_qk_tc64_kernel` |
| Prefill PV | `full_mm.cu`：`v_scale_kernel`, `pack_v_kernel`, `full_pv_tc64_ktile_kernel`, `pv_reduce_ktile_kernel` |
| Decode KQ/PV | `fused_decode.cu`：`decode_update_q8`, `decode_packed_kernel` |
| sidecar slot | `reex_sage_{decode_slot, k_slot, full_slot}` |

*版本 2026-09-21：Prefill/Decode PV 均 `p_block`×channel；Prefill 跨 K tile 使用有序 partial fold；KV 存取 → KQ → PV。*
