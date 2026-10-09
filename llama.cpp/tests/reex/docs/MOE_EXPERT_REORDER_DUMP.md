# MoE 专家重排采数

`dump_moe_prefill` 在真实 CUDA `mul_mat_id` sorted fallback 中抓取 router、
expert-major dispatch 和排序后的输入 hidden state。`mmid_postprocess.py` 再与 graph
callback 抓取的最终 gate weight 合并，生成与模拟器核对用的六字段产物。

## 构建合同

构建选项必须与 GGUF 的生成/验证运行时一致。仓库当前已有的标准
`Qwen3.5-35B-A3B-Q4_0_64.gguf` 由以下合同验证：

```bash
cmake -S . -B build_moe_dump -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DGGML_USE_REEX_Q64=ON \
  -DGGML_REEX_BF16_SCALE=OFF \
  -DGGML_REEX_BF16_PIPELINE=OFF
cmake --build build_moe_dump --target dump_moe_prefill -j
```

不要仅根据当前 CMake 默认值选择 scale/pipeline 合同。合同不匹配时程序仍可运行，
但 router 和 hidden state 可能数值失真。

纯 BF16 MoE 版本使用以下合同：

```text
HF converter: --outtype bf16 --reex-outtype-all --no-mtp
GGML_REEX_BF16_SCALE=ON
GGML_REEX_BF16_PIPELINE=ON
GGML_REEX_GDN_STEP_BF16=ON
```

该版本直接加载 BF16-all GGUF，不运行 `llama-quantize`，也不生成 Q4/Q8 权重。
`GGML_REEX_BF16_SCALE` 对纯 BF16 权重没有 Q64 scale 字段可解释；真正影响该运行
数值的是 `GGML_REEX_BF16_PIPELINE`、`GGML_REEX_GDN_STEP_BF16` 和具体 kernel。
中间 GGUF 必须先验证所有 tensor 都是 BF16。当前 Qwen3.5 BF16 pipeline 在 partial
CPU/CUDA offload 下不稳定，采数使用 `NGL=999` 全 GPU 路径。

BF16 gate/up 可能直接走 MMF/cuBLAS，没有 backend sorted buffer。此时后处理使用
graph callback 抓取的真实 router、最终 gate weight 和 MoE 输入 hidden state，按
expert id、token、top-k slot 做稳定排序；若 down 同时提供 backend mapping，两套
mapping 必须完全一致才会发布产物。

## 运行

一键脚本默认采 512 tokens、case 0、layer 39：

```bash
MODEL=/path/to/model.gguf \
BUILD_DIR="$PWD/build_moe_dump" \
NGL=5 \
tests/reex/scripts/run_moe_reorder.sh
```

可通过 `OUT`、`NTOK`、`LAYERS`、`CASES`、`NGL`、`THREADS` 覆盖默认值。
设置 `TOPK` 时，脚本使用 `ARCH_KEY` 做运行时 metadata override。
`run_full.sh` 默认采 6 个 case、所有层、8192 tokens；`run_tok4_4k.sh` 默认采
1 个 case、所有层、4096 tokens，并覆盖 top-k 为 4。两者都支持 `LAYERS` 显式筛选。

交付目录默认是 `${OUT}_simulator_delivery`，可通过 `DELIVERY_OUT` 覆盖。
只有一个 case/layer 时保持原来的平铺布局，目录直接包含 `inputs/`、`outputs/`、
manifest、验证结果和 README。存在多个 case/layer 时，每项放入对应的
`case_XX/layer_LL/` 子目录，每个子目录仍是相同格式的自包含交付包；根目录提供
汇总 README、运行元数据、验证报告和列出所有子包与文件校验和的 delivery manifest。
任一层验证失败或复制文件校验和不一致时，打包失败，不替换已有交付目录。

## 六字段合同

每个 `case_XX/layer_LL/` 下生成独立 `.npy`、统一 `expert_reorder.npz` 和
`expert_reorder_manifest.json`：

| 字段 | shape | 含义 |
| --- | --- | --- |
| `expert_counts` | `[E]` | 每个 expert 收到的 token-slot 数 |
| `expert_offsets` | `[E+1]` | expert 在排序结果中的 exclusive 边界 |
| `sorted_expert_ids` | `[T*K]` | 每个 expert-major row 的 expert id |
| `dispatch_indices` | `[T*K]` | expert-major row 到 `token*K+topk_slot` 的映射 |
| `sorted_gate_weights` | `[T*K]` | 最终 gate weight 按 dispatch 排序 |
| `sorted_hidden_states` | `[T*K,H]` | expert 输入 hidden state 按 dispatch 复制并排序 |

排序规则是 expert id 升序；同一 expert 内按 token、top-k slot 稳定排序。

`expert_reorder_manifest.json` 的 `inputs` 登记重排前 IDs、weights 和 hidden
state 的文件、shape、dtype 与 SHA-256；`interface_contract` 机器可读地声明 0-based
索引、token-major flatten 公式、稳定排序、dispatch 方向、`[E+1]` exclusive
offsets，以及 gate weight 的 dtype、只做 gather 和 bit-exact 比较规则。

一键脚本在所有校验通过后将本文复制为输出目录根部的 `REFERENCE.md`，并根据本次
manifest 生成带实际 `T/D/K/E` 和展开 shape 的 `README.md`。因此输出目录可以整体
直接交付，不依赖接收方访问源码仓库中的文档。

## 正确性门禁

采数后处理和最终门禁共同检查：

- `dispatch_indices` 是 `[0, T*K)` 的全排列；
- `expert_counts == diff(expert_offsets) == histogram(router)`；
- `router.flatten()[dispatch_indices] == sorted_expert_ids`；
- gate weight 与 hidden state 的 gather 结果一致；
- 同一层已采集的 gate/up/down `mul_mat_id` capture 的 router、dispatch、counts、
  offsets 完全一致；
- manifest 中的 shape、dtype 和 SHA-256 与 `.npy` 文件一致；
- weighted expert outputs 沿 top-k 求和后与 `moe_out` 一致。

最终门禁从 manifest 的 `tensors.*.file` 读取正式 `outputs/` 文件，并核对层目录
兼容副本与 `expert_reorder.npz`。它重新检查稳定 expert-major 排序，以及正式输入到
输出的 gate weight/hidden state gather，要求 shape、dtype 和数据逐位相同。

最终门禁命令：

```bash
python3 tests/reex/scripts/moe_validate.py --root "$OUT" --require-reorder
```

## 原始采数目录

`case_XX/raw/` 保存 graph callback 的原始 `.bin + .json` tensor，包括 top-k IDs、
gate weights、初始 hidden states、expert outputs、weighted outputs 和 `moe_out`。
它用于重新后处理、数值排障和 MoE reduction 校验。

`case_XX/mmid_raw/` 保存 CUDA `mul_mat_id` backend 的 router、dispatch、expert
counts 和 offsets，用于与 graph 稳定排序交叉验证。纯 BF16 gate/up 可能绕过 sorted
fallback，因此该目录不保证包含完整 gate/up payload。

模拟器正式接口是 `inputs/`、`outputs/`、manifest 和 README。`raw/` 与
`mmid_raw/` 可从精简交付副本中排除，但完整归档建议保留。
