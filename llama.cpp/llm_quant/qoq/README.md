# === REEX_QOQ BEGIN: QoQ offline package documentation ===

# QoQ 离线量化

与 `llm_quant/awq`、`llm_quant/gptq`、`llm_quant/smoothquant`、`llm_quant/spinquant` **并列**。
本目录是自研离线参考与 DeepCompressor dump packer，**不修改**上游 `convert_hf_to_gguf.py` 或 `tools/`。

产出在线推理使用的 **`QSERVE_G64`（progressive W4 / Q4, group=64）**。
GGUF type id 为 61。这是官方 QoQ 权重路径需要的**唯一**新类型；不改、也不依赖 `Q2` / `Q2_K_64S` 等其它 Q64 类型。
块布局见 `ggml/include/ggml-qserve.h`（在线侧，与本包分离）。

| 阶段 | 位置 | 职责 |
|------|------|------|
| 离线 QoQ | **本目录** | SmoothAttention、progressive W4 参考、DC dump → GGUF |
| 在线 kernel | `ggml/` 中带 `REEX_QOQ` 标记的文件 | W4A8 GEMM / KV4（与本包分开提交） |

完整 QoQ（rotation / channel reorder / Smooth / GPTQ + progressive W4）由
本目录 **`vendor/deepcompressor`** 完成，写出 `model.pt` / `scale.pt`。
packer 只把这两份 dump **编码一次** 写入 GGUF。不要再用 F16 基线对 DC 已给出的 linear
做第二次 progressive 量化。

`qserve_pack_from_dc.py` **本身不会**跑 DeepCompressor，也**不会**从 HuggingFace
直接量化。官方码字路径需要三样输入：

| 输入 | 从哪来 | 作用 |
|------|--------|------|
| `model-bf16.gguf`（或历史 F16） | `convert_hf_to_gguf.py --outtype bf16` | GGUF 骨架 + DC 没覆盖的张量（embd / norm）。权重起点应是 **bf16/fp32**，不要先落成 F16 再量化 |
| `model.pt` | DeepCompressor `--save-model true` | 变换后的 fake-quant 浮点权重 |
| `scale.pt` | 同上 | codes / s0 / s1 / scaled_zero。历史 dump 里 **scale.0 是 fp32**；本包默认把 `scale.0` **写成 bf16**，GGUF `s0` 同一类型 |

没有 DC dump 时，可用 `qserve_pack_native_gguf.py` 做 F16 basic-quantization，**不是**官方 QoQ，码字不会与 DC GPTQ bit-exact。

DC 配方里 **`quant.wgts.scale_dtypes[0]`** 就是 `scale.0`，可以设成 bf16 或 fp16（`eval_dtype` 认 `torch.bfloat16` / `bf16` / `torch.float16` / `fp16`）：

```yaml
# llm_quant/qoq/configs/qoq-g128.yaml          # 默认
scale_dtypes:
  - torch.bfloat16   # ← scale.0
  - sint8
# llm_quant/qoq/configs/qoq-g128-fp16.yaml     # 历史官方
scale_dtypes:
  - torch.float16
  - sint8
```

命令行覆盖同一项：`--wgts-scale-dtypes torch.bfloat16 sint8`。  
`qoq_pipeline.py --s0-dtype bf16|fp16` 会改配方、写出对应 `scale.pt`，并让 GGUF `s0` 与之对齐。

一条命令（默认用本包 `vendor/deepcompressor` + `configs/qoq-g128.yaml`，`scale.0`/`s0` = **bf16**）：

```bash
PYTHONPATH=gguf-py python llm_quant/qoq/scripts/qoq_pipeline.py \
  --hf-model /path/to/Qwen3.5-9B \
  --f16-gguf /path/to/Qwen3.5-9B-f16.gguf \
  --model-name qwen3.5-9b \
  --calib-path /path/to/calib_dataset \
  --output-dir /path/to/out
```

`--output-dir` 里会有 `model.pt`、`scale.pt`（`scale.0` 为 bf16）、`model-qserve-g64.gguf`（`qserve.s0_dtype=bf16`）。
复现历史 fp16 码字：`--s0-dtype fp16`。在线侧读该 metadata；无字段时按 fp16（旧 GGUF）。
没有 `--f16-gguf` 时加 `--convert-f16`。已有 dump 只 pack：`--skip-dc --dc-state model.pt --dc-scale scale.pt`。
DC 额外参数写在 `--` 后面，例如 `-- --smooth-proj-alpha 0.25`。

```
llm_quant/qoq/
  vendor/deepcompressor/  # 搬进来的 DC（LLM PTQ）
  configs/qoq-g128.yaml        # 默认配方：scale.0 = bf16
  configs/qoq-g128-fp16.yaml   # 历史：scale.0 = fp16
  scale_dtype.py          # scale.pt / GGUF s0 类型
  qserve_quant.py
  scripts/
  test/
```

## 1. DeepCompressor dump → QSERVE_G64

需要 PyTorch（导入 `model.pt` / `scale.pt`）。本机没有 torch 时可用已挂载仓库的 Docker（例如 `deeplearning` / `quant-gru-pytorch:cuda128`），并设 `PYTHONPATH=gguf-py`。在仓库根目录：

```bash
PYTHONPATH=gguf-py python llm_quant/qoq/scripts/qserve_pack_from_dc.py \
  --f16-gguf /path/to/model-f16.gguf \
  --dc-state /path/to/model.pt \
  --dc-scale /path/to/scale.pt \
  --output /path/to/model-qserve-g64.gguf
```

- `--dc-scale`：导入 DC 的 codes / s0 / s1 / scaled_zero（G128 拆成两个 G64，共享 s1/zero）。
- 无 `--dc-scale`：对 DC 浮点再跑 `quantize_w4(g=64)`（与 DC GPTQ 码字不 bit-exact）。
- 没有 DC dump、只做 F16 basic-quantization pack：

```bash
PYTHONPATH=gguf-py python llm_quant/qoq/scripts/qserve_pack_native_gguf.py \
  --f16-gguf /path/to/model-f16.gguf \
  --manifest-gguf /path/to/model-q4_0_64.gguf \
  --output /path/to/model-qserve-g64.gguf \
  --device cpu
```

`--manifest-gguf` 用来对齐「哪些张量量化」，通常用同一套 `Q4_0_64` 清单。

仅导出变换后的 F16 GGUF（不做 W4）：

```bash
PYTHONPATH=gguf-py python llm_quant/qoq/scripts/dc_export_f16_gguf.py \
  --base /path/to/model-f16.gguf \
  --state /path/to/model.pt \
  --output /path/to/model-dc-f16.gguf \
  --source deepcompressor-qoq
```

已有 `model.pt` / `scale.pt` 时只跑 packer（上面一条命令的最后一步）：

看参数：`python llm_quant/qoq/scripts/qoq_pipeline.py --help`；
`python llm_quant/qoq/scripts/qserve_pack_from_dc.py --help`

## 2. 参考量化 API

```python
from llm_quant.qoq import quantize_w4, quantize_activation, matmul_w4a8

w4 = quantize_w4(weight_nk, group_size=64)   # 64 / 128 / -1
y = matmul_w4a8(w4, activation_tk)
```

`QSERVE_G64` 块布局：每组 36B（**bf16 或 fp16** s0 + u8 s1 + i8 scaled-zero + 32B UINT4）。默认 bf16，与 `scale.pt` 的 `scale.0` 一致。

## 3. 验证

不依赖 GPU / 模型权重，只需 numpy：

```bash
python3 llm_quant/qoq/test/test_qserve_quant.py
python3 llm_quant/qoq/test/test_qserve_native_packer.py
python3 llm_quant/qoq/test/test_scale_dtype.py
```

- `test_qserve_quant.py`：progressive W4 形状/保护限、pack roundtrip、W4A8 与反量化参考对齐、KV4、SmoothAttention。
- `test_qserve_native_packer.py`：NumPy packer 与参考实现 **wire bit-exact**；有 CUDA 时再比 GPU packer。

端到端数字见第 5 节。复现命令按第 1 节出 GGUF。

## 4. 在线推理

在线类型与 kernel 在 `ggml/`：`ggml-qserve.h` / `ggml-qserve.c`、CPU `qserve_cpu.h`、CUDA `qserve_mm.cu`。
GGUF type id **61** = `QSERVE_G64`。加载时读 `qserve.s0_dtype`（可用 `QSERVE_S0_DTYPE=bf16|fp16` 覆盖）。
默认走 CUDA W4A8；`QSERVE_FORCE_DEQUANT=1` 回退到 dequant + cuBLAS。

```bash
./build/bin/llama-cli -m /path/to/model-qserve-g64.gguf -ngl 99 -p "Hello"
./build/bin/llama-perplexity -m /path/to/model-qserve-g64.gguf \
  -f wiki.test.raw -c 512 --chunks 8
```

## 5. 端到端结果

整理进 `llm_quant/qoq/` **没有改 GGUF 码字**。

### 5.1 复跑：Qwen3.5-9B QoQ W4 + 官方 FA

| 项 | 历史 | 本次复跑（同一 GGUF） |
|---|---|---|
| 协议 | WikiText-103 test，`-c 4096 --chunks 32 -b 4096 -ngl 99 --flash-attn on` | 相同 |
| PPL | **7.3133 ± 0.07452** | **7.3133 ± 0.07452** |
| 逐 chunk | `[1]8.8170 … [32]7.3133` | 逐位相同 |

### 5.2 整理后 packer 重 pack（同一 DC dump）

Docker `deeplearning`（`torch 2.10.0.dev20251208+cu128`，`PYTHONPATH=gguf-py`）跑 `llm_quant/qoq/scripts/qserve_pack_from_dc.py`。

| 项 | 历史 pack | 整理后 repack |
|---|---|---|
| packed / F16-DC | 200 / 227 | 相同 |
| mean rel MSE | `2.678204208489825e-6` | **逐位相同** |
| 文件大小 | 7984391616 B | 相同 |
| GGUF | 56 个 metadata、427 个张量 | **全部码字 bit-exact** |
| Wiki 32×4096 PPL | **7.3133 ± 0.07452**（历史 GGUF） | **7.3133 ± 0.07452**，32 chunk 逐位相同 |

### 5.3 同一 DC dump：`scale.0` / GGUF `s0` 改为 bf16

历史 dump 的 248 个 `scale.0` 是 **fp32**，且这些值都能被 **fp16 精确表示**（相对误差 0）。转成 bf16 后相对 fp32：mean rel ≈ **0.16%**。

同一 Wiki 32×4096、官方 FA（`LLAMA_REEX_SAGE_A8W8=0`）：

| s0 | PPL | 相对历史 fp16 |
|---|---|---|
| fp16（历史 / 默认旧 GGUF） | **7.3133 ± 0.07452** | — |
| bf16（新 pack，`qserve.s0_dtype=bf16`） | **7.3247 ± 0.07472** | **+0.0114（+0.16%）** |

产物：`.../phase2/models/9b-s0-bf16/{scale.pt,model-qserve-g64.gguf}`。日志：`outputs/qoq_9b_s0_bf16_wiki32x4096_*.log`。

### 5.4 同一历史 dump：骨架改为 BF16（embd / 未覆盖张量不再先落 F16）

`convert_hf_to_gguf.py --outtype bf16` + 历史 `model.pt` + 已 cast 的 bf16 `scale.pt`。50 个骨架张量为 BF16，200 个 `QSERVE_G64`，`qserve.s0_dtype=bf16`。

| 骨架 | s0 | Wiki 32×4096 |
|------|----|----------------|
| F16 | fp16（历史） | **7.3133 ± 0.07452** |
| F16 | bf16（事后 cast） | **7.3247 ± 0.07472** |
| **BF16** | **bf16** | **7.3139 ± 0.07455** |

产物：`.../phase2/models/9b-hist-s0-bf16-basebf16/model-qserve-g64.gguf`。  
结论：权重/骨架从 bf16 起，再叠加历史码字 + bf16 `s0`，PPL 回到历史水平；不必为了保 7.313 把骨架先量化成 F16。

# === REEX_QOQ END ===
