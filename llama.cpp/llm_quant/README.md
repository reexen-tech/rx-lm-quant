# llm_quant

`llm_quant` 是 llama.cpp 侧的权重量化预处理工具集，包含 GPTQ、AWQ 和 SmoothQuant 的校准、权重变换及导出流程。

本文档是项目入口，说明支持范围、产物语义和使用流程。算法原理、实现细节和完整使用方法见 [`docs/`](docs/)。实验记录和评测结果不在 README 中维护。

现代 GLM-ASR-Nano 的两份 BF16 GGUF 离线导出、结构验证及显式音频 Q8_0_64/Q4_0_64 工程入口见
[`glmasr_nano/README.md`](glmasr_nano/README.md)；它不表示原生音频推理或完整 ASR 已通过。
完整变长音频的 HF BF16 prefix、原始 F32 目标分布与同历史 KL/Top-1 入口见
[`glmasr_nano/audio_logits/README.md`](glmasr_nano/audio_logits/README.md)，普通转写与分布统计分别保存。

冻结通用文本、原生 HF BF16 decoder 参考与原始 F32 全词表 KL/Top-1 比较见
[`logits_precision/README.md`](logits_precision/README.md)；独立 native 工具使用默认 OFF
的 `REEX_TEXT_LOGITS` target，不改变原 perplexity 的近似参考格式，也不执行音频或 ASR holdout。

## 1. 能力范围

| 方法 | 作用 | 直接产物 | 后续步骤 |
|---|---|---|---|
| GPTQ | Hessian 感知的权重量化 | HF staging + Q64 sidecar | 转换器直接写入 Q64 GGUF |
| AWQ | 搜索并融合 activation-aware scale/clip | AWQ-scaled 浮点 HF | 转 F16 GGUF，再运行 `llama-quantize` |
| SmoothQuant | 校准激活并执行等价平滑（Step 1） | 平滑后的浮点 HF | 转 F16 GGUF，再运行 `llama-quantize` |
| SpinQuant | R1(+R2，可选 R4) 正交旋转预处理 | 旋转后的浮点 HF（可接 GPTQ 出 sidecar） | 转 F16 GGUF 再 `llama-quantize`，或接 GPTQ |

最重要的产物区别：

- GPTQ 的真实量化结果是 sidecar/GGUF 中的 packed 权重；导出的 HF 权重只是 dequantized staging，不能当作标准 GPTQ HF 模型发布。
- AWQ 和 SmoothQuant 当前都不输出最终 INT4 packed HF 权重。它们输出的是后续 `llama-quantize` 的浮点输入模型。
- GPTQ GGUF 已经是目标 Q64 格式，**不能再次执行 `llama-quantize`**，否则会发生二次 basic-quantization 量化。

F16 baseline provenance：benchmark 的 F16 基线直接由原始 HF checkpoint 转换得到，不能由 AWQ/SmoothQuant 的 HF staging 再转换。AWQ/SmoothQuant staging 只属于各自实验链路；GPTQ HF 也只是 sidecar 桥接用的反量化 staging。完整命令和 Qwen3.5-9B 的实际产物路径见 [`docs/llm_quant实现与使用说明.md`](docs/llm_quant实现与使用说明.md#21-f16-baseline-的来源)。

## 2. 目录结构

```text
llama.cpp/
├── export_gptq_hf.py                  # GPTQ CLI
├── export_awq_hf.py                   # AWQ CLI
├── export_spinquant_hf.py             # SpinQuant R1/R2/R4（可选 GPTQ）
├── llm_quant/
│   ├── adapters/                      # GPTQ/AWQ/exporter 共用模型拓扑适配器
│   ├── targets.py                     # 目标 Linear 和 routed expert 选择策略
│   ├── gptq/                          # Hessian、Q64 格式、sidecar 和 GGUF 接入
│   ├── awq/                           # scale/clip 搜索和 AWQ 浮点导出
│   ├── smoothquant/                   # 激活校准、平滑变换和导出编排
│   ├── spinquant/                     # R1/R2/R4 旋转预处理
│   └── qoq/                           # QoQ 离线 packer（DeepCompressor dump → QSERVE_G64）
└── docs/                              # 实现、算法理论和使用说明
```

统一适配器只负责稳定的模型结构契约：模型族、文本塔、层列表、tensor 前缀、推荐 dtype 和 Transformers AutoModel 类。三种算法的数值策略仍由各自目录负责。

当前适配器识别：`qwen2`、`qwen3`、`qwen3_5`（Qwen3.5-9B dense）和 `qwen3_5_moe`（Qwen3.5-35B-A3B）。Qwen3/Qwen3.5 使用 BF16；Qwen2 默认使用 FP16。Qwen3.5 多模态外壳和 text-only 配置会被分派到正确的文本塔。

### 当前支持矩阵

| 模型族 | GPTQ | AWQ | SmoothQuant | SpinQuant | 备注 |
|---|---:|---:|---:|---:|---|
| Qwen2 | ✓ | ✓ | ✓ | ✓ | Qwen2 默认 FP16 |
| Qwen3 | ✓ | ✓ | ✓ | ✓ | 默认 BF16 |
| Qwen3.5 dense | ✓ | ✓ | ✓ | ✓ | 支持 text-only 和多模态文本塔定位 |
| Qwen3.5 MoE | ✓ | ✓ | ✓ | ✓ | 需要遵守 routed-expert、文本塔和 coverage 约束 |

上表表示代码中存在对应的适配和导出路径，不代表所有模型尺寸、Transformers 版本或运行设备都经过端到端验证。新增模型或遇到结构差异时，请先阅读 `docs/llm_quant实现与使用说明.md` 和对应的算法说明文档。

## 3. 环境与校准数据

```bash
cd /path/to/llama.cpp
pip install -r llm_quant/requirements.txt
```

`pileval` 可以通过环境变量指向本地 JSONL（每行必须有 `text` 字段）：

```bash
export AWQ_PILEVAL_PATH=/path/to/pileval.jsonl
export GPTQ_PILEVAL_PATH=/path/to/pileval.jsonl
export SMOOTHQUANT_PILEVAL_PATH=/path/to/pileval.jsonl
```

也可以直接传 JSONL 路径，例如 `--calib_data /path/to/calib.jsonl`。运行前检查变量，避免把无关文件误当成校准集；历史环境曾将这些变量指向 `compile_commands.json`，正式运行时应显式清除：

```bash
env -u GPTQ_PILEVAL_PATH -u AWQ_PILEVAL_PATH -u SMOOTHQUANT_PILEVAL_PATH \
  python ...
```

校准参数必须在三组实验中保持一致，至少记录：模型路径、校准文件 SHA256、样本数、序列长度、GPU、代码 commit、开始/结束时间和输出文件 SHA256。

## 4. GPTQ：校准后直接生成 Q64 GGUF

### 4.1 当前实现

GPTQ 是逐层、逐 Linear 的 Hessian 感知权重量化。当前固定策略为：

- `Q4_0_64`（W4A8）或 `Q8_0_64`（W8A8）；group size 为 64；
- Pileval 128 samples × 512 tokens；damping 1%；lazy block 128；
- Qwen3.5 routed expert 默认使用 `route_squared` Hessian weighting；
- 当前不支持 G32、act-order、static-groups、true-sequential；
- 目标层由 `llm_quant/targets.py` 显式校验，未识别层不会静默量化。

### 4.2 使用示例

```bash
PROJECT=/path/to/llama.cpp
MODEL=/path/to/Qwen3.5-35B-A3B
OUT=/path/to/results/qwen35-35b-gptq-q8-0-64/hf
GGUF=/path/to/results/qwen35-35b-gptq-q8-0-64/model-gptq-Q8_0_64-bf16.gguf

cd "$PROJECT"

CUDA_VISIBLE_DEVICES=0 python export_gptq_hf.py \
    --model_path "$MODEL" \
    --output_dir "$OUT" \
    --device cuda \
    --bits 8 \
    --format Q8_0_64 \
    --scale-dtype bf16 \
    --expert-hessian-weighting route_squared
```

长任务可以加 `--resume`；`--max_layers N` 适合小规模 pilot，不代表完整模型结果。

### 4.3 输出和转换

导出目录通常包含：

```text
hf/
├── model.safetensors                 # dequantized staging，仅作桥接/检查
├── config.json、tokenizer.*           # 配置和 tokenizer
├── gptq_q8_0_64.pt                    # sidecar v3 manifest
├── gptq_q8_0_64.layerNNN.pt           # 按层 packed shard（由 manifest 引用）
└── gptq_export_meta.json              # 配置、层统计、fixed-point 统计
```

转换器会自动发现目录内唯一的 sidecar，并直接把原始 packed bytes 写入 GGUF：

```bash
python convert_hf_to_gguf.py "$OUT" \
  --outtype bf16 \
  --reex-outtype-all \
  --no-mtp \
  --outfile "$GGUF"

python validate_gptq_gguf.py \
  --sidecar "$OUT/gptq_q8_0_64.pt" \
  --gguf "$GGUF"
```

Qwen4Exp 在 HF 中将 indexer Q/K 存为一个 `index_qk_proj.weight`。GPTQ 固定对
这个融合投影量化为 `Q8_0_64`，与主体权重选择 Q4 或 Q8 无关；sidecar
按模型配置中的 Q/K 输出行数拆成两个 packed 条目，转换器写出独立的
`blk.N.indexer.q_proj.weight` 和 `blk.N.indexer.k_proj.weight`。HF 暂存权重是
拆分条目恢复后的反量化值。`gptq_export_meta.json`、sidecar manifest 和 GGUF
键 `qwen4exp.indexer_qk_mode` 和 `qwen4exp.indexer_qk_format` 分别记录 `gptq`
和 `Q8_0_64`；缺少模式标记的旧 Qwen4Exp sidecar 会被转换器拒绝。

通过 `quantize_spinquant_gptq.sh` 运行时，Qwen4Exp 的 GPTQ HF 目录和 GGUF
文件名固定带 `-indexer-q8-gptq`，不会复用旧的 BF16 Indexer 产物。

这是 Qwen3.5-35B-A3B 当前推荐的 `Q8_0_64 + BF16` 组合：sidecar 命中的
GPTQ tensor 保持逐字节一致的 `Q8_0_64` packed blocks；embedding、lm_head、norm、
router、SSM、bias 等所有未由 sidecar 量化的 tensor 写为 BF16；GGUF file type
metadata 仍为 `MOSTLY_Q8_0_64`。

`--scale-dtype bf16` 和 `--outtype bf16` 控制不同对象：前者控制 Q64 block 内的
16 位 scale，后者控制 sidecar 未命中 tensor 的 fallback dtype。仅指定
`--outtype bf16` 不会跳过 converter 的强制 F32 规则；要让所有非 GPTQ tensor
都成为 BF16，必须同时指定 `--reex-outtype-all`。`--outtype auto` 暂时保留
GPTQ legacy F16 fallback，避免默认行为变化。

`--reex-outtype-all` 表示所有非 GPTQ tensor 都服从 `--outtype`，不是保留源
checkpoint dtype；因此源模型中原本为 F32 的 SSM 参数也会转换为 BF16。

`--no-mtp` 只控制是否包含辅助的 MTP/NextN speculative draft，不控制量化类型。
Qwen3.5-35B-A3B checkpoint 含 1 个 MTP 层，而当前 GPTQ sidecar 只覆盖 40 层
主模型；省略该参数会把额外 MTP tensor 一并写入 GGUF，并在上述组合中保存为
BF16。普通推理和 PPL 评测推荐使用 `--no-mtp`，需要 speculative decoding 时再用
`--mtp` 单独导出 draft GGUF。

当前工作区使用支持 BF16 Q64 scale 的
`build_cuda_scale_bf16/bin/llama-perplexity` 加载和评测该组合。leftover BF16 的
C1 runtime（norm/SSM `ggml_cast` 到 F32 再算）与 cmake 选项见
[GPTQ 算法与实现说明 §8.3](docs/GPTQ算法与实现说明.md#83-编译与-leftover-c1)
和 [REEX_Q64_USAGE.md](../docs/reex/REEX_Q64_USAGE.md)；不要把
`GGML_REEX_BF16_PIPELINE` 当成 leftover `--outtype bf16` 的编译条件。

当前 converter 版本不接受 `--sidecar` 参数；只要 HF 输出目录中存在唯一 sidecar
manifest 即可自动接入。`validate_gptq_gguf.py` 的 `--sidecar` 应指向 manifest
（例如 `gptq_q8_0_64.pt`），不要指向某个 `*.layerNNN.pt` 分片。同目录同时存在
Q4 和 Q8 manifest 会报错，两个格式必须使用独立的 HF 输出目录。

### 4.4 HF staging 的定位

GPTQ 的量化 codes/scales 和补偿结果保存在 sidecar。HF 中的权重是由这些 blocks 反量化得到的 BF16 staging，主要用于：

1. 提供 `config.json`、tokenizer 和未量化张量；
2. 让 `convert_hf_to_gguf.py` 有一个标准 HF 输入；
3. 调试检查数值。



## 5. AWQ：搜索 scale/clip，再交给 llama.cpp 量化

### 5.1 当前实现

AWQ 代码来自 `llm-awq` 的 scale/clip 搜索逻辑，已通过统一适配器接入 Qwen2/Qwen3/Qwen3.5 dense 和 Qwen3.5 MoE 的层定位。Qwen3.5 默认加载 BF16；可用 `--dtype float16` 或 `--dtype bfloat16` 覆盖。

当前 `real_quantize_*` 不实现 INT4 pack，因此 AWQ exporter **只输出融合了 scale+clip 的浮点 HF**，不输出 AWQ packed `.pt`。

### 5.2 使用示例

对于后续目标为对称 `Q4_0_64` 的实验，建议使用 `--no_zero_point` 保持配置语义一致：

```bash
MODEL=/path/to/Qwen3.5-9B
OUT=/path/to/results/qwen35-9b-awq-q4-0-64/awq-hf

CUDA_VISIBLE_DEVICES=0 \
  python export_awq_hf.py \
    --model_path "$MODEL" \
    --output_dir "$OUT" \
    --dtype auto \
    --w_bit 4 \
    --q_group_size 64 \
    --no_zero_point \
    --n_samples 128 \
    --seqlen 512 \
    --calib_data pileval \
    --save_awq_cache "$OUT/../awq-search.pt"
```

`--save_awq_cache` 是可选调试/复用文件，不是部署权重。`AWQ_CALIB_BATCH_SIZE` 可用于控制显存；长序列默认使用更小的 micro-batch。

### 5.3 转换和最终量化

```bash
python convert_hf_to_gguf.py "$OUT" \
  --outtype f16 \
  --outfile /path/to/model-awq-f16.gguf

./build_cuda_q64_noreex/bin/llama-quantize \
  --token-embedding-type f16 \
  --output-tensor-type f16 \
  --leave-output-tensor \
  /path/to/model-awq-f16.gguf \
  /path/to/model-awq-Q4_0_64.gguf Q4_0_64
```

## 6. SpinQuant：R1+R2(+可选 R4) 旋转预处理，再（可选）GPTQ

`llm_quant/spinquant` 实现 **残差流 R1**、**头内 V/O R2** 和可选的 **FFN 中间 R4** 预处理，量化阶段复用 `llm_quant.gptq`。

对 Qwen3.5-35B-A3B，R1 处理全层残差边界，R2 仅处理 full-attention 的 `v_proj`/`o_proj`，linear-attention 路径跳过 R2；R4 默认关闭，涉及 online Hadamard hooks。HF/GGUF 导出不会携带 hooks；没有对应 runtime 支持时不要传入 `--apply_r4`。Qwen3.5 full-attention 的 gate 使 R2 不再严格数学等价。

Qwen4Exp 的超连接含逐通道 sigmoid 门控，PLE 含 SiLU。稠密 Hadamard/Cayley R1 无法仅靠修改现有权重穿过门控；带负号的置换也无法穿过 PLE 的 SiLU。因此 Qwen4Exp 默认使用不翻转符号的通道置换 R1；传入带负号或稠密的 `--r1_path` 会报错，`--learn_r1` 当前也不适用。该旋转同时重排超连接的投影、归一化、PLE 和 indexer 的输入投影；indexer Q/K 在后续 GPTQ 中固定使用 Q8_0_64。Qwen4Exp 默认关闭 R2，R4 也必须关闭，因为导出的 HF/GGUF 不保存它们所需的在线变换。旧版带负号 R1 生成的 SpinQuant HF、GPTQ 和 GGUF 不能复用，必须重新生成。

```bash
python export_spinquant_hf.py \
  --model_path /path/to/Qwen3.8-Flash-Next \
  --output_dir /path/to/qwen4exp-spinquant-rot \
  --rotate_only --save_r1_path /path/to/qwen4exp-R1.pt
```

```bash
python export_spinquant_hf.py \
  --model_path /path/to/Qwen3.5-35B-A3B \
  --output_dir /path/to/qwen35-spinquant-rot \
  --rotate_only --save_r1_path /path/to/R1.pt --save_r2_path /path/to/R2.pt

# R1+R2 + GPTQ
python export_spinquant_hf.py ... --bits 4 --expert-hessian-weighting route_squared --resume
```

单元测试：`python -m pytest llm_quant/tests/test_spinquant_rotate.py -q`

AWQ 和 SmoothQuant 的详细实现边界、算法说明和使用方法见下方文档导航。


## 7. SmoothQuant：先做等价平滑，再量化

### 7.1 当前实现和限制

SmoothQuant 只实现 Step 1：收集激活统计，把激活 outlier 通过等价变换迁移到 RMSNorm/Linear 权重。Step 2 直接复用 `llama-quantize`。

Dense Llama/Qwen2/Qwen3 层按 `input_layernorm -> q/k/v` 和 `post_attention_layernorm -> gate/up` 分组。Qwen3.5 dense 和 MoE 路径有专门的文本塔、router/expert 统计及 coverage policy；具体适配状态见详细说明文档。

### 7.2 Dense 模型导出

```bash
MODEL=/path/to/Qwen2.5-7B-Instruct
OUT=/path/to/results/qwen2.5-sq-q4-k-64/smoothquant-hf

python llm_quant/smoothquant/scripts/export_smoothquant_hf.py \
  --model_path "$MODEL" \
  --output_dir "$OUT" \
  --alpha 0.85 \
  --n_samples 512 \
  --seqlen 512 \
  --calib_data /path/to/calib.jsonl \
  --act_scales_cache "$OUT/../act_scales.pt"
```

输出是普通 FP16/BF16 HF checkpoint：权重经过 SmoothQuant 变换，但尚未量化。`alpha` 不写入激活缓存指纹，因此可以在同一校准缓存上扫描不同 alpha（每次必须重新加载原始模型）。

### 7.3 转换和量化

```bash
python convert_hf_to_gguf.py "$OUT" \
  --outtype f16 \
  --outfile /path/to/model-smooth-f16.gguf

./build_cuda_q64_noreex/bin/llama-quantize \
  --token-embedding-type f16 \
  --output-tensor-type f16 \
  --leave-output-tensor \
  /path/to/model-smooth-f16.gguf \
  /path/to/model-smooth-Q4_K_64.gguf Q4_K_64
```


### 7.4 量化格式注意

SmoothQuant 的收益依赖最终格式，不能跨 Q64 类型直接外推；alpha 应按模型和目标格式单独验证。




## 8. 常见错误

| 现象 | 原因/处理 |
|---|---|
| `pileval` 读取到 `compile_commands.json` | 清除 `*_PILEVAL_PATH`，或直接传 `.jsonl` |
| GPTQ 转换后又运行 `llama-quantize` | 会二次量化，直接删除该步骤并重新从 sidecar 转换 |
| AWQ/SmoothQuant HF 被误认为最终量化模型 | 它们只是浮点预处理结果，必须继续转 F16 GGUF 并量化 |
| 同一 GPTQ 目录有 Q4 和 Q8 manifest | converter 无法判定格式，分开输出目录 |
| Qwen3.5-35B-A3B SmoothQuant coverage 不完整 | 查看导出元数据中的 coverage 统计，并按策略处理缺失 pair |
| alpha 扫描结果不可复现 | 每个 alpha 从原始 checkpoint 重载；只复用匹配的 act_scales cache |

## 9. 推荐工作流

1. 先用同一校准集生成 F16 baseline，并记录 provenance。
2. GPTQ 直接生成 sidecar，转换并校验最终 Q64 GGUF。
3. AWQ 生成 AWQ-scaled BF16 HF，转换 F16 GGUF 后调用 `llama-quantize`。
4. SpinQuant 先做 R1(+R2) 旋转预处理：`--rotate_only` 转 F16 GGUF 再 `llama-quantize`，或直接 `--bits 4` 接 GPTQ 出 sidecar。R4 需 runtime 支持，默认关闭。
5. SmoothQuant 生成平滑浮点 HF，转换 F16 GGUF 后调用 `llama-quantize`；alpha 应按模型和目标格式单独验证。
6. 用统一 benchmark 口径比较质量、大小、显存和吞吐，并保存命令、时间、日志和哈希。

## 10. 文档导航

完整的实现说明、算法理论和使用方法统一放在 [`docs/`](docs/)：

- [实现与使用说明](docs/llm_quant实现与使用说明.md)
- [GPTQ 算法与实现说明](docs/GPTQ算法与实现说明.md)
- [AWQ 算法与实现说明](docs/AWQ算法与实现说明.md)
- [SmoothQuant 算法与实现说明](docs/SmoothQuant算法与实现说明.md)

<!-- === REEX_QOQ BEGIN: QoQ offline packer, isolated from upstream converter/tools === -->

## 11. QoQ：DeepCompressor dump → QSERVE_G64

与 GPTQ/AWQ/SmoothQuant/SpinQuant 并列，代码在 [`qoq/`](qoq/README.md)。不修改上游 `convert_hf_to_gguf.py` 或 `tools/`。完整 QoQ 在 DeepCompressor 中完成；本目录只把 `model.pt` / `scale.pt` 编码一次为 `QSERVE_G64`。

```bash
cd /path/to/llama.cpp
PYTHONPATH=gguf-py python llm_quant/qoq/scripts/qserve_pack_from_dc.py \
  --f16-gguf /path/to/model-f16.gguf \
  --dc-state /path/to/model.pt \
  --dc-scale /path/to/scale.pt \
  --output /path/to/model-qserve-g64.gguf

python3 llm_quant/qoq/test/test_qserve_quant.py
python3 llm_quant/qoq/test/test_qserve_native_packer.py
```

Qwen3.5-9B 同一 DC dump：整理后 packer 与历史 GGUF bit-exact；Wiki 32×4096 PPL 7.3133 与历史逐 chunk 一致。细节见 [`qoq/README.md`](qoq/README.md) 第 5 节。在线 ggml 接线与 Sage/上游大 diff 混在已跟踪文件中，不在本次提交。

<!-- === REEX_QOQ END === -->
