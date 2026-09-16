# `llm_quant` 实现与使用说明

## 1. 文档范围

`llm_quant` 是 llama.cpp 侧的权重量化预处理工具集，提供 GPTQ、AWQ 和 SmoothQuant 的模型加载、校准、权重变换和导出入口。

本文档只说明当前代码的稳定实现边界和使用方式，不记录具体模型的实验结果。算法原理和代码细节分别见：

- [GPTQ 算法与实现说明](GPTQ算法与实现说明.md)
- [AWQ 算法与实现说明](AWQ算法与实现说明.md)
- [SmoothQuant 算法与实现说明](SmoothQuant算法与实现说明.md)

## 2. 总体流程

```text
HF checkpoint
  ├─ GPTQ -> packed Q64 sidecar -> convert_hf_to_gguf.py -> Q64 + BF16 fallback GGUF
  ├─ AWQ  -> scale/clip 融合的浮点 HF -> F16 GGUF -> llama-quantize
  └─ SmoothQuant -> 平滑后的浮点 HF -> F16 GGUF -> llama-quantize
```

三种流程的直接产物不同：

| 方法 | 直接产物 | 最终量化步骤 |
|---|---|---|
| GPTQ | HF staging、sidecar manifest 和 layer shards | converter 直接写入 Q64 GGUF |
| AWQ | scale/clip 已融合的浮点 HF | 转 F16 GGUF 后运行 `llama-quantize` |
| SmoothQuant | 等价平滑后的浮点 HF | 转 F16 GGUF 后运行 `llama-quantize` |

GPTQ 的 HF 权重是由量化 blocks 反量化得到的 staging，不是标准 GPTQ HF 发布权重。AWQ 和 SmoothQuant 当前不生成 packed INT4 HF 权重。

### 2.1 F16 baseline 的来源

benchmark 中的 F16 baseline 必须从**原始 HF checkpoint 独立转换**得到，不经过 AWQ 或 SmoothQuant staging：

```bash
python convert_hf_to_gguf.py /path/to/Qwen3.5-9B \
  --outtype f16 \
  --outfile /path/to/Qwen3.5-9B-f16.gguf
```

AWQ 和 SmoothQuant 的 F16 文件是各自预处理后的 staging，只能用于对应方法的后续 `llama-quantize`，不能替代 F16 baseline。GPTQ 的 F16-looking HF staging 同样不能作为 baseline；GPTQ 的真实量化权重在 sidecar 和由 converter 直接写入的 Q64 GGUF 中。

Qwen3.5-9B 已完成 benchmark 的三类 F16 输入为独立产物：

```text
baseline:     /mnt/data3/runke.zhong/research/projects/rx-lm-quant/results/2026-08-10_Qwen3.5-9B_Baseline/Qwen3.5-9B-f16.gguf
AWQ staging:  /mnt/data2/yan.huang.srv/Qwen3.5-9B-AWQ-SQ/gguf/model-awq-f16.gguf
SQ staging:   /mnt/data2/yan.huang.srv/Qwen3.5-9B-AWQ-SQ/gguf/model-smoothquant-f16.gguf
```

对应 SHA256 为：baseline `81e59c2ca3a0f3345d1ebba92af62627b4087bbbfbdf088064280b74b77734e6`、AWQ `edac1cdeaf4f43aaec7a24740aea054145399c213425b7ace6887bf2442494a1`、SmoothQuant `c78ed362f11ae645c2963e5da38497b9813b3281392ddb567258ed0a69d6cfdc`。三者文件内容和 SHA256 不同；报告中的 F16 行只引用第一项。

## 3. 代码结构

```text
llm_quant/
├── adapters/                  # GPTQ/AWQ/exporter 共用模型拓扑适配器
├── targets.py                 # 目标 Linear 和 routed expert 集合校验
├── artifacts.py               # 源模型、配置和产物指纹
├── gptq/                      # Hessian、Q64 格式、layer runner、sidecar
├── awq/                       # activation-aware scale/clip 搜索和融合
├── smoothquant/               # 激活校准、平滑、缓存和实验脚本
├── probe/                     # 激活统计等探测工具
├── tests/                     # GPTQ、AWQ、适配器和目标层测试
└── docs/                      # 理论、实现和使用文档
```

### 3.1 统一适配器

`adapters/registry.py` 中的 `ModelAdapter` 提供模型族、文本塔、decoder layers、tensor 前缀、推荐 dtype、embedding 移动和文本 forward 等稳定契约。

当前 registry 识别：

- `qwen2`
- `qwen3`
- `qwen3_5`
- `qwen3_5_moe`

Qwen3/Qwen3.5 默认推荐 BF16，Qwen2 默认推荐 FP16。Qwen3.5 多模态外壳和 text-only 模型会定位到正确的文本塔。

### 3.2 目标层策略

`targets.py` 是算法无关的目标层白名单。它收集层内 `nn.Linear`，并将实际名称集合与预置 signature 精确比较；缺失或意外层都会报错。Qwen3.5 dense 区分 full-attention 和 linear-attention signature；Qwen3.5 MoE 还校验 shared expert 和 routed expert 集合。

## 4. 环境和校准数据

```bash
cd /path/to/llama.cpp
pip install -r llm_quant/requirements.txt
```

本地校准数据使用 JSONL，每行必须包含 `text` 字段：

```bash
python export_awq_hf.py \
  --model_path /path/to/model \
  --output_dir /path/to/output \
  --calib_data /path/to/calib.jsonl
```

`pileval` 通过环境变量映射到本地 JSONL：

```bash
export GPTQ_PILEVAL_PATH=/path/to/calib.jsonl
export AWQ_PILEVAL_PATH=/path/to/calib.jsonl
export SMOOTHQUANT_PILEVAL_PATH=/path/to/calib.jsonl
```

如果同时配置了无关路径，应在正式运行前清除：

```bash
env -u GPTQ_PILEVAL_PATH -u AWQ_PILEVAL_PATH -u SMOOTHQUANT_PILEVAL_PATH python ...
```

对比不同算法时，应固定模型、校准文件、样本数、序列长度、dtype、转换器和量化器构建版本。

## 5. GPTQ 使用方法

查看完整参数：

```bash
python export_gptq_hf.py --help
```

基本导出：

```bash
python export_gptq_hf.py \
  --model_path /path/to/model \
  --output_dir /path/to/gptq-hf \
  --device cuda \
  --bits 8 \
  --format Q8_0_64 \
  --scale-dtype bf16 \
  --expert-hessian-weighting route_squared
```

支持的 exporter 格式为 `Q4_0_64`、`Q4_1_64` 和 `Q8_0_64`。`--resume` 用于复用兼容的已完成 sidecar shard；`--max_layers N` 只处理前 N 层，适合 pilot，不代表完整模型结果。

转换并验证：

```bash
python convert_hf_to_gguf.py /path/to/gptq-hf \
  --outtype bf16 \
  --reex-outtype-all \
  --no-mtp \
  --outfile /path/to/model-gptq-Q8_0_64-bf16.gguf
python validate_gptq_gguf.py \
  --sidecar /path/to/gptq-hf/gptq_q8_0_64.pt \
  --gguf /path/to/model-gptq-Q8_0_64-bf16.gguf
```

该组合将 sidecar 命中的 tensor 原样写为 `Q8_0_64`，其余 tensor 全部写为
BF16；GGUF file type metadata 仍为 `MOSTLY_Q8_0_64`。`--scale-dtype bf16`
只控制 Q64 block 内的 scale，`--outtype bf16 --reex-outtype-all` 才控制所有
未量化 tensor。省略 `--reex-outtype-all` 时，norm、router、SSM、bias 等仍会被
converter 强制为 F32；`--outtype auto` 在 GPTQ 路径中仍使用 legacy F16 fallback。
该 override 不保留源 dtype；原本为 F32 的未量化 tensor 也会转为 BF16。

`--no-mtp` 表示只导出主模型，不包含辅助的 MTP speculative draft；它不控制量化。
当前 GPTQ sidecar 不覆盖 Qwen3.5-35B-A3B 的额外 MTP 层，省略该参数时 MTP tensor
会作为 BF16 fallback 一并写入。需要 MTP 时应通过单独的 `--mtp` 转换导出 draft。

GPTQ GGUF 已经包含目标 Q64 packed 权重，不能再运行 `llama-quantize`。完整 dtype
语义和 legacy F16 命令见 [GPTQ 算法与实现说明](GPTQ算法与实现说明.md#81-路径-asidecar-直写推荐)。

## 6. AWQ 使用方法

查看完整参数：

```bash
python export_awq_hf.py --help
```

基本导出：

```bash
python export_awq_hf.py \
  --model_path /path/to/model \
  --output_dir /path/to/awq-hf \
  --dtype auto \
  --w_bit 4 \
  --q_group_size 64 \
  --no_zero_point \
  --n_samples 128 \
  --seqlen 512 \
  --calib_data /path/to/calib.jsonl
```

`--save_awq_cache` 只保存 scale/clip 搜索结果，不是部署权重。导出的 HF 仍是浮点模型：

```bash
python convert_hf_to_gguf.py /path/to/awq-hf \
  --outtype f16 --outfile /path/to/model-awq-f16.gguf
./build_cuda_q64_noreex/bin/llama-quantize \
  --token-embedding-type f16 --output-tensor-type f16 \
  --leave-output-tensor /path/to/model-awq-f16.gguf \
  /path/to/model-awq-Q4_0_64.gguf Q4_0_64
```

## 7. SmoothQuant 使用方法

查看完整参数：

```bash
python llm_quant/smoothquant/scripts/export_smoothquant_hf.py --help
```

基本导出：

```bash
python llm_quant/smoothquant/scripts/export_smoothquant_hf.py \
  --model_path /path/to/model \
  --output_dir /path/to/smoothquant-hf \
  --alpha 0.85 \
  --n_samples 512 \
  --seqlen 512 \
  --calib_data /path/to/calib.jsonl \
  --act_scales_cache /path/to/act_scales.pt
```

校准模式为 `fixed`、`smoke` 或 `formal`。`--reuse_act_scales` 只复用匹配且完整的 cache；`--resume_act_scales` 可从匹配的 partial cache 继续。不同 alpha 可以复用同一份匹配的激活统计，但每个 alpha 都应从原始模型重新加载。

输出转换和量化：

```bash
python convert_hf_to_gguf.py /path/to/smoothquant-hf \
  --outtype f16 --outfile /path/to/model-smooth-f16.gguf
./build_cuda_q64_noreex/bin/llama-quantize \
  --token-embedding-type f16 --output-tensor-type f16 \
  --leave-output-tensor /path/to/model-smooth-f16.gguf \
  /path/to/model-smooth-Q4_K_64.gguf Q4_K_64
```

## 8. 常见错误

| 现象 | 处理 |
|---|---|
| `pileval` 读取到错误文件 | 清除对应 `*_PILEVAL_PATH`，或直接传 JSONL 路径 |
| GPTQ 转换后再次运行 `llama-quantize` | 删除二次量化步骤，从 sidecar 重新转换 |
| 将 AWQ/SmoothQuant HF 当作最终量化模型 | 先转 F16 GGUF，再运行 `llama-quantize` |
| GPTQ 输出目录同时有 Q4 和 Q8 manifest | 使用独立输出目录 |
| SmoothQuant cache 不匹配 | 检查模型、校准文件、样本/序列参数和 calibration policy |
| 用 partial cache 做普通复用 | 使用 `--resume_act_scales`，或重新生成完整 cache |
