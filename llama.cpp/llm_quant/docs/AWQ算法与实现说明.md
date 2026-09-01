# AWQ 算法与实现说明

## 1. 实现边界

当前 AWQ 实现负责 activation-aware scale/clip 搜索和浮点权重融合，不负责最终 INT4 packed 权重生成。它使用伪量化评估候选 scale/clip 对模块输出的影响，最终导出的是可继续转换的浮点 HF checkpoint。

```text
HF model
  -> capture calibration activations
  -> search scale
  -> apply scale
  -> search clip
  -> apply clip
  -> save AWQ-scaled float HF
  -> convert_hf_to_gguf.py
  -> llama-quantize
```

`awq/quantizer.py` 中的 `real_quantize_model_weight()` 当前明确未实现 INT4 packing。

## 2. AWQ 基本原理

AWQ 根据校准数据中的激活幅度识别对输出更敏感的权重通道，通过等价缩放降低激活 outlier 对后续权重量化的影响。候选变换必须保持浮点模型的计算关系等价：前置归一化或线性模块的输出缩放与后续 Linear 权重缩放相互抵消。

本实现用伪量化模拟目标权重格式，使用模块输出误差选择候选参数，而不是在 AWQ 阶段直接写入 packed INT4。

## 3. 代码调用链

```text
export_awq_hf.py
  -> AutoConfig.from_pretrained()
  -> resolve_model_adapter()
  -> load tokenizer/model
  -> awq.pre_quant.run_awq()
      -> get_blocks()
      -> get_calib_dataset()
      -> capture embedding outputs
      -> for each decoder layer:
          -> capture Linear inputs
          -> capture MoE expert batches when present
          -> auto_scale_block()
          -> apply_scale()
          -> auto_clip_block()
          -> apply_clip()
  -> save float HF and awq_export_meta.json
```

关键文件：

| 文件 | 职责 |
|---|---|
| `awq/pre_quant.py` | 校准、逐层 forward 和整体编排 |
| `awq/auto_scale.py` | scale 候选搜索和等价融合 |
| `awq/auto_clip.py` | group clipping 候选搜索和融合 |
| `awq/quantizer.py` | grouped pseudo quantization |
| `awq/scaled_act.py` | 部分旧模型的激活缩放包装 |
| `awq/utils/calib_data.py` | 校准数据读取和 token block 构造 |
| `awq/utils/calib_batching.py` | micro-batch、参数迁移和序列子采样 |
| `awq/utils/moe_calib.py` | routed expert 输入、路由和 coverage 工具 |
| `awq/utils/module.py` | 模块路径查找、替换和全局名称 |

## 4. Scale 搜索

`auto_scale_block()` 对候选 ratio 执行以下过程：

1. 根据 Linear 输入激活计算统计量；
2. 由 activation statistic 构造候选 scale；
3. 将 scale 融合到前置 norm/Linear 和目标权重；
4. 对目标权重执行 grouped pseudo quantization；
5. 运行模块或 block，比较原始输出和伪量化输出误差；
6. 选择误差最小的候选；
7. 由 `apply_scale()` 将结果写回模型。

搜索只用于选择浮点变换参数。权重在 AWQ exporter 输出时仍然是浮点张量。

## 5. Clip 搜索

`auto_clip_block()` 对目标 Linear 按量化 group 搜索裁剪阈值：

1. 将权重和校准输入整理为 group 维度；
2. 生成候选 clipping ratio；
3. 裁剪权重并执行伪量化；
4. 比较输出误差；
5. 选择每层或每个 expert 的阈值；
6. 由 `apply_clip()` 原地裁剪权重。

部分 attention 投影会根据结构规则跳过 clipping；Qwen3.5 MoE 的 gate/up/down expert 使用专门的输入和权重形状处理。

## 6. 伪量化

`pseudo_quantize_tensor()` 支持：

- 任意 bit 数；
- symmetric 或 asymmetric quantization；
- zero point；
- grouped quantization；
- 返回 scale 和 zero point。

伪量化的结果只用于搜索误差，不能当作物理 packed 权重。AWQ 的 scale 和 clip 在搜索结束后融合到浮点模型，再交给 llama.cpp 的 converter 和 quantizer。

## 7. Qwen3.5 MoE 路径

对 Qwen3.5 MoE，逐层校准除了普通 Linear 输入外，还会捕获 routed expert batch。`moe_calib.py` 提供：

- routed expert 识别；
- expert 输入捕获和合并；
- 路由加权激活统计；
- expert hidden/down 输入选择；
- coverage 统计。

expert 权重是三维参数或 expert 容器，不能完全复用 dense Linear 的输入路径。scale 和 clip 搜索会根据 expert 的 gate/up/down 结构选择对应输入和形状。

## 8. 使用方法

查看参数：

```bash
python export_awq_hf.py --help
```

基本命令：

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
  --calib_data /path/to/calib.jsonl \
  --save_awq_cache /path/to/awq-search.pt
```

输出目录包含浮点 HF 权重、配置、tokenizer 和 `awq_export_meta.json`。可选 `.pt` cache 保存 scale/clip 搜索结果，不能单独用于推理。

后续步骤：

```bash
python convert_hf_to_gguf.py /path/to/awq-hf \
  --outtype f16 --outfile /path/to/model-awq-f16.gguf
./build_cuda_q64_noreex/bin/llama-quantize \
  --token-embedding-type f16 --output-tensor-type f16 \
  --leave-output-tensor /path/to/model-awq-f16.gguf \
  /path/to/model-awq-Q4_0_64.gguf Q4_0_64
```

## 9. 当前限制

- 不生成 AWQ 原生 WQLinear 或 packed INT4 权重；
- AWQ search 依赖校准数据和目标模型结构；
- MoE 路由输入依赖当前 Transformers forward 输出结构；
- 完整模型的 scale/clip 搜索、MoE coverage 和 converter 端到端行为应通过对应测试和实际运行验证。
