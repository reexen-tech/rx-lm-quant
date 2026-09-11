# vision_quant plan-driven 接口实现与验证记录

- 日期：2026-09-11
- 仓库：`/mnt/data3/runke.zhong/workspace/projects/rx-lm-quant/llama.cpp`
- 基线：`main@8f1d8c4ccffd6cc8706ce56f19f55bcde1370e59`
- 提交分支：`feat/vision-quant-plan`
- 提交身份：`runkezhong <jarvisshangye@gmail.com>`

## 0. 原子提交

功能和使用文档已拆分为：

| Commit | 内容 |
| --- | --- |
| `d6c68dd` | 定义逐 tensor precision plan schema 与独立测试 |
| `a7bb6e4` | breaking cutover：calibration、sidecar、converter、CUDA 与 mtmd runtime |
| `9ae9c25` | plan-role 驱动的 paired ablation 工具与测试 |
| `00606fc` | 中英文使用文档、算法说明和维护接缝 |

本文、对比文档和 JSONL 由最后的 evidence commit 收录。build 目录、`results/`、GGUF、
safetensors 和 runtime logs 不进入 Git。

上述提交已 rebase 到 `origin/main@a39c8e5`。唯一人工冲突位于
`conversion/base.py`：保留 upstream 的 SSM Conv BF16-scale 分支，并将 Vision policy
判断作为后续 `elif`。rebase 后重新通过完整 Python、Ruff、双 build/CTest 和两条 GPU
runtime smoke。

## 1. 最终结论

本轮把 Vision Q64 从四个 Qwen 固定 contract 改为逐 tensor plan。公开接口是：

```text
--vision-quant-mode {w8a8,w8w4a8}
--vision-scale-dtype {fp16,bf16}
--vision-fallback-dtype {f16,bf16,f32}
--vision-quant-pad
```

默认值固定为 block size 64、FP16 scale、W8A8、BF16 fallback、no-padding。
没有 `--vision-compute-dtype`。旧 `--vision-quant-contract`、`--precision-plan`、
`--pad-ffn-down` 和 `--no-pad-ffn-down` 已删除，不保留隐藏兼容入口。

`--vision-quant-pad` 的作用域是架构 adapter 选中的所有视觉 Linear：输入宽度未按
64 对齐时，传 flag 才把权重输入列和对应 MatMul 激活补到下一个 64 倍数；不传时该
tensor 使用 fallback dtype。Conv、Norm、embedding 等非 Linear 不做 Q64 padding。

## 2. 实现边界

### Producer 与 sidecar

- `VisionQuantPolicy` 保存 mode、scale dtype、fallback dtype、padding、算法来源和固定
  block size 64。
- calibration 内部直接使用 `mode` / `pad`，不再保留旧 precision-plan 或
  ffn-down padding 配置。
- PTQ4ViT 会遍历视觉模型的 `nn.Linear`；W8A8 选 Q8，W8W4A8 对
  `mlp_expand` 选 Q4、其余目标 Linear 选 Q8。
- 任意未对齐目标 Linear 都通过同一个 zero-padding helper 处理；moment/Hessian 也补相同
  列数，临时写回 PyTorch 模型评估时裁回 logical K。
- 新 sidecar format 唯一部署格式为 `vision-quant-plan`。manifest 包含
  `vision_policy`、完整 `source_tensor_plan`、logical/stored shape、semantic role、
  storage dtype 和 source-plan digest。
- plan sidecar 不包含 `ffn_down`、4304/4352、固定层数或固定 tensor count 字段。
- loader 拒绝 policy 副本冲突、source-plan coverage 缺失、W8A8 中的 Q4、fallback dtype
  不一致、非法 shape、未对齐量化 tensor 及未授权 padding。

### Converter 与架构 adapter

- sidecar 是完整 policy 的唯一来源；不能再同时传 mode/scale/fallback/pad。
- 无 sidecar 的 RTN 目前只支持 W8A8；W8W4A8 必须提供逐 tensor sidecar。
- `conversion/base.py` 只消费 adapter 决策，记录最终 GGUF tensor 的 role、storage type、
  logical K 和 stored K，不包含 Qwen 名称或固定数量。
- `conversion/qwen3vl.py` 和 `conversion/youtuvl.py` 是当前 converter adapter。
  Qwen adapter 识别 attention、MLP、projector 和 deepstack；YoutuVL 用独立映射证明
  共享 policy/padding 不依赖 Qwen 名称。架构专属名称只存在于 adapter 边界。
- HF source plan 的 333 个 tensor 会在 patch embedding split 后解析为 334 个 GGUF
  tensor；真实 sidecar 导出已验证完整消费。

### GGUF metadata 与 runtime

每个新 GGUF 写入：

```text
reex.vision.quant.schema_version
reex.vision.quant.mode
reex.vision.quant.block_size
reex.vision.quant.scale_dtype
reex.vision.quant.fallback_dtype
reex.vision.quant.pad
reex.vision.quant.weight_quantization
reex.vision.quant.tensor_names[]
reex.vision.quant.tensor_roles[]
reex.vision.quant.tensor_types[]
reex.vision.quant.logical_input_dims[]
reex.vision.quant.stored_input_dims[]
reex.vision.quant.plan_sha256
```

mtmd loader 基于数组内容验证完整 GGUF tensor set、实际 dtype、stored K、fallback dtype、
mode/Q4 一致性、block 对齐和 padding。它不识别 Qwen 名称、27 层或 4304/4352。

校验通过的 Q4/Q8 weight 在对应 `ggml_tensor` 实例上设置
`GGML_TENSOR_FLAG_REEX_VISION_Q64`。CUDA strict dispatch 读取 tensor flag，不再使用
进程级 name registry，因此多个模型不会因 clear/register 互相污染。loader 同时要求实际
标记数等于 plan 的量化 tensor 数；graph 遇到 plan weight 但 flag 丢失会立即终止。

runtime 会检查 digest 的格式并逐字段验证执行相关语义；当前没有复制一份 SHA-256 实现到
mtmd，所以 digest 重算由 Python producer/inspection 工具完成。

## 3. 实际命令

默认 calibration：

```bash
python -m vision_quant.cli calibrate \
  --model /path/to/model \
  --manifest /path/to/calibration.jsonl \
  --output /path/to/new-sidecar \
  --device cuda:0 --dtype bf16
```

BF16-scale padded W8W4A8：

```bash
python -m vision_quant.cli calibrate \
  --model /path/to/model \
  --manifest /path/to/calibration.jsonl \
  --output /path/to/new-sidecar \
  --device cuda:0 --dtype bf16 \
  --vision-quant-mode w8w4a8 \
  --vision-scale-dtype bf16 \
  --vision-fallback-dtype bf16 \
  --vision-quant-pad
```

sidecar 导出不重复 policy：

```bash
python convert_hf_to_gguf.py /path/to/model \
  --mmproj --outtype q8_0_64 \
  --vision-quant-sidecar /path/to/new-sidecar \
  --outfile /path/to/mmproj.gguf
```

无 sidecar 的默认 RTN：

```bash
python convert_hf_to_gguf.py /path/to/model \
  --mmproj --outtype q8_0_64 \
  --vision-quant-mode w8a8 \
  --outfile /path/to/mmproj.gguf
```

## 4. 自动化验证

```bash
python -m pytest -q \
  vision_quant/tests/test_vision_plan.py \
  vision_quant/tests/test_vision_quant.py \
  vision_quant/tests/test_vision_gptq.py \
  vision_quant/tests/test_ablation_tools.py
```

目标 plan/sidecar/converter suite：`82 passed in 19.48s`。

完整 `vision_quant/tests`：`99 passed, 3 warnings in 93.90s`。3 个 warning 来自既有
`test_ptq4vit_core.py` full backward hook 行为。

Ruff 对 producer、sidecar、converter、A/B 工具和上述测试执行，结果：
`All checks passed!`。

两套 build 的 strict dispatch CTest 均通过：

```text
cuda_bf16scale_fa_vision_q64: 1/1 passed
cuda_fp16scale_vision_q64:    1/1 passed
```

## 5. 真实 artifact 与 GPU 证据

所有 smoke 都使用 Qwen3.5-35B-A3B、GPU 0、32x32 gray image、FA off。计数来自
resolved plan 和 trace，不是 runtime 固定常量。

| 场景 | GGUF plan | runtime |
| --- | --- | --- |
| 默认 RTN | 334 tensors；83 Q8 + 251 BF16；0 pad；FP16 scale | marked/strict unique 83；fallback 0；embedding `[2048,1,1]` |
| padded RTN | 334；110 Q8 + 224 BF16；27 pad；BF16 scale | marked/strict unique 110；fallback 0；两次 graph 各 27/27 |
| padded PTQ W8A8 | 334；110 Q8 + 224 BF16；27 pad | marked/strict unique 110；fallback 0；A8 BF16 bits/codes 64/64 |
| padded PTQ W8W4A8 | 334；83 Q8 + 27 Q4 + 224 BF16；27 pad | strict Q8=83、Q4=27、unique=110；fallback 0 |

低预算 PTQ smoke 指标：

| mode | samples / search | cosine | RelL2 | MSE |
| --- | --- | ---: | ---: | ---: |
| W8A8 | 1 / `eq_n=1` | 0.9986383 | 0.0537815 | 0.0000244859 |
| W8W4A8 | 1 / `eq_n=1` | 0.9895890 | 0.1218828 | 0.0001257576 |

这些数字只验证新链路可执行，不是正式质量结论。

关键产物：

| 文件 | SHA256 |
| --- | --- |
| `results/vision_quant_plan_rtn_fp16_default_20260911/mmproj-rtn-w8a8-fp16-default.gguf` | `36ee784d86bdcc952d236bec6125e6954cf1f7bf246df764db4e02a41e2929fd` |
| 同目录 `runtime-gray32-fa-off.log` | `8645c586bbd5272d40108ccb10ccbd8538b2c9460d2ceb4d6129cb9c454dcfe4` |
| `results/vision_quant_plan_ptq_smoke_20260911/sidecar/vision_quant_manifest.json` | `34033ec1e547302335dc714c0101886fc2ea1a642f1c3dac7cc918f777686b65` |
| 同目录 `mmproj-ptq-w8a8-bf16-padded.gguf` | `fcc06dcd47578e46466d3c6d55c6c22cae64c6dad24c06a3de97ac7c9d4e0c78` |
| 同目录 `runtime-gray32-fa-off.log` | `7ae5400dfaa6f7e1bff747d39973c6b455fe0912440bbb9babd765cccff7c0ce` |
| `results/vision_quant_plan_ptq_mixed_smoke_20260911/sidecar/vision_quant_manifest.json` | `5aad5010d66890a180390a5722da50efe9bfb90ccf44255d505f1cde6f70bbc8` |
| 同目录 `mmproj-ptq-w8w4a8-bf16-padded.gguf` | `9cd94008b7fb475230b5d63d8f600d602a12941d420f9adf98dc0f8eba2b171c` |
| 同目录 `runtime-gray32-fa-off.log` | `9c11dd245e4f63ef26e19e604b02bf7fce24f09296a5285b66b198e7464c04d4` |

负例也已真实执行：

- FP16 plan 被 BF16-scale build 拒绝，日志 SHA256
  `8cf3603fb55beab98b6b28f58046f1e45ecfb37427d2a196f5848b0a74f2debe`。
- BF16 plan 被 FP16-scale build 拒绝，日志 SHA256
  `87d720f75b4291301577d4c8e4cbdbfb9c7a4b2e4c5a87442819cb46609b21ef`。
- 旧 `w8a8-bf16-v2` GGUF 被 clean-break loader 拒绝，日志 SHA256
  `97a055c1e80fcb1b7b18a38800c12d74f64ea88fcc8ec2b19174aa1a044ee2d3`。

## 6. 调试中修复的问题

1. mtmd plan loader 初稿引用了不存在的 `n_tensors`；改为读取 GGUF context 的实际数量。
2. 全局 `(name,type)` Q64 registry 有并发模型污染风险；改为 tensor 实例 flag。
3. 首次 flag 实现又在 loader 中做了一次字符串 join，真实 smoke 得到 marked 0/110；改为在
   已验证的 GGUF meta tensor 上直接标记，并在 duplication 时复制。
4. FP16-scale build 的 strict stats 定义仍被 BF16 宏包围；扩展到所有 Q64 build，BF16
   activation bit-sample 继续只在 BF16 build 编译。
5. 新 plan sidecar 仍经过 4304/4352 专用校验；最终连同所有旧部署 sidecar format
   一起删除，只保留 `vision-quant-plan` 和 analysis-only GPTQ Q4。
6. GPTQ Q4 是 analysis-only BF16 format；现在明确拒绝 FP16 scale，避免写出无法保持 fixed
   point 的 artifact。
7. sidecar writer 初版在 plan 校验前写 safetensors；已调整为全部 policy/coverage/shape
   校验通过后再创建输出目录，并增加“不留半成品”回归。

## 7. 当前限制

- calibration producer 当前只加载 Qwen3VL 系列；converter 已有 Qwen3VL 和 YoutuVL
  adapter。其他视觉编码器仍需实现其 Linear 选择和 role adapter。
- GPTQ Q8 可写新 plan；GPTQ Q4 仍是 analysis-only，不可部署。
- 本轮 smoke 使用 1 个 calibration sample，不替代正式多样本校准和下游任务评测。
- 未实现 W4A4、W8A16，也未增加 `--vision-compute-dtype`。
- 本文记录的低预算 artifact 和日志保留在本地 `results/`，不进入 Git。
