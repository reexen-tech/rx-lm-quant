# 原始 F32 文本 logits 工具

独立 target `llama-text-logits` 由默认 OFF 的 `REEX_TEXT_LOGITS` 构建，复用既有
decoder 与批处理 API，不修改共享运行时、采样器或旧 perplexity 格式。

```bash
cmake -S /path/to/llama.cpp -B /workspace/build -DREEX_TEXT_LOGITS=ON
cmake --build /workspace/build --target llama-text-logits

/workspace/build/bin/llama-text-logits --self-test
/workspace/build/bin/llama-text-logits --validate-input \
  --input-manifest /datasets/text-input.json --input-sha256 INPUT_SHA256
```

模型前校验完整 JSON、重复键、模式、32×4096 实际长度、BOS 前后 IDs、连续评分位置、
next-token 目标及逐块 ID/评分摘要。正式模式为 `formal_text32`，每块评分位置为
2048 至 4094，共 65504 个有效位置；数据不足明确拒绝，不自动缩小块数或补齐。
`protocol_test` 仅用于明确命名的合成协议自检，不作为正式测量。

```bash
LLAMA_REEX_SAGE_A8W8=0 LLAMA_REEX_A16W4G64=0 \
/workspace/build/bin/llama-text-logits \
  --model /models/text-bf16.gguf --model-sha256 MODEL_SHA256 \
  --input-manifest /datasets/text-input.json --input-sha256 INPUT_SHA256 \
  --profile-id bulk-structure-v1 --output-dir /workspace/logits-new --gpu-layers 99
```

输入 schema 为 `reex.text-logits.input.v1`。`comparison_profile` 冻结 bulk、context、
batch/ubatch、线程、KV、FA、Sage、LUT、BF16 pipeline；当前入口明确要求 FA/Sage 关闭，
LUT/pipeline 声明须与本 target 构建一致。模型及输入预期 SHA 必需，输出目录必须全新。
词表摘要来自实际模型按 token ID 顺序的完整 token 字符串数组，采用 UTF-8 紧凑 JSON 的
SHA256，算法名 `sha256-json-utf8-token-id-order-v1`；载入后的词表和 BOS 元数据必须匹配。

每块清空 KV、位置从 0 开始，一次提交完整 teacher-forced bulk，要求全上下文 logits，
仅将冻结评分位置写成 little-endian 原始 F32 `[2047,vocabulary]` 文件。不经过概率量化、
sampler、低概率过滤、F16/BF16 压缩或自由生成。NaN/Inf 明确失败，不跳过行或缩小分母。
完整处理后才写 `manifest.json`；部分输出不表示完成。

输出 schema 为 `reex.text-logits-f32-output.v1`，包含实际数据、词表、BOS、比较 profile、
不同模型/producer 身份，以及逐块完整输入/评分/目标 IDs、raw F32 payload 的 dtype/shape/大小/SHA。
计分由独立离线消费者对相同冻结输入执行稳定 log-softmax、F64 全词表 KL 和原始 argmax；
本工具本身不决定 KL/Top-1 阈值或质量通过。

`--inspect-vocabulary --model ... --model-sha256 ... --output-dir NEW` 仅载入模型词表并导出
token 序列与实际 BOS，可用于正式输入冻结前核验。词表-only模式不保证载入全部hparams，
其诊断`n_ctx_train`可能是0占位值，不能用作实际容量依据；容量应核验源配置/实际GGUF元数据，
正式执行仍在完整模型加载后检查真实训练上下文。来源与实际库映射由本专项
外层 source-bound 构建/执行记录绑定。工具不运行音频/mmproj，不代表完整 ASR、M6 矩阵或发布。
