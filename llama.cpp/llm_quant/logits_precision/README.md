# 原始 F32 logits 的完整词表比较

此独立离线入口比较冻结的同位置、同 teacher-forced prefix 分布，不修改旧 perplexity
格式、运行时数学、生成采样参数或默认计分策略。

```bash
PYTHONPATH=llama.cpp python3 -m llm_quant.logits_precision.metrics \
  /workspace/hf/manifest.json /workspace/native/manifest.json \
  /workspace/metrics-new --dataset /workspace/frozen-input.json
```

输出目录必须全新。`--dataset`只重定位实际输入文件，仍须满足两个 producer 声明的文件 SHA；
不能覆盖身份或更改 IDs/mask。默认每批比较64行，每行仍包含全部词表。

输入为`reex.text-logits.input.v1`；producer 输出为`reex.text-logits-f32-output.v1`。
每个输出独立绑定输入文件 SHA、词表 ID 顺序 SHA、BOS、共同执行 profile、完整 raw/actual IDs、
评分位置、目标 ID 和原始`float32-le`矩阵的 shape/SHA。允许参考和候选模型及 producer 不同，
禁止数据、顺序、词表、BOS、KV/attention 或共同 profile 不同。
各 payload 的 path 可以相对其输出 manifest 目录，input path 可以显式重定位。

正式`formal_text32`要求32个完整4096 token块，评分 logit位置2048至4094，
共65504位置；块数或有效位置不足失败，不自动 min、padding或重复凑数。
`protocol_test`供小型合成控制，结果始终标记非正式，即使其计数恰好等于65504。
实际公开文本来源与无重复数据合同须由冻结 producer 另外证明，合成控制不能证明语料质量。

词表算法固定`sha256-json-utf8-token-id-order-v1`。每块`input_ids_sha256`为连续LE-I32字节摘要，
`score_identity_sha256`为仅包含`input_ids`、`score_positions`、`target_ids`的
`json.dumps(sort_keys=True,ensure_ascii=False,separators=(',',':'))` UTF-8摘要。
实际 ID/目标、BOS变化和可选连续 token offsets 都重新核验，不能只比较自声明摘要。

主指标使用完整词表、自然对数的`KL(reference||candidate)`，先在F64中减各行最大值，
再执行稳定log-softmax与F64 exp/sum。无低概率尾部过滤、epsilon、采样截断或负KL归零。
Top-1直接读取原F32 argmax，精确并列选最低token ID；Top-k和质量门槛未指定，不据此判断质量通过。

`positions.jsonl`保留全部逐位置KL、Top-1 IDs/概率、参考Top-1/Top-2 logit与概率间隔；
`mismatches.jsonl`包含全部不一致，`chunks.json`及`summary.json`分别保存逐块和全位置micro统计。
逐位置小负KL原值保留于`negative-kl.jsonl`，同时用独立scalar exp/log/math.fsum复算并保留；
F64消减误差不作为新增质量容差或清零理由。F64指数自然下溢与人为过滤尾部不同，所有词表项仍参与求值。

非法shape、NaN/Inf、缺块、错误ID/mask、错误实际payload或运行期间身份变化均失败并非零退出，
即使前面已有合法块，也不生成完成摘要或缩小分母。失败保留部分文件及`failure.json`。
实际导入模块、解释器/NumPy及实现SHA随成功结果保存。

本入口只提供文本分布测量，不接受ASR预算、holdout、音频Q4或发布，不替代CER/WER/MER。
