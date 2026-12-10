# 音频转写的全词表预测比较

本模块在固定的开发样本上，比较语音识别模型在**同一段音频、同一词元前缀**下给出的预测分数（logits）。自由转写的字符或词错误率由转写评分器另行计算。开发样本和工程控制样本用于这项测量，正式留出集有单独的使用条件。

## 生成共同参考

在已具备模型依赖的环境中，从 `llama.cpp/` 运行下面的 Python 命令。示例中的模型目录、输入文件、配置和 SHA-256 摘要均须替换为本次测量的实际值；各输出目录使用新路径。

Hugging Face（HF）加载完整的 BF16 模型 `GlmAsrForConditionalGeneration`，使用 BF16 键值缓存、音频和文本模型原有的 eager 注意力实现及规约顺序。每个样本从独立的空缓存开始。模型逐步选取分数最高的词元，生成完整正文和首个自然结束符（EOG）。这段历史确定所有候选的共同前缀与评分位置，结束符本身参与评分，随后停止输入。原始分数无损保存为小端 F32。

```bash
python -m llm_quant.glmasr_nano.audio_logits.hf_reference \
  --model-dir HF_MODEL --model-sha256 MODEL_SHA \
  --dataset DEV_JSON --dataset-sha256 DATA_SHA \
  --profile PROFILE_JSON --profile-sha256 PROFILE_SHA --output-dir NEW_HF_DIR
```

输入使用来源和样本身份已固定的 16 kHz 单声道 F32 PCM 波形。HF 与原生工具可以读取同一份波形，此时比较从波形开始，文件解码与重采样的一致性需要单独验证。原生输入截断会使评分失败。

## 运行原生模型

下面的示例用于原始结构对照配置 `audio-serving-structure-bf16kv-v1`。该配置采用逐步生成模式、BF16 键值缓存、最多 500 个新词元和最多 8,192 个上下文位置。批量、微批量和线程数均为显式正整数。FlashAttention、LUT、BF16 图舍入、Sage、TF32、CUDA Graph 和 A16W4 均关闭，部分和截断字段 `psum_bits` 为 `null`。运行时将 TF32、Sage 和 A16W4 开关置 0，设置 `GGML_CUDA_DISABLE_GRAPHS=1`，部分和截断环境变量保持未设置。

```bash
reex-glmasr-nano-asr-probe TEXT_GGUF AUDIO_GGUF DEV_JSON NEW_NATIVE_DIR gpu \
  --teacher-reference NEW_HF_DIR --input-mode pcm --kv-type bf16 \
  --n-ctx 8192 --max-new-tokens 500 --n-batch 512 --n-ubatch 512 \
  --threads 4 --group structure --audio-logits-profile PROFILE_JSON \
  --audio-logits-profile-sha256 PROFILE_SHA
```

`--check-audio-logits-input` 可在初始化模型或计算后端之前核对输入、完整前缀、目标词元和评分掩码。正常执行时，自由转写和固定前缀评分过程分别运行音频编码器与投影层，各自重置、同步和读回严格量化路径的统计。结果还记录实际张量标记、类型、形状、前端和投影层的输出。

## 使用 Sage 和音频查表配置

对于开启 LLAMA 图 BF16 舍入、音频查表运算和 Sage 注意力的构建，选择 `audio-serving-product-hardware-sage-fullattn-lutgraph-v3`，用 `--group product`、`--kv-type f16` 和该配置信息及其 SHA 调用原生工具。HF 和原生输入须绑定同一比较配置。HF 参考仍按其自身的 BF16 参数、BF16 缓存和 eager 注意力执行，实际行为另记在 `reference_execution_profile` 中。历史 v1 对应较早的产品组，v2 记录解码图的 BF16 舍入约定。

产品组开启 Sage，分组大小为 64，关闭 FlashAttention。请求 F16 键和值后，Sage 默认策略使用 Q8_0 主键缓存和 F16 值缓存。BF16 FMA、视觉 Sage、TF32、CUDA Graph 和 A16W4 关闭，部分和截断保持未设置。音频编码器对正弦和余弦、softmax 的指数与除法、LayerNorm 的指定除法与平方根倒数使用 REEX 路径；GELU_ERF 保留原生 erf。配置定义和各模块入口见[量化与评测说明](../../../docs/reex/GLM_ASR_NANO.md)。

原生结果记录实际构建开关，以及图调度器看到的 Sage 层、操作种类、缓存代次、形状和缓存视图类型。要确定哪些 CUDA 核实际执行，还需查看与该构建对应的运行轨迹。

## 比较预测分数

```bash
python -m llm_quant.glmasr_nano.audio_logits.metrics \
  REFERENCE_DIR CANDIDATE_DIR NEW_HF_DIR NEW_METRICS_DIR
```

比较 HF 与原生 BF16 时，`REFERENCE_DIR` 指向 HF 结果。比较量化影响时，它指向同一配置下的原生 BF16 结果，`CANDIDATE_DIR` 指向 Q8 或 Q4 结果。第三个参数始终指向提供共同前缀、目标和评分掩码的 HF 目录。

评分器用 64 位浮点数计算整个词表的 KL 散度，方向为参考分布到候选分布，使用自然对数。它保留低概率词元和微小负值，不添加平滑常数。首选词元取原始分数最大值，精确并列时取编号较小者。输出保留逐位置结果、全部首选词元差异、正文与结束符分项、分语言统计、样本和分块分位数，以及负 KL 值的单独复算。缺少或多出样本，前缀、目标、掩码、波形、配置或词表不匹配，矩阵形状错误、非有限值，或缺少音频执行证据时，评分器报告失败并保留计划样本范围。

如果只有原生自由转写提前截断或未以结束符停止，而固定前缀的全部评分行仍完整，`summary.json` 会分别记录 `ordinary_execution_complete=false` 和 `teacher_distribution_complete=true`。此时命令返回非零退出码，已算出的完整固定前缀结果仍可检查。
