# GLM-ASR-Nano 离线转换与音频量化

## 音频 GPTQ 与局部旋转

已导出原始 BF16 配对时，可用独立训练数据校准音频 GPTQ。以下命令在 `llama.cpp` 下执行。
校准清单每行一个 JSON 对象，包含唯一 `id`、相对清单的 `audio` WAV 路径、
文件 `sha256`，以及 `source_split=train` 或 `calibration`。音频为 16 kHz 单声道 PCM16，
时长 0.1 至 30 秒。清单须与开发集和测试集隔离。

```bash
export PYTHONPATH=.:gguf-py
python3 -m llm_quant.glmasr_nano.audio_calibrate \
  --model "$HF" --manifest "$DATA/calib.jsonl" --output "$WORK/grams"
python3 -m llm_quant.glmasr_nano.audio_gptq \
  --model-dir "$HF" --audio "$BF16/glm-asr-nano-audio-bf16.gguf" \
  --text "$BF16/glm-asr-nano-text-bf16.gguf" --hessian-dir "$WORK/grams" \
  --bits 4 --output "$WORK/audio-gptq.gguf"
reex-audio-quant-plan-test "$WORK/audio-gptq.gguf" "$BF16/glm-asr-nano-text-bf16.gguf"
```

HF 编码器使用完整窗口计算，各 Linear 的输入 Gram 只累计有效帧，同一层的 Q/K/V 共享输入。
使用 `--bits 8` 可导出 Q8。加 `--rotate` 时使用固定的每头 H64 和 Householder 反射构造正交矩阵 R，
保持 V 的原始偏置不变，并融合到 V 与 O 的权重，O 输入统计同步变换成 RᵀHR。
这是局部可行性实验，不含可学习旋转训练。每次导出请指定新文件。

校准产物沿用块长 64、BF16 scale 和 strict Q64。音频计划 v3 绑定校准清单、旋转类型、
原 BF16 配对和每个张量的摘要。载荷 SHA-256 在离线阶段核验，GPTQ 校验依据是计划和实际写出
的字节，基础量化仍依据逐块舍入公式。仅支持旧版计划的运行时需先重新构建。

本模块把现代 `GlmAsrForConditionalGeneration` 模型导出为配对的文本和音频 GGUF 文件，
校验两者的来源、张量映射、形状、类型和数据，再按需量化音频侧的线性层。
本页给出转换、量化和诊断命令。要从模型文件追到原生推理及最终评分，见
[GLM-ASR-Nano 量化与评测](../../docs/reex/GLM_ASR_NANO.md)。

## 导出和校验

使用已有 rx-quant-env `202610` 环境及其 Torch、Transformers、NumPy、safetensors。
从 `llama.cpp/` 目录运行，使用本仓库 `gguf-py`；原模型只读，输出目录必须全新且在源目录之外。

```bash
PYTHONPATH=.:gguf-py python3 -m llm_quant.glmasr_nano.export \
  --model /models/GLM-ASR-Nano-2512 \
  --output-dir /workspace/results/glmasr-bf16-pair

PYTHONPATH=.:gguf-py python3 -m llm_quant.glmasr_nano.verify \
  --model /models/GLM-ASR-Nano-2512 \
  --text /workspace/results/glmasr-bf16-pair/glm-asr-nano-text-bf16.gguf \
  --audio /workspace/results/glmasr-bf16-pair/glm-asr-nano-audio-bf16.gguf \
  --output /workspace/results/glmasr-independent-verification.json
```

导出目录包含两份 GGUF、逐张量 `verification.json`、源输入身份、实现源码身份、
实际导入模块身份和产物 `manifest.json`。导出检查实现及源输入在执行期间保持一致。
失败返回非零，保留部分产物及 `export-failure.json`，这些文件不能作为可用配对；
成功状态仅为 `M1_STRUCTURAL_VALIDATION_ONLY`。已存在的输出目录不覆盖，验证报告也独占创建。

当前支持审查过的 GLM-ASR-Nano 配置：音频 32 层、1280 hidden、20 heads、head_dim64、
前32维 split-half RoPE、theta10000、四帧 stack、两层 GELU projector；不支持配置明确拒绝。
旧 `GlmasrModel` 继续使用原 GLMA 转换路径。单独新版音频也可用已有转换 CLI：

```bash
python3 convert_hf_to_gguf.py /models/GLM-ASR-Nano-2512 \
  --mmproj --outtype bf16 --outfile /workspace/results/glmasr-audio-bf16.gguf
```

配对请使用前述 `export` 入口。它还会将一维张量和归一化层权重写成 BF16。
已有配对导出的 BF16 文件时，可直接量化其中任一侧。[量化命令](#量化文本和音频-gguf)

## 存储和身份合同

- 当前 checkpoint 文本 255 张量、音频及 projector 490 张量，全部 BF16；音频 payload 为 1,328,830,464 字节。
- 音频每个源张量恰好映射一次，保持源形状和 BF16 bytes，包括一维卷积 bias；projector 使用 `mm.a.*` 音频命名空间。
- 音频 Q/K 保持 HF split-half 布局，metadata 明确记录 partial RoPE；文本 Q/K 使用既有 Llama RoPE 排列，验证器独立还原该排列后逐字节比较。
- 不生成不存在的绝对位置、额外 norm 或独立音频边界权重；音频开始/结束 token 只记录元数据。
- `reex.glmasr.*` schema v1 记录相同 source/pair ID、输入文件摘要、role、BF16 storage；`REEX_GLM_ASR_NANO` 是历史配对身份字符串，不是编译选项。原生模块使用通用 `REEX_AUDIO_ADAPTERS`。
- 源摘要覆盖权重、config、generation、processor、tokenizer、template，以及实际被元数据转换消费的可选 README/preprocessor；模型卡变化也使配对身份失效。
- 独立验证器拒绝错配、缺失、截断、未知合同、重复键/张量、区间重叠、错误 shape/dtype 和 payload 字节差异。
- 实际 tokenizer 模型/pre、词表及 ID 顺序、token 类型、merge、特殊 ID/停止集合和模板均与源内容核对，源文件 SHA 正确不能代替导出内容正确。
- 模型字段仅支持已核验的计算语义及等效默认值；不符合源配置的 RoPE scaling、非因果文本 attention、额外模型/音频参数、全局采样、精度策略和分片覆盖明确拒绝。已知 `general` 描述、许可证、来源说明等非计算元数据允许有差异。

增强验证可能拒绝先前结构验证通过的旧文件。现代源使用 `ignore_merges=true` 时，
本配对入口保留 `glm4` pre 语义并标记全部三个生成停止 ID；旧 `chatglm-bpe` 或缺失
EOM 的配对须在全新目录重导出，不覆盖旧文件和报告。普通文本/旧 GLMA 注册行为未在本次更改。

原生 loader、图、波形处理、音频注入、strict Q64 执行及 CER/WER 均不属于此入口的
验收结果。后续原生能力必须受默认 OFF 的编译选项控制，并按阶段另外构建和验证。

## 固定 mel 原生探针

使用通用 `-DREEX_AUDIO_ADAPTERS=ON` 构建 `reex-glmasr-nano-probe`。该模块当前
支持已验证的 BF16 profile 和 eager attention，提供固定 mel 的 encoder/projector
检查点；不进行波形预处理、文本生成或 CER/WER。输入为源 BF16 mel 展开的 F32LE，
布局 `[128,frames]`（时间最内维），完整窗口为 3000 帧。输出目录必须全新：

```bash
reex-glmasr-nano-probe /models/glmasr-audio-bf16.gguf \
  /workspace/input-mel.f32 3000 /workspace/native-checkpoints gpu
```

HF 的 mask 仅用于最终 projector 有效前缀，encoder 始终计算完整 padding 窗口；探针
不将 mask 送入 attention。输出为带布局信息的 TC 检查点，数值比较须绑定相同输入、
有效长度及 mask。权重保持 BF16；中间 F32 计算容器在明确边界舍入为 BF16，不宣称
原生全 BF16 算子链。通用适配能力关闭时，旧音频/视觉分支仍由既有实现处理。
现代 loader 在分配权重前校验实际文件范围，并在每次读取后检查是否读足预期字节数。
合法张量排列可以变化，缺失末尾 payload 也会明确拒绝，不依赖后续 seek 才发现短读。

当前音频图在主机端按源公式分两步计算旋转位置编码的逆频率。CUDA 上的正弦、余弦和
softmax、LayerNorm 中的指定运算由 `GGML_REEX_LUT` 选择精确或查表路径。
两条路径都保留 softmax 的 warp 规约、LayerNorm 的 Welford/FMA 顺序和原生 erf 激活。
CPU 参考与 CUDA 实测分别报告。私有参数保留普通节点的行为和公开 GGML ABI。
专用 softmax 和 LayerNorm 源文件关闭 FTZ，LayerNorm 另启准确 division/sqrt。
LayerNorm 追踪中的 `affine` 是实际选中实现的输出，`baseline_raw` 和
`baseline_weighted` 是供比较的普通图诊断值。

历史 M2 固定 mel 验收使用当时的精确三角函数及专用 F32 规约路径，原报告记录 197 项达标、
55 项未达和相应的 `not_met`。独立审查接受的是该输入范围内原有 cuBLAS/cuDNN 卷积后端的差异。
当前查表路径、新的音频输入处理和完整转写质量各按相应评测验证。

## 量化文本和音频 GGUF

从同一份 HF 模型导出 BF16 文本和音频 GGUF 后，用本仓库的 `llama-quantize` 分别量化。构建时启用 `GGML_USE_REEX_Q64=ON` 和 `GGML_REEX_BF16_SCALE=ON`。推理用的构建还需启用 `REEX_AUDIO_ADAPTERS=ON`。

下面四条命令各读取一份输入文件，输入和输出文件名都可以替换。

```bash
llama-quantize --pure glm-asr-nano-text-bf16.gguf  text-q8.gguf  Q8_0_64
llama-quantize --pure glm-asr-nano-audio-bf16.gguf audio-q8.gguf Q8_0_64
llama-quantize --pure glm-asr-nano-text-bf16.gguf  text-q4.gguf  Q4_0_64
llama-quantize --pure glm-asr-nano-audio-bf16.gguf audio-q4.gguf Q4_0_64
```

两个目标格式都为每 64 个权重保存一个 BF16 缩放值。Q8 每块占 66 字节，Q4 每块占 34 字节。原生 `Q8_0` 的块长为 32。当前模型的文本解码器有 198 个矩阵按目标类型量化，其中包括词嵌入和输出矩阵，另外 57 个张量保留 BF16。音频编码器和投影层共量化 194 个线性权重，296 个卷积、归一化和偏置张量保留源 BF16 字节。

转写时可以分别为文本和音频选择 BF16、Q8 或 Q4。加载器核对两个文件共同的 BF16 来源、配对标识、词表和模板，并检查实际张量类型及形状。加载器按已知线性层的名称和形状标记量化权重，CUDA 后端对这些权重的矩阵乘法执行严格 Q64 检查。

量化器把音频权重区的 SHA-256 写入 GGUF。加载器检查摘要字段的格式，对旧文件仍校验 `reex.audio.quant.*` 清单，但不会为计算摘要再读一遍权重。文件长度不变的权重损坏可能通过加载检查。需要核对权重内容时，可用 [`verify_audio_weights`](verify_audio_quant.py) 离线比较 BF16 音频源文件和量化产物。

完整音频条件分布测量采用独立 [audio_logits](audio_logits/README.md) 合同，
以 HF 原生 BF16 完整 greedy 历史冻结正文与首个自然 EOG 目标，再由所有候选消费同一历史。
Q8/Q4 都比较同一 native BF16 参考；普通转写另按已审 v4-r1 CER/WER 规则计分。
这些入口仅提供工程和 dev 事实，独立审查、质量预算与正式运行授权分别处理。

## 波形与输入诊断

同一 `REEX_AUDIO_ADAPTERS` 能力开关包含独立的波形、有效长度及提示词适配模块。
原始数组必须是单声道 F32LE、16 kHz；文件入口复用现有 miniaudio 解码、下混和
重采样。比较 HF 与原生路径时须冻结同一份规范 PCM，文件解码器不同不代表逐采样点相同。
固定环境中的 HF 文件加载依赖另行验证，不能把规范 PCM 数值验证写成重采样器位级一致。

```bash
reex-glmasr-nano-audio-test --input /workspace/audio-mono-16k.f32 \
  --output /workspace/frontend-dump

reex-glmasr-nano-input-probe /models/glmasr-text-bf16.gguf \
  /models/glmasr-audio-bf16.gguf /workspace/input-cases.json \
  /workspace/input-contract gpu

llama-mtmd-cli -m /models/glmasr-text-bf16.gguf \
  --mmproj /models/glmasr-audio-bf16.gguf --audio /workspace/audio.wav \
  -ngl 99 -c 8192 -b 512 -n 0 --no-warmup -fa off
```

两个输出目录均须全新。第一个入口保存逐窗 mel、mask、补齐波形及有效长度；第二个
入口执行实际 Jinja 模板和 MTMD tokenizer，记录完整 decoder token 序列、音频替换
区域及七个停止控制。可选 `--prefill` 仅诊断输入嵌入接入并保存 logits，不执行多步
ASR 生成或 CER/WER。输入 cases 为含 `cases` 数组的 JSON；每项包含唯一 `id`、
`messages` 与 `add_generation_prompt`（或已渲染的 `rendered`），音频选择
`pcm_f32` 或 `audio_file`。可选 `reference_rendered` 和 `reference_input_ids` 用于
严格配对核验；这些诊断字段不属于产品编排 schema。
最后一条标准 CLI 命令只执行 prefill；省略 `-p` 时使用源默认转写请求，并自动使用
实际 Jinja typed-audio 模板。现代调用按运行时实际上下文及 batch 容量校验和执行，
请求的 `-c/-b` 可能被框架调整，日志中的实际值才是输入边界。

波形先分成 480000 点窗口，再逐窗补零、reflect-200、periodic Hann-400、hop-160、
128 Slaney mel、`1e-10` floor 及独立归一化，每窗固定 3000 帧。
有效 mel 为 `ceil(valid_samples/160)`，有效音频 token 为
`floor(ceil(valid_mel/2)/4)`：10 秒为 125、30 秒为 375。空输入拒绝，极短输入可以
产生零个音频 token，仍保留文本侧音频边界。整倍数不增加空尾窗，多窗保持顺序。
与当前 HF processor 一致，最多保留 21 窗（630 秒），超出时警告并截断；其配置中的
655 秒经整窗取整后不等于实际保留时长。decoder 超出训练或实际运行上下文时拒绝。

只替换 59260 音频占位行，59261/59262 使用文本 embedding；typed-audio 模板中
紧随音频的额外 `<|user|>` 必须保留。59246、59253、59255 属于停止集合。
M3 复验通过的范围从规范 PCM 波形开始，覆盖已测前处理、提示词和音频置入。
HF 独立读取和重采样音频文件的一致性仍待验证，完整转写质量由开发集和正式留出集分别评估。

## 人工标签指标准备

独立 `metrics` 入口按历史 v2 规则重算公开开发集的中文字符错误率和英文词错误率。可选依赖固定为
`rapidfuzz==3.14.3`；安装到单独目录以保持共享运行镜像不变：

```bash
python3 -m pip install --no-deps --target /workspace/asr-metric-deps rapidfuzz==3.14.3
PYTHONPATH=.:gguf-py:/workspace/asr-metric-deps python3 -m llm_quant.glmasr_nano.metrics \
  /workspace/labeled-predictions.jsonl /workspace/asr-metrics.json \
  --manifest /workspace/manifest-zh.json EXPECTED_SHA256 \
  --manifest /workspace/manifest-en.json EXPECTED_SHA256 \
  --audio-root /workspace/datasets
```

调用者必须明确选择 manifest 及其预期内容 SHA，按 manifest 顺序提供预测；可重复
`--manifest`。每条预测包含 `id` 和 `hypothesis`，参考文字、来源/版本、split、顺序、
采样参数、人工标签来源及原音频/规范 F32LE PCM 身份均来自绑定的清单；若预测还携带
这些字段，其内容必须匹配。实际音频及解码 PCM 会重新核验，不能只用同 ID、同参考
或 `human` 字符串证明同源。拒绝无标签探针、伪标签、重复 ID、缺失身份及身份变化。

schema v2 输出逐条 S/D/I/N 和编辑位置，并分别汇总 split、语言、dataset 和官方子集。
Python `compare` API 重新核验数据身份及分组，从同一有序人工清单计算 corpus micro
CER/WER（非负比率，插入错误可使其大于 1，即超过 100%）及绝对百分点差值；
旧 schema v1 或未绑定结果不能直接比较。结果必须包含非空的规范、计分引擎、Unicode、
汇总方式、原样辅助版本及有效的政策和实现源码 SHA256，必须匹配受支持的计分合同；
重复的来源及行身份字段按 JSON 类型与内容严格核验。模型身份与数据身份分开，
可通过 `--model-identity /workspace/model-identity.json` 记录不同模型，
不同模型及不同预测可以合法配对。manifest 预期 SHA 是调用者提供的信任锚，正式清单仍须独立冻结。

`metrics` 兼容入口继续采用 `glmasr-engineering-text-v2`，机器政策位于
[`normalization_v2.json`](normalization_v2.json)，判例位于
[`glmasr_normalization_v2_cases.json`](../tests/glmasr_normalization_v2_cases.json)。处理顺序是
有限全角 ASCII/apostrophe/负号映射、NFC、英文 ASCII 小写、数值与词内 apostrophe
保护、白名单句读及英文连接符处理、语种空白处理、最终 NFC。不采用 NFKC、Unicode
casefold 或全部 `P*` 删除。保留数值正负号、小数点、百分号、数字间逗号/冒号及起始
`.5`，不将 `1,000` 与 `1000`、数字与口述词自动视为相同；`well-known` 分为两词，
`3-4` 和 `A-3` 的连接符保留。只删除白名单括号符号，保留内容；未定义符号保留。

`raw` 逐条字段和 `raw_groups` 另报 `glmasr-raw-nfc-whitespace-v1` 辅助结果，仅做
NFC 和语种空白处理，保留大小写、标点、全角形式及数字原文。配对结果同时提供主/辅助
绝对百分点差值、净错误数及逐句新增/减少错误分别求和和 S/D/I，避免增减相抵掩盖差异。
旧 v1 提案及历史结果保留，不跨规范直接比较。
v2 的实现和判例已按开发集口径审查。重算历史结果使用对应版本；当前字、词计数规则见下文 v4-r1。

## 数值等价新口径

独立 `metrics_v3` 入口当前显式选择 `glmasr-engineering-text-v3-numeric-r1`，不覆盖默认 v2、旧分数或原始文本：

```bash
PYTHONPATH=.:/workspace/asr-metric-deps python3 -m llm_quant.glmasr_nano.metrics_v3 \
  /workspace/labeled-predictions.jsonl /workspace/asr-metrics-v3.json \
  --manifest /workspace/manifest-zh.json EXPECTED_SHA256 \
  --manifest /workspace/manifest-en.json EXPECTED_SHA256 \
  --audio-root /workspace/datasets
```

有限语法和判例分别位于 `normalization_v3.json` 与 `../tests/glmasr_numeric_v3_cases.json`。
人工参考、HF、native和新版关键span均独立调用同一 `numeric_equivalence.normalize`，使用精确有理数和带类型/单位的数字原子。
例如百分之三点三五与3.35%、百分之九点二与9.2%相同；数值、正负、小数点、百分比/倍率或单位变化仍不同。
不使用样本ID例外、参考反向改预测、浮点epsilon、音近/英文拼写等价或LLM裁判。

新主单位是中文字符或英文词，加上一个完整合法数字原子；v2会删除的歧义数字分隔另以局部opaque原子保留。
日期、编号、前导零、范围及不支持语法保留并报告，不局部猜测；支持范围和单位边界以版本化政策为准。
中文单位形似前缀还需满足明确数量语境：独立量值、有限量值字段、量词加有限名词、日历/时长续文、
金额谓语及折扣名词等。未知词内尾部保留原文并标为未支持，不用专名名单或泛化的“为/以”放行。
原始有符号列表、带单位列表和畸形小数在句读删除前保留为局部opaque，防止`3、-4`变成`3-4`或`3..35`变成`3.35`。
正常中文人工分词空白继续采用既有规则，不能把“九 点 六五 亿元”当成阿拉伯数字分隔而误计。
新分母必须从参考的实际新单位重新求和，不能沿用v2分母或手减旧错误数。`raw`仍沿用原NFC/空白辅助口径。
结果保存原文、v2 base、新display、typed units、源span、精确解析依据及未解析候选诊断。
display仅供阅读，真实exact/编辑距离/对齐使用无碰撞的typed unit keys。

HF输出默认用于引擎一致性对照，按语言/结构与产品分别报告原文exact、新规则exact和HF对照S/D/I；
人工标签下的绝对CER/WER及配对差值另报，不能用人工标签净错误数差代替HF一致率。
数值相同仅书写不同不算内容差异；非数字姓名/拼写差异继续保留。

正式离线消费者仅在bundle显式 `evaluation_version` 选择v3时使用新计分/关键span合同。
新代码、政策、标注和四卡绑定完整实现闭包及新候选，旧candidate/accepted不授权新版本。
修订前v3源码和结果保留；旧候选引用的live源码SHA变化后须拒绝重执行，保留旧bundle不代表它仍匹配当前源码。
旧v2兼容路径保持；没有新增运行时数学或权重能力，无需原生重建或伪CMake开关。
基于数字等价原则的 v3 修复已按所提交的技术范围复审。质量预算、关键保护范围和姓名风险另行决定。

## 字、词与混合错误率 v4

`metrics_v4`当前显式选择`glmasr-engineering-text-v4-r1`，先独立生成可读规范文本，再以实际字符/词计分。
`metrics`的v2和`metrics_v3`的旧typed口径保留，不将旧分数或旧分母直接贴成新指标。

```bash
PYTHONPATH=.:/workspace/asr-metric-deps python3 -m llm_quant.glmasr_nano.metrics_v4 \
  /workspace/labeled-predictions.jsonl /workspace/asr-metrics-v4.json \
  --manifest /workspace/manifest-zh.json EXPECTED_SHA256 \
  --manifest /workspace/manifest-en.json EXPECTED_SHA256 \
  --audio-root /workspace/datasets
```

规范数字采用精确有限十进制：中文`百分之九点二`与`9.2%`均为`9.2%`，CER计4个字符；
`九点六五亿元`为`965000000元`，计10个字符。英文`three yuan`为`3 yuan`，按空格计两个词。
数字/opaque元数据仅作解析依据，不直接成为一个字。日期、编号和未知词内语境不猜测，符号、单位和数字外错误继续保留。
有意义的数字空白在CER规范文本中用可打印`\s`保留，原literal反斜杠先变`\\`避免碰撞；
这些转义按实际字符计数，不能将整个未知片段算一个字符。英文和MER仍使用真实词间空白。

`zh`固定CER，`en`固定按空白分词的WER，`zh-en`固定中文逐字与Latin/数字词构成一个序列的MER，
不根据预测内容选模式。MER内部apostrophe/数值小数点及有符号百分比词按版本政策处理，未知符号按码点保留。
现有冻结manifest只含zh/en；MER提供显式合成文本验证，未新增混合语音数据，实际MER识别质量仍未验证。

每条使用RapidFuzz最小S/D/I，语料按总错误/总参考单位汇总，句间不串联对齐，不平均逐句率。
`rate`是比率、`rate_percent`是百分数，插入率可超过100%不裁剪；空输出按全删除，空规范参考明确拒绝。
正式score继续绑定完整数据身份；`aggregate_transcripts`是明确unbound的文本/合成聚合，不能代替manifest绑定计分。
所有输出保留原文、规范文本、实际单位、原source/规范文本坐标、编辑操作、raw及实现闭包。
新formal/关键span/annotation及候选按显式v4合同绑定；旧candidate/accepted不授权新版本，质量预算和姓名风险仍待决定。

MER双语数字候选按重叠分量处理：同span同语义去重；只有完整系数来源、精确倍率/值及符号一致，
才将较短无单位scalar视为完整金额/年份解释的一部分，保留完整单位和全部语法来源。
无唯一完整解释、交叉重叠或语义不一致时，局部保留共同base字面并记录unsupported，继续按真实文本计数。
未独立输出的候选不伪造canonical子串坐标；不按最长span或样本ID任意覆盖，也不扩大旧有限数字语法。

## 文本 Q64 的 GPTQ 与结构化 R1 旋转

在 llama.cpp 目录运行，使用本仓库的 gguf-py、支持 GlmAsrForConditionalGeneration
的 Transformers、safetensors 和 CUDA PyTorch。HF 目录应为单文件 model.safetensors。
变量 HF、OUT、CALIB、TEXT_BF16、TEXT_Q4 分别指向原始模型目录、全新实验目录、
校准 JSONL、已验证的 BF16 文本 GGUF 和同源 llama-quantize --pure Q4_0_64 文本模板。
先设置 CUDA_VISIBLE_DEVICES 为独占的空闲 GPU UUID。校准集与评测集分离，每行需含
id、audio（相对清单的 16 kHz 单声道 PCM16 WAV）、sha256（WAV 文件）、text。

```bash
export PYTHONPATH=.:gguf-py
python3 -m llm_quant.glmasr_nano.capture_text --hf "$HF" --manifest "$CALIB" --out "$OUT/grams"
python3 -m llm_quant.glmasr_nano.fit_spin --hf "$HF" --grams "$OUT/grams" --out "$OUT/text" --steps 64
python3 -m llm_quant.glmasr_nano.export_text_q64 --bf16 "$TEXT_BF16" --layout "$TEXT_Q4" \
  --bits 4 --grams "$OUT/grams" --rotation "$OUT/text/spin.r1" --out "$OUT/text/spin-gptq.gguf"
```

去掉 --rotation 可单独做 GPTQ。去掉 --grams 可只做旋转和基础量化。Q8 需同步更换
--layout 与 --bits 8。用 BF16 作为模板、--bits 16 且省略 --grams 可做旋转浮点对照。
模板只提供布局，所有权重均从原始 BF16 读取。导出后回读名称、形状、类型与各张量 SHA-256。
不能使用已旋转或已做 GPTQ 的文件作为输入或模板。

校准走真实音频前端、默认提示词和参考转写。每层共享输入只统计一次。
折叠 RMSNorm 权重时，先对残差执行无缩放的 RMS 归一化，再将 Gram 矩阵变换到 R1 坐标。
输出头两种路径均只统计参考词元的预测位置。导出器要求 glm-asr-text-grams-v2 清单，
离线核对 HF 来源与 29 份矩阵文件。词嵌入保留基础分组量化，其他矩阵可做 GPTQ，
使用 64 元素一组、BF16 scale，默认阻尼 0.01。

训练只更新带符号 Hadamard 之后的 1024 个 Givens 角。采用 Q4 权重 STE 和 BF16 激活，
未模拟运行时 A8。最后一个校准批次在学习到的检查点中选交叉熵最低者。
固定和随机旋转是额外对照，能否改善识别率需再用独立开发集验证。

含 reex.glmasr.spin.r1 的文件必须使用编入 reex_glmasr_nano_rotation.h 的新版
MTMD，音频投影后需要执行同一旋转。旧库可能直接忽略此字段。
请在独立服务验证该路径，勿将旋转 GGUF 放进旧服务目录。无 R1 时保持原路径。
