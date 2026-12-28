# BF16 ASR 开发工具

## 独立验证 SageAttention

在 `REEX_AUDIO_ADAPTERS=ON`、`GGML_CUDA=ON`、`REEX_SAGE_A8W8=ON` 构建中，
文本开关为 `LLAMA_REEX_SAGE_A8W8=1`，音频开关为 `LLAMA_REEX_SAGE_AUDIO=1`。
两个开关默认关闭，分别控制解码器和音频编码器的 QK、PV 矩阵乘。
音频使用完整的非因果窗口，保留 QK 舍入、缩放和原有 softmax，并对每个窗口重新打包 K/V。
音频开关不依赖视觉开关。已有冻结的 logits 和验收配置要求音频开关未设置或为 0。

建议以 BF16 KV、`GGML_CUDA_DISABLE_GRAPHS=1`、`LLAMA_REEX_SAGE_GROUP=64`
进行对照。设置 `LLAMA_REEX_SAGE_TRACE=1` 后检查 CUDA 日志中的
`reex_sage_full_qk` 和 `reex_sage_full_pv`。音频为 20 头、维度 64、完整窗口
1500 帧，文本为 16 头、维度 128。用 `reex-glmasr-sage-test` 核对 CUDA
内核在 BF16 输入和等值 F32 展开输入下的结果。

## 基本用法

`reex-glmasr-nano-asr-probe`是独立开发/诊断入口，不代表完整ASR精度或产品交付已验收。
开启默认OFF的通用`REEX_AUDIO_ADAPTERS`后构建对应target，复用MTMD、llama和common；
原模型及配对GGUF只读，输出目录必须全新。

```bash
reex-glmasr-nano-asr-probe /models/glmasr-text-bf16.gguf \
  /models/glmasr-audio-bf16.gguf /workspace/dev-inputs.json \
  /workspace/native-dev gpu --input-mode file --kv-type bf16 \
  --max-new-tokens 500 --n-ctx 8192 --group structure \
  --teacher-reference /workspace/hf-reference
```

`--group`是记录标签，实际数值配置由构建及环境确定，不能靠该参数把结构组改成产品组。
KV可显式选f16或bf16，必须在具体构建/后端核验实际支持，工具不静默换类型。
H200/CUDA结构参考配置已验证BF16 K/V；该事实不外推到所有后端。

输入JSON含`mode=dev|probe`和有序`samples`数组。每条必须有唯一`id`、允许的split、
mono16k的采样参数/点数、规范F32LE PCM路径与SHA。file模式还需原文件路径/SHA，
由既有miniaudio解码后逐字节核对规范PCM；pcm模式直接读取已冻结数组。
默认dev/probe入口在加载模型前拒绝holdout或嵌套数据身份不一致的记录。六条无标签探针不能用于CER/WER。

源typed模板和默认转写请求由现有CLI helper构造；显式greedy，三个停止ID为
59246/59253/59255，pad为59246，无新增重复/长度惩罚。实际输出预算为
`min(500,C-L)`，无余量拒绝；自然EOG与输出上限/context上限、630秒输入截断分开记录。
保存生成ID、含特殊token的原文、去特殊token后的原始/去首尾空白转写、失败及时间/资源。

有teacher-reference时，先严格核对HF输入清单的PCM身份和完整输入ID；使用独立context
按HF共同前缀逐步捕获原始logits。`--teacher-only`只做该诊断；自由生成出现前缀分叉后，
不能直接错配后续logits。详细检查点按实际位置/剪枝范围标注，合法空输出为N/A。
RAM为记录时点的getrusage进程高水位，末尾写盘/序列化可能再增高；工具内显存只是
设备级瞬时值，不能冒称进程峰值，外部采样也须明确其采样间隔和下界限制。

HF独立文件解码/重采样parity仍未验证，两侧对照使用同一份哈希冻结规范PCM。
正式holdout、质量预算及后续量化/产品接入须另按需求批准，本入口不绕过这些阶段条件。

## 验收准备与显式正式入口

```bash
python -m llm_quant.glmasr_nano.acceptance --bundle /path/to/bundle.json \
  --dry-run --report /path/to/new-plan.json
```

该命令只核对冻结文件/元数据/SHA并写计划和缺件，不导入推理引擎、
调用推理driver、加载模型/context或提交GPU工作。计划中出现的推理argv没有被执行。
正式执行使用同一独立入口的显式`--execute`，还必须提供真实决定、确认文件及其确切SHA；
预算获批不等于运行获授权，合成fixture即使全true也不能执行模型。

正式native显式增加`--acceptance-permit /path/to/exact-permit.json`，接受原始
`holdout-locked`清单，不能改成dev或翻转旧清单的approved来绕过。许可绑定候选、结构化
决策/确认文本摘要、独立审查、模型/数据/配置及实际self/library来源；不齐时在backend与模型前拒绝。
`--check-acceptance-permit`只是独立的无加载native验证模式，不是ASR推理；Python dry-run也不调用它。
默认未传许可时完全保留原dev/probe限制。正式许可仅支持已冻结的自由生成配置，禁止未绑定的teacher选项。
正式模式拒绝已设置的`GGML_BACKEND_PATH`（包括空值），不搜索cwd或其他backend目录；
只使用冻结目录文件集与已链接CUDA/CPU，backend初始化后、模型加载前复核实际库闭包。
合成许可的`--check-acceptance-permit --check-acceptance-backends`仅作无模型backend验证，不能授权推理。

host计划器及scorer会核验冻结的解释器物理路径/内容、Python/Unicode、无子进程平台指纹、实现和字节序。
observer与scorer使用经核验的解释器；HF/native仍使用固定runtime镜像，不要求其Python与host相同。

正式计分要求三组完整、有序、同身份输出，失败/空白/截断不会被丢弃后计分。关键内容按完整
annotation/span/occurrence/group联结；未来输出歧义另产pending，必须由实际人类按冻结规则裁决。
没有真实holdout输出时不得预填其决定。所有测量通过仍须独立结果审查，不由工具自行宣布M4通过。
当前人工裁决API只消费对齐歧义；无歧义的baseline不具资格项仍须在E2外部审查中真实明确处置。
`pending_human_occurrences=0`或计分exit0不代表所有人工处置已经完成。
