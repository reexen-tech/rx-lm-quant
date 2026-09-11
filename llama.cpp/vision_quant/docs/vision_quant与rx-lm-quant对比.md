# vision_quant：aimet_rx 与 rx-lm-quant Git 差异及迁移规格

首次对比日期：2026-09-09；plan-driven 实现与验证更新：2026-09-11。

> **阅读规则。** 第 0 节是 2026-09-11 当前权威状态。第 0A 节及第 1–10 节中的
> “rx 当前”“目标端当前”和“不支持”都指迁移前或旧方案的
> `rx-lm-quant/main@8f1d8c4ccffd6cc8706ce56f19f55bcde1370e59` 干净 tracked
> working tree，不描述最终 plan-driven working tree。保留这些措辞是为了让迁移
> 决策仍能追溯，不能把它们当作现状能力表。

## 0. 当前 plan-driven 状态

### 0.1 用户决策与 clean break

当前公开配置固定为：

```text
--vision-quant-mode {w8a8,w8w4a8}
--vision-scale-dtype {fp16,bf16}
--vision-fallback-dtype {f16,bf16,f32}
--vision-quant-pad
```

calibration 默认是 block size 64、FP16 scale、W8A8、BF16 fallback、no-padding。
不提供 `--vision-compute-dtype`。旧 contract/precision/pad-ffn CLI 已删除且不兼容；旧
fixed-contract GGUF 由 runtime 明确拒绝，旧 sidecar 不能静默转换成新部署 artifact。

`--vision-quant-pad` 对架构 adapter 选中的所有未对齐视觉 Linear 生效：权重输入列补到
下一个 64 倍数，mtmd 根据同一 tensor plan 补对应 MatMul 激活。不传 flag 时该 tensor
使用 fallback dtype。Conv、Norm、embedding 等非 Linear 不做 Q64 padding。

### 0.2 新协议

迁移不再把 mode/padding 映射为四个固定 Qwen contract。sidecar 与 GGUF 都携带逐 tensor
描述：

| 层 | 描述内容 | 架构知识 |
| --- | --- | --- |
| calibration policy | mode、scale dtype、fallback dtype、pad、算法、block=64 | 无固定 tensor count |
| sidecar source plan | HF tensor name、role、storage type、logical/stored shape | 由架构 producer 生成 |
| GGUF resolved plan | 最终 GGUF tensor name/type/logical K/stored K 与 digest | converter 重新解析映射/拆分结果 |
| mtmd loader | 校验实际 tensor set/type/shape/mode/padding/build | 不识别 Qwen 名称或 shape |
| CUDA strict dispatch | 读取具体 `ggml_tensor` 的 plan flag | 不按名称分类，无全局 registry |

GGUF metadata prefix 为 `reex.vision.quant`，核心数组是 `tensor_names`、`tensor_roles`、
`tensor_types`、`logical_input_dims` 和 `stored_input_dims`。数组必须覆盖实际 GGUF tensor
set。共享 converter/runtime 中没有 27 层、4304/4352 或固定 334 count；这些数字只会作为
某个真实 Qwen artifact 的 plan 结果出现。

当前 Qwen3VL adapter 负责识别 attention、MLP、projector 和 deepstack Linear；YoutuVL
adapter 复用同一 shared helper，证明 converter policy/padding 不依赖 Qwen tensor 名。
W8A8 对目标 Linear 使用 Q8；W8W4A8 对 `mlp_expand` 使用 Q4，其余目标 Linear 使用
Q8。新增其他视觉编码器时必须实现对应 adapter，不能把结构知识加回共享协议。

### 0.3 迁移结果对比

| 维度 | aimet_rx 迁移源/旧目标方案 | 当前 rx-lm-quant working tree |
| --- | --- | --- |
| 公开选择 | precision plan、算子专用 padding、固定 contract | mode、scale、fallback、通用 vision padding |
| block size | 32/64 并存 | Vision 部署固定 64 |
| sidecar | 多个 format/version 与专用维度字段 | 单一部署 format `vision-quant-plan` |
| GGUF 协议 | 四个固定 ID + 固定 dtype/count/name 校验 | policy + 完整逐 tensor resolved plan |
| padding | Qwen `ffn_down` 特例 | 任意 adapter-selected unaligned Linear |
| strict dispatch | Qwen name allowlist/全局 name 状态 | tensor 实例 flag |
| scale build | BF16 strict 为主 | FP16/BF16 两套 build 均验证，错配拒绝 |
| legacy | 隐藏兼容入口 | clean break，要求重新 calibration/export |

`conversion/base.py` 采用语义合并，保留 rx 独立演进的 SSM conv Q8 packing；本轮没有
回退其他 migration/CUDA/mtmd 改动。实现已 rebase 到 `origin/main@a39c8e5`，提交为：
`d6c68dd`（plan schema）、`a7bb6e4`（breaking protocol cutover）、`9ae9c25`
（paired ablation）和 `00606fc`（使用文档）；本对比与验证上下文由最后的 evidence
commit 收录。唯一人工冲突在 `conversion/base.py`，合并后 SSM Conv BF16-scale 分支优先，
Vision plan BF16-scale 分支作为后续 `elif`。

### 0.4 当前验证证据

自动化验证：

- Python 目标 suite：`82 passed in 19.48s`
- 完整 `vision_quant/tests`：`99 passed, 3 warnings in 93.90s`
- Ruff：`All checks passed!`
- BF16-scale strict CTest：1/1 passed
- FP16-scale strict CTest：1/1 passed

真实 Qwen3.5-35B-A3B artifact 与 GPU 0、32x32 gray encode：

| 场景 | resolved tensor plan | strict runtime |
| --- | --- | --- |
| 默认 RTN | 334；83 Q8 + 251 BF16；pad=0；FP16 scale | marked/unique=83；fallback=0 |
| padded RTN | 334；110 Q8 + 224 BF16；pad=27；BF16 scale | marked/unique=110；fallback=0 |
| padded PTQ W8A8 | 334；110 Q8 + 224 BF16；pad=27 | Q8=110；fallback=0 |
| padded PTQ W8W4A8 | 334；83 Q8 + 27 Q4 + 224 BF16；pad=27 | Q8=83、Q4=27；fallback=0 |

四组输出 embedding shape 都存在；最终三份保留的 runtime 日志分别验证默认 FP16、
PTQ W8A8/BF16 和 PTQ W8W4A8/BF16。scale-build 双向错配与旧 contract GGUF 均真实
exit 1。完整命令、SHA256 和低预算 calibration 指标见
[2026-09-11 实施记录](2026-09-11_vision_quant接口简化与验证记录.md)。

### 0.5 当前限制

- 共享协议已可描述任意视觉 encoder；converter 已有 Qwen3VL/YoutuVL adapter，calibration
  producer 仍只加载 Qwen3VL。
- GPTQ Q8 可部署；GPTQ Q4 仍为只允许 BF16 scale 的 analysis-only artifact。
- 本轮 PTQ E2E 使用 1 sample / `eq_n=1`，只证明协议链路，不代表正式精度结论。
- mtmd 对执行相关字段逐项校验并检查 digest 格式；digest 重算由 Python producer/inspection
  工具完成，C++ 未复制 SHA-256 实现。

## 0A. 旧迁移方案快照（已由第 0 节取代）

本文规定的算法/schema、runtime consumer、converter producer、测试和配对工具现已进入
目标 working tree；`conversion/base.py` 采用语义合并，保留了 rx 独立演进的 SSM conv
Q8 packing。迁移时按当时规格保留了 block-32/FP16/uniform/no-padding 的 Python
CLI 默认值；2026-09-10 已按用户更新的目标改为
block-64/FP16/W8A8/no-padding。

迁移后的 E2E 已用真实 Qwen3.5-35B-A3B checkpoint 验证：四套 target converter 导出均
为 334 tensors，Q8/Q4/BF16 分别为 `83/0/251`、`110/0/224`、`56/27/251`、
`83/27/224`；启用 Q64 与 BF16 scale 的新 CUDA build 中两个目标构建成功，strict helper
CTest 为 1/1 PASS；四套 target-produced GGUF 的 448×448 GPU encode 均成功，v1/v2 graph
nodes 分别为 2155/2182，v2 reserve 和 actual trace 均为 `count=27 uniq_tensors=27`。
最终 mixed-v2 encode 覆盖了 110 个 unique typed strict dispatch，其中 Q8 83 个、
Q4 27 个；Q8/Q4 日志分别确认 `int8xint8`/`int4xint8`，fallback 为 0，两次
padding summary 都是 27/27。旧 `ggml_reex_cuda_*q64_w8a8*` ABI 名继续保留，
但其 stats 已同时覆盖 typed Q8/Q4，并非只统计旧 83 个 W8A8 tensor。
bad dimension、unknown contract 和 wrong scale build 的负例均被明确拒绝。另用
target-produced mixed-v2 构造并实跑了两个结构化畸形 GGUF：将一个同尺寸 BF16 tensor
改为 F16 后，loader 对 `334 tensors / Q8=83 / Q4=27 / BF16=223 / F16=1` 以
dtype contract mismatch（期望 `334/83/27/224/0/0`）退出 1；删除一个 BF16 tensor 后，
loader 对 `333 tensors / Q8=83 / Q4=27 / BF16=223` 以 total-count mismatch 退出 1。
至此本文计划内的 wrong tensor-type/total-count 负向 E2E 缺口已关闭。下文第 1–10 节
仍按迁移前快照叙述，所列“尚未验证”仅记录当时的证据状态。当前 calibration/sidecar
只量化权重；strict Q64 Linear runtime 动态量化激活为 A8，Attention MatMul 仍为浮点。

### 0A.1 固定的源快照指纹

源端 tracked patch 的 `sha256(git diff)` 为
`690a5581a4d1c0a53d338afb54e550b8fe0df220af67295dafeafc4ed80760bf`。
源端 7 个 untracked 文件在归档时的 SHA256 为：

| 文件 | SHA256 |
| --- | --- |
| `tools/reex/reex_vision_precision_contract.h` | `9fe2271830c6d6d09093ac46a9e2ee93ed4a34d2a4acbdfeb67e2ccf76284945` |
| `vision_quant/docs/vision_quant与rx-lm-quant对比.md` | `b12e75b0574bc88ffebe5beb3d6453bca04d4f3857731040f80239c72135e2c0` |
| `vision_quant/q4_0_64.py` | `bc65969b8781c717e4cd91fad0bb8f2c62332a600e3b0e7f33416d47fc22e028` |
| `vision_quant/scripts/check_ab_identity.py` | `4008329a9c638f4bc6869f1c2f0c7b94dfb1b3e27650896336c34c71f224478d` |
| `vision_quant/scripts/derive_paired_sidecar.py` | `28263bb1d365b0bac9ae65d1976b1f942b9852913a6adedb1faf38901b524c7c` |
| `vision_quant/scripts/paired_bootstrap.py` | `b86d3c04c4017b95a048805ccd15ee3514e9268173d7714da43636141f1c9cf9` |
| `vision_quant/tests/test_ablation_tools.py` | `d2e69e411134ec9a1e6a928a9bf957b241e3d31eb77ce5e98abafaa2a5f32ed2` |

### 0A.2 Codex 上下文恢复与旧产物

本次恢复直接读取了两个完整 rollout，而不是只读取仅含用户输入的
`~/.codex/history.jsonl`：

- `01a084f5-407a-7d11-a51f-2082f87c3458`：1233 行 / 3090492 bytes，SHA256
  `10e6a0409d2f5b50c9fe05935e952307769536ea9f4eaad471e3da121839af15`
- `01a08588-db63-7552-a5e4-f7dea3f04f77`：1750 行 / 10383332 bytes，SHA256
  `c7f4c6700905c9b4af2401997e503663268c9ce9c8c0150ae23412efaa98fb9a`

可供新 Codex 直接读取的机器可读语义上下文位于：

`/mnt/data3/runke.zhong/workspace/projects/rx-lm-quant/llama.cpp/vision_quant/docs/vision_quant迁移与接口简化上下文.jsonl`

当前用户产物位于 `llama.cpp/results/ptq4vit_calibration/calib256/`。实读 manifest 显示
它实际使用 64 个样本、block-64/BF16 scale、uniform、padding，格式为
`vision-ptq4vit-q8_0_64-bf16-v2`，包含 110 个量化权重和 4304→4352 维度
metadata。目录名 `calib256` 不等于实际 `max_samples=64`。本产物已于 2026-09-10
完成 448×448 GPU smoke：loader 验证 `110/0/224`，两次 graph 均 padding 27 个
tensor，110 个唯一 Q8 strict dispatch，fallback=0，输出 shape 为 `[2048,196,1]`。
日志位于 `llama.cpp/results/ptq4vit_calibration/calib256/validation/mtmd-gray448-smoke.log`。

2026-09-10T06:02:26.227Z 的历史 assistant 回复中出现了损坏的 `cd` 路径、乱码
`MMPROJ` 和非 `.gguf` 后缀；该段命令已废弃，不得复用。正确仓库路径是
`/mnt/data3/runke.zhong/workspace/projects/rx-lm-quant/llama.cpp`，`MMPROJ` 必须指向实际
导出的 `.gguf`。

### 0A.3 当时实现与需求

| 维度 | 当前 rx working tree | 2026-09-10 最新目标 | 状态 |
| --- | --- | --- | --- |
| runtime Q64 | `GGML_USE_REEX_Q64=ON` 默认编译 block-64 类型与 kernel | 保留 | 已实现 |
| calibration 默认 | block-64/FP16/W8A8/no-padding | 同左 | 已实现 |
| 校准策略 | 公开 `w8a8` / `w8w4a8`；旧 `--precision-plan` 隐藏兼容 | 只向用户暴露两个 mode | 已实现 |
| GGUF 导出 | mode + padding，或从 sidecar 自动推导；旧 contract flag 隐藏兼容 | 公开接口不让用户选 v1/v2 | 已实现 |
| padding | `--vision-quant-pad` 显式开关 | 默认不 pad，传 flag 时对齐 | 已实现 |
| 其他模式 | 未作为本链路的可部署公开模式 | `w4a4` / `w8a16` 延后 | 不在本阶段 |

`-DGGML_USE_REEX_Q64=ON` 是 runtime 编译能力开关，不会改写 Python
`vision_quant.cli calibrate` 的 `--block-size` 默认值；该 Python 默认值现也已独立改为 64。

4304→4352 补零作用于 `ffn_down` 的输入维，也就是权重的输入列；它与
前一层的输出通道数等价，但不应笼统称为“网络层输出维对齐”。当前
`Q4_0_64` 权重路径与动态 A8 激活相乘，所以 `W8W4A8` 中的 A 是 A8，不是
A4。

### 0A.4 旧公开接口简化方案

当前 CLI 对用户暴露 `--vision-quant-mode {w8a8,w8w4a8}` 和
`--vision-quant-pad`。默认不 padding；传入 flag 时，由视觉架构 adapter 为选中且未对齐的
可量化 Linear 局部补齐输入列和 MatMul 激活。converter 在提供 sidecar 时可以完全省略 mode，
直接从 format 和 padding metadata 推导 contract。为避免破坏已有 GGUF，
converter/runtime 内部仍按物理布局映射到现有 contract ID：

| 公开模式 | padding | 内部兼容 contract | 权重布局 |
| --- | --- | --- | --- |
| `w8a8` | 关 | `w8a8-bf16-v1` | 83 Q8；27 个 `ffn_down` 保持 BF16 |
| `w8a8` | 开 | `w8a8-bf16-v2` | 110 Q8；`ffn_down` 补零后 Q8 |
| `w8w4a8` | 关 | `w8w4a8-bf16-v1` | 56 Q8 + 27 Q4；`ffn_down` 保持 BF16 |
| `w8w4a8` | 开 | `w8w4a8-bf16-v2` | 83 Q8 + 27 Q4；`ffn_down` 补零后 Q8 |

因此在 padding 关闭时，`W8A8` / `W8W4A8` 只是策略简称，不表示每个权重都
是 W8/W4。实现采用了最保守的兼容方案：只简化公开 CLI，保留旧
metadata/runtime reader；旧 `--vision-quant-contract`、`--precision-plan` 和
`--pad-ffn-down/--no-pad-ffn-down` 仍可解析，但从 help 隐藏。W8W4A8 和 padding
继续要求 block-64/BF16 scale，不会把默认 FP16 静默改为 BF16。

公开 flag 已通用化，但当前 adapter/runtime 的实际 padding 支持仍是 Qwen3.5 的 27 个
`ffn_down` 4304→4352。其他视觉编码器需要实现各自的可量化算子分类、逐 tensor
对齐 plan 和 runtime graph 补齐；参数改名不等同于已完成所有视觉编码器支持。

### 0A.5 当时已完成与剩余 DoD

- 已完成：calibration block-64/FP16/W8A8/no-padding 默认、公开 mode + padding、sidecar 自动
  contract 推导、旧参数隐藏兼容和针对性正反例。
- 已完成：Python `138 passed`、Ruff 通过；无 contract 参数的真实 W8A8 sidecar 导出与
  旧 GGUF 逐字节一致，对应 artifact smoke 为 110 Q8 dispatch、27 padding、fallback=0。
- 剩余：如果要替换 GGUF metadata ID，必须另立 schema 迁移任务；当前不需要该变更。
- 剩余：需要重跑 W8A8/W8W4A8 × padding 开/关的四组真实导出与 encode，才能将
  新公开接口的全矩阵状态写为 E2E 完成。
- 本阶段不实现 `w4a4` 或 `w8a16`。

本文以 Git 提交、工作树 diff 和源码行为为依据，说明 `aimet_rx` 当前未提交的 ViT
mixed precision / `ffn_down` padding / v2 contract 实现，相对 `rx-lm-quant` 当前主线多了
什么，以及如何在不覆盖 rx 后续演进的前提下完成迁移。

## 1. Git 基线

| 角色 | 仓库与分支 | 基线 | 工作树状态 |
| --- | --- | --- | --- |
| 源端 | `aimet_rx` / `zrk` | `965afe67623aa27e69c8fb9ad89c29f9d981241e` | dirty；本文范围内 22 个 tracked 文件修改（`+1563/-125`）和 7 个 untracked 文件 |
| 目标端 | `rx-lm-quant` / `main` | `8f1d8c4ccffd6cc8706ce56f19f55bcde1370e59` | tracked 文件干净；未跟踪构建目录 `cuda_bf16scale_fa_vision_q64/` 不参与比较 |

重要限制：源端的 mixed/v2 能力还不属于一个可引用的 Git commit。本文比较的是
“aimet 上述 HEAD + 当前 working tree”与“rx 上述 HEAD”，不是两个已提交 revision 的
稳定差异。迁移前应先固定源端补丁或提交，否则后续工作树变化会使本文失效。

两边 HEAD 的 `llama.cpp/vision_quant` tree ID 都是
`858c9946eb2555e207529de0e7eeab25ec9eae94`。因此 `vision_quant/` 内的当前差异可以归因于
aimet 工作树改动，而不是两条历史分支原先就有不同实现。

### 1.1 核验方法

使用的事实来源包括：

- `git status --short`：固定 tracked / untracked 边界
- `git diff --stat`、`git diff --name-status`、`git diff`：读取 aimet 当前候选补丁
- `git rev-parse HEAD:<path>`：比较修改前 Git blob
- `git hash-object <path>`：比较两边当前底层 Q64 实现
- `git ls-files`：识别 rx 已发生的测试目录迁移

构建目录、`__pycache__` 和其他生成文件不参与源码差异。本文没有把工作树文件存在、测试
代码存在或静态源码可达性，等同于构建或端到端运行已经通过。

## 2. 结论

在本文检查范围和上述工作树快照内，aimet 的 ViT 量化链路是 rx 当前能力的功能扩展，
但不是可直接覆盖到 rx 的整文件超集。

rx 当前已有：

- uniform `Q8_0` / `Q8_0_64` PTQ4ViT 校准和 fake quant
- Vision GPTQ `Q8_0_64` / `Q4_0_64` sidecar 生成
- `w8a8-bf16-v1` strict converter / loader contract
- 通用 `Q4_0_64` 的 GGML 类型、CPU/CUDA kernel、Python packing 和 GGUF 类型

aimet 工作树新增的是：

- 将 rx 已有的 `Q4_0_64` 基础设施接入 ViT PTQ4ViT mixed plan
- 将 27 个 `ffn_down` 权重输入宽从 4304 精确补零到 4352
- `w8a8-bf16-v1/v2`、`w8w4a8-bf16-v1/v2` 四套 GGUF contract
- mixed sidecar 的逐 tensor format、Q4/Q8 直接 packing 和严格计数
- mtmd 对 mixed/v2 metadata、tensor type 和 graph padding 的校验与执行
- paired sidecar、A/B identity 和 paired bootstrap 工具

因此，迁移不包含“新增 Q4_0_64 类型或 kernel”。迁移对象是 ViT 算法、artifact、converter
和 mtmd 接线。`conversion/base.py` 与 rx 的新测试目录结构已经独立演进，必须语义合并，
不能整文件复制。

## 3. Git 差异清单

### 3.1 aimet 当前新增文件

除本文外，当前候选实现新增 6 个文件：

| 文件 | 作用 | 迁移处理 |
| --- | --- | --- |
| [`q4_0_64.py`](../q4_0_64.py) | ViT Q4 fake quant、PTQSL scale 搜索和 packing；复用 `llm_quant.gptq.q4_0_64` | 新增到 rx |
| [`derive_paired_sidecar.py`](../scripts/derive_paired_sidecar.py) | 从 padded mixed sidecar 删除 27 个 `ffn_down` | 核心部署完成后再迁 |
| [`check_ab_identity.py`](../scripts/check_ab_identity.py) | sidecar / GGUF A/B identity 检查 | 核心部署完成后再迁 |
| [`paired_bootstrap.py`](../scripts/paired_bootstrap.py) | 配对评测 bootstrap | 核心部署完成后再迁 |
| [`test_ablation_tools.py`](../tests/test_ablation_tools.py) | 上述消融工具的离线测试 | 与工具一起迁 |
| `reex_vision_precision_contract.h` | 旧 C++ strict tensor-name/type 分类 helper | 后续 plan migration 已删除 |

### 3.2 aimet 当前修改文件

| 层次 | 文件 |
| --- | --- |
| 算法与 artifact | `vision_quant/config.py`、`methods/ptq4vit.py`、`calibration.py`、`sidecar.py`、`gptq.py` |
| CLI 与诊断 | `vision_quant/cli.py`、`benchmark.py` |
| Converter | `vision_quant/gguf_adapter.py`、`conversion/base.py`、`conversion/qwen3vl.py`、`convert_hf_to_gguf.py` |
| Runtime | `tools/mtmd/clip.cpp`、`clip-model.h`、`clip-graph.h`、`tools/mtmd/CMakeLists.txt` |
| 测试 | `vision_quant/tests/test_vision_quant.py`、`test_vision_gptq.py`；源端 C++ 增量位于旧 `tests/` 根目录，目标端迁入 `tests/reex/CMakeLists.txt` 与 `tests/reex/src/test-reex-q64-strict-dispatch.cpp` |
| 文档 | `vision_quant/README.md`、`vision_quant/docs/PTQ4ViT算法与实现说明.md`、`docs/reex/OUR_CHANGES.md` |

`Vision_GPTQ算法与实现说明.md` 和 `README_en.md` 当前未修改。前者仍可作为两边共同的
GPTQ 基础说明；后者没有同步 mixed/v2，不能作为完整迁移来源。

### 3.3 可按补丁迁移与必须语义合并

多数关键文件在 aimet 修改前与 rx 当前 HEAD 使用同一 blob，包括全部
`vision_quant` tracked 文件、`conversion/qwen3vl.py`、`convert_hf_to_gguf.py`、
`tools/mtmd/CMakeLists.txt` 和三个 `clip*` 文件。它们可以按 aimet hunk 为起点迁移，但仍需
逐项审查，不能用当前整文件覆盖目标树。

以下位置必须特别处理：

- `conversion/base.py`：两边 HEAD blob 已不同。rx 已加入新的 SSM conv Q8 packing；只合并
  vision contract 状态、Q4/Q8 packing、严格 tensor-count 和完整消费检查，保留 rx 现有逻辑。
- 源端 `tests/CMakeLists.txt`：rx 已重组 REEX 测试目录，迁移时按目标树的
  `tests/reex/CMakeLists.txt` 添加 include/target 接线。
- strict-dispatch 测试：aimet 修改前的同名 source test 与 rx 当前
  `tests/reex/src/test-reex-q64-strict-dispatch.cpp` blob 同为 `f665c42...`。迁移的是 aimet 的
  84 行增量，目标路径必须使用 rx 的 `tests/reex/src/`，不得恢复旧目录。
- `docs/reex/OUR_CHANGES.md`：只移植 ViT contract 相关段落，不带 aimet 工作树里的无关文档
  清理。

## 4. Q4_0_64 的实际边界

rx 已经有 `Q4_0_64`，本次无需迁移底层量化格式：

- `GGML_TYPE_Q4_0_64 = 516`
- 每 64 个权重一组，64 个 signed int4 加一个 16-bit scale
- CPU 已注册 `Q4_0_64 x Q8_0_64` vec-dot
- CUDA 已有 MMQ/MMVQ、反量化和 get-rows 路径
- `llm_quant/gptq/q4_0_64.py` 已有 quantize/dequantize/packing
- `gguf-py` 已有类型 ID、block size 和参考量化

以下核心文件在两边当前工作树中的 Git blob 相同：

`llm_quant/gptq/q4_0_64.py`、`llm_quant/tests/test_q4_0_64.py`、
`ggml/include/reex/ggml-reex-q64-common.h`、`ggml/src/ggml-reex-q64.c`、
`ggml/src/ggml-cpu/reex/reex_q64_quants.c`、CUDA Q4 MMQ/vec-dot 文件和
`gguf-py/gguf/quants.py`。

构建侧 `GGML_USE_REEX_Q64` 默认是 `ON`，但 `GGML_REEX_BF16_SCALE` 默认是 `OFF`。
四套 strict BF16 contract 的部署构建必须显式使用 `GGML_REEX_BF16_SCALE=ON`；FP16-scale
和 BF16-scale Q64 文件不能仅凭相同的 16-bit 字段大小视为可互用。

## 5. 行为差异

### 5.1 默认校准配置

| 项 | rx 当前 | aimet 工作树 |
| --- | --- | --- |
| `block_size` | 32 | 64 |
| `scale_dtype` | `fp16` | `fp16` |
| `precision_plan` | 无 | `uniform-q8` |
| `pad_ffn_down` | 无 | dataclass 默认 `True`；CLI 未显式指定时 uniform block-64 为 `True`、mixed 为 `False` |

aimet 默认命令不会生成 BF16 v2 sidecar。其实际组合是 block-64、FP16 scale、uniform、
padding 开启；格式选择会回落到 legacy `vision-ptq4vit-q8_0_64`、manifest `version=1`，
同时权重和 metadata 又包含 padded `ffn_down`。

这是需要在迁移时修正的源端风险，不应照搬为 rx 默认行为。当前尚未对该 FP16 padded
组合做负向端到端验证，本文不宣称它能形成可部署 contract。目标实现建议：

- 保持 rx 原有 block-32 / FP16 默认行为（迁移时的历史决策；最新目标已由第 0.3 节覆盖）
- mixed 和 v2 仅通过显式参数启用
- `pad_ffn_down=True` 时要求 block-64 + BF16，使 padded uniform 产物明确落到 v2 schema
- 不允许产生“legacy schema + padding metadata”的新组合

### 5.2 权重分类和 padding

rx 当前对 `mlp.linear_fc2` 返回 `input_width_not_q8_0_aligned`，保持 F16。aimet 新实现将
权重按 attention、`ffn_up`、`ffn_down`、merger 分类：

- uniform：attention、`ffn_up`、merger 使用 Q8；启用 v2 时 `ffn_down` 4304→4352 后使用
  `Q8_0_64`
- mixed：attention、merger 使用 `Q8_0_64`，`ffn_up` 使用 `Q4_0_64`
- mixed 未 padding时 `ffn_down` 留在 BF16；显式启用 mixed v2 时补齐后使用 `Q8_0_64`
- 校准 moments/Hessian 与权重同步补齐；注入 HF 模型做 feature/benchmark 时裁回 4304
- GGUF runtime 保留 4352 权重，由 mtmd 在 graph 中把 4304 激活补零到 4352

补齐列必须为精确零，且只能作用于 Qwen3.5 视觉 block 0-26 的 `linear_fc2`。

### 5.3 Sidecar schema

aimet 新增两个 PTQ4ViT schema：

| format | manifest | 含义 |
| --- | ---: | --- |
| `vision-ptq4vit-q8_0_64-bf16-v2` | 2 | uniform Q8、BF16 scale、包含 padded `ffn_down` |
| `vision-ptq4vit-mixed-q8_q4_0_64-bf16-v2` | 2 | 逐 tensor 记录 `Q8_0_64` / `Q4_0_64`；是否 padding 由 metadata 判断 |

mixed schema 无论是否包含 padded `ffn_down`，format 和 manifest version 都是 2。所谓
contract-v1 paired sidecar 并不是 schema v1，而是删除 27 个 padded `ffn_down` 后得到的
“mixed schema-v2、`w8w4a8-bf16-v1` contract-compatible sidecar”。

sidecar 还新增或加强以下约束：

- `vision_ffn_down_original_input_dim=4304`
- `vision_ffn_down_padded_input_dim=4352`
- mixed 每个 tensor 必须有 format，且最后一维能被 64 整除
- weight/scale/tensor descriptor 必须同键、同 shape，hash 和 source identity 必须匹配
- converter 必须消费所有 sidecar tensor

### 5.4 GPTQ

两边都能生成 `Q8_0_64` 或 `Q4_0_64` GPTQ sidecar。Q8 BF16 sidecar 可用于
`w8a8-bf16-v1`；两边 converter 当前都不支持把 GPTQ Q4 sidecar 导出成 Vision GGUF，
因此 GPTQ Q4 仍是 sidecar-only，不能算 mixed GGUF 部署能力。

aimet 的实际新增行为是：

- GPTQ target method 显式设置 `pad_ffn_down=False`
- `CalibrationResult` 补充逐 tensor `formats`
- `linear_fc2` 在分类阶段被跳过

`gptq.py` 中“targets 内存在 `linear_fc2.in_features == 4304` 就报错”的保护，在正常 runner
路径不可达，因为 target 收集前已经排除了未 padding 的 `linear_fc2`。迁移时应保持
GPTQ 不 padding并删除该不可达分支；若产品要求显式报错，应把检查移到 target 过滤之前并
补回归测试，不能照搬后声称现有路径会报错。

`test_vision_gptq.py` 原本已经覆盖 Q4 format 和 method。aimet 新增的 12 行测试实际验证
`pad_ffn_down=False` 且 `linear_fc2` 不进入 targets。

### 5.5 Converter 与 runtime

Converter 完整链路涉及：

- [`gguf_adapter.py`](../gguf_adapter.py)：contract 分类、mixed tensor format、Q4/Q8 packing
- [`conversion/base.py`](../../conversion/base.py)：mixed 状态、严格 tensor count、packed bytes
  写入和 sidecar 完整消费
- [`conversion/qwen3vl.py`](../../conversion/qwen3vl.py)：按 contract 分配 Q4/Q8/BF16，写
  padding metadata，无 sidecar 的 uniform v2 做 RTN padding
- [`convert_hf_to_gguf.py`](../../convert_hf_to_gguf.py)：开放四个 contract CLI choice

Runtime 完整链路涉及：

- `reex_vision_precision_contract.h`（后续已删除）：当时按 GGUF
  tensor name 计算预期类型
- [`clip.cpp`](../../tools/mtmd/clip.cpp)：读取 contract/维度 metadata，校验名称、类型、数量和
  shape，在 graph 中执行 padding
- [`clip-model.h`](../../tools/mtmd/clip-model.h) 与
  [`clip-graph.h`](../../tools/mtmd/clip-graph.h)：传递 padding 状态和 trace 生命周期
- [`tools/mtmd/CMakeLists.txt`](../../tools/mtmd/CMakeLists.txt)：注册 helper 与 include path

rx 当前只接受 `w8a8-bf16-v1`。aimet 接受四套 strict contract；mixed v1/v2 都必须提供
PTQ4ViT mixed sidecar，无 sidecar RTN 只适用于 uniform v1/v2。

## 6. Artifact 兼容矩阵

下表中的“支持”仅表示源码中的 schema/contract 路径存在；真实导出和 mtmd encode 仍需按
第 9 节完成端到端验证。

| Sidecar / 产物 | Schema | 要求的 GGUF contract | aimet 当前 | rx 当前 | 说明 |
| --- | ---: | --- | --- | --- | --- |
| PTQ4ViT `Q8_0` / FP16，block-32 | v1 | 无 strict contract | 支持 legacy 导出 | 支持 legacy 导出 | rx 默认产物，不等于 `w8a8-bf16-v1` |
| PTQ4ViT `Q8_0_64` / FP16，未 padding | v1 | 无 strict contract | 支持 legacy 导出 | 支持 legacy 导出 | 需要 FP16-scale runtime build |
| PTQ4ViT `Q8_0_64` / BF16，未 padding | v1 | `w8a8-bf16-v1` | 支持 | 支持 | 可严格互导的 PTQ4ViT v1 格式 |
| aimet 默认 FP16 + padded `ffn_down` | v1 + padding metadata | 无有效 strict BF16 contract | 风险，待负向 E2E | 不支持该组合 | 不作为迁移目标 |
| PTQ4ViT uniform BF16 padded | v2 | `w8a8-bf16-v2` | 支持 | 不识别 | 110 Q8 + 224 BF16 |
| PTQ4ViT mixed、未 padding | v2 | `w8w4a8-bf16-v1` | 支持 | 不识别 | schema 是 v2，GGUF contract 是 v1 |
| PTQ4ViT mixed、padded | v2 | `w8w4a8-bf16-v2` | 支持 | 不识别 | 83 Q8 + 27 Q4 + 224 BF16 |
| GPTQ `Q8_0_64` / BF16 | v1 | `w8a8-bf16-v1` | 支持 | 支持 | 83 Q8 + 251 BF16 |
| GPTQ `Q4_0_64` / BF16 | v1 | 无可用 Vision GGUF contract | converter 拒绝 | converter 拒绝 | sidecar-only |

所有 strict BF16 GGUF 都要求 runtime 使用 `GGML_REEX_BF16_SCALE=ON` 构建。迁移前，只有
rx 生成的 BF16 `Q8_0_64` v1 PTQ4ViT/GPTQ sidecar 可以交给 aimet converter 按
`w8a8-bf16-v1` 导出；rx 默认 block-32/FP16 sidecar 不能用于该 strict contract。

四套 Qwen3.5-35B-A3B contract 的当前硬编码 tensor 计数为：

| Contract | Q8_0_64 | Q4_0_64 | BF16 |
| --- | ---: | ---: | ---: |
| `w8a8-bf16-v1` | 83 | 0 | 251 |
| `w8a8-bf16-v2` | 110 | 0 | 224 |
| `w8w4a8-bf16-v1` | 56 | 27 | 251 |
| `w8w4a8-bf16-v2` | 83 | 27 | 224 |

这些数字同时存在于 converter/runtime 严格校验中，但本文尚未从真实 mmproj 重新点数。

## 7. 完整迁移范围

### 7.1 不迁移

以下能力 rx 已有，不应重复搬运：

- GGML/GGUF `Q4_0_64`、`Q8_0_64` type ID 和 block layout
- Q64 CPU/CUDA quantize、dequantize、MMQ/MMVQ kernel
- `llm_quant.gptq.q4_0_64` packing
- 原有 Vision GPTQ Q4/Q8 sidecar 能力
- 现有 `w8a8-bf16-v1` contract

### 7.2 必须迁移并适配

| 阶段 | 文件 |
| --- | --- |
| 算法/schema | `vision_quant/q4_0_64.py`、`config.py`、`methods/ptq4vit.py`、`calibration.py`、`sidecar.py`、`gptq.py`、`benchmark.py`、`cli.py` |
| Python 测试 | `vision_quant/tests/test_vision_quant.py`、`test_vision_gptq.py` |
| Loader | `tools/reex/reex_vision_precision_contract.h`、`tools/mtmd/CMakeLists.txt`、`clip.cpp`、`clip-model.h`、`clip-graph.h` |
| C++ 测试 | 目标树的 `tests/reex/CMakeLists.txt`、`tests/reex/src/test-reex-q64-strict-dispatch.cpp` |
| Converter | `vision_quant/gguf_adapter.py`、`conversion/base.py`、`conversion/qwen3vl.py`、`convert_hf_to_gguf.py` |
| 消融工具 | `vision_quant/scripts/derive_paired_sidecar.py`、`check_ab_identity.py`、`paired_bootstrap.py`、`tests/test_ablation_tools.py` |
| 文档 | `vision_quant/README.md`、`docs/PTQ4ViT算法与实现说明.md`、`README_en.md`、`docs/reex/OUR_CHANGES.md`、本文 |

## 8. 迁移顺序与完成标准

### 8.1 阶段 0：固定源补丁和目标行为

决策：

- 记录或提交 aimet 当前候选补丁，后续不以漂移的 dirty tree 为来源
- rx 保持 block-32 / FP16 默认（迁移时的历史决策；最新目标已由第 0.3 节覆盖）；
  mixed、padding 和 v2 均显式启用
- padding 只允许 block-64 + BF16，不引入 legacy schema + padding 的新组合
- mixed sidecar 的既有 schema/version 保持不变，避免破坏 aimet artifact 兼容性
- GPTQ 保持不 padding；删除不可达 guard，或前移检查并添加可达测试

DoD：旧 rx CLI、旧 sidecar、legacy 导出和 `w8a8-bf16-v1` 行为没有变化；新增行为都有显式
开关和负向参数测试。

### 8.2 阶段 1：算法与 sidecar schema

迁移 ViT Q4 adapter、precision plan、4304→4352 padding、per-tensor format、schema 校验和
Python 测试。此阶段不修改底层 GGML/CUDA Q4 实现。

DoD：

- uniform/mixed、padded/unpadded 分类和 tensor format 测试通过
- padding 新增的 48 列逐元素为零，HF 注入时准确裁回 4304
- schema version、metadata、shape、hash、source identity 和完整消费的正反例通过
- rx 原有 block-32 / FP16 路径结果不变

### 8.3 阶段 2：先迁 runtime consumer

先让 rx mtmd 能严格识别四套 contract，再开放 converter producer。新增 contract helper，
合并 `clip*` 和 mtmd CMake；将 aimet strict-dispatch 的 84 行增量应用到 rx 已迁移的
`tests/reex/src/test-reex-q64-strict-dispatch.cpp`。

DoD：

- `GGML_USE_REEX_Q64=ON`、`GGML_REEX_BF16_SCALE=ON` 构建成功
- 四套 contract 的 metadata、名称、type、shape 和数量正例通过
- 未知 contract、错误维度、错误 type/数量和错误 scale build 明确拒绝
- v2 graph 只对 27 个 `ffn_down` 执行 4304→4352 padding
- v1 Q8 旧模型仍可加载

### 8.4 阶段 3：迁 converter producer

迁移 adapter、Qwen3VL mapping、CLI choice，并把 `conversion/base.py` 的相关 hunk 手工合入
rx 当前版本。不得覆盖 rx 的 SSM conv Q8 packing。

DoD：

- 四套 contract 分别得到 `83/0/251`、`110/0/224`、`56/27/251`、`83/27/224`
  的 Q8/Q4/BF16 计数
- sidecar Q4/Q8 packed bytes 与 Python reference 完全一致
- sidecar 所有 tensor 被消费，遗漏、多余或错误 format 立即失败
- mixed contract 无 sidecar 明确拒绝；uniform v1/v2 的 RTN 路径按设计工作
- converter 产物可被阶段 2 的 rx mtmd 加载

### 8.5 阶段 4：端到端验证和工具

对四套 strict GGUF 各执行真实 Qwen3.5-35B-A3B mmproj 导出和 mtmd encode；确认 CUDA
strict dispatch 没有静默 fallback。核心部署链路通过后，再迁 paired sidecar、identity、
bootstrap 工具和中英文文档。

DoD：

- 四套 GGUF 均完成真实导出、加载和图执行
- v2 padding 次数、tensor 名和输入输出维度符合预期
- Q4 `ffn_up` 与 Q8 attention/merger 命中预期 CUDA dispatch
- A/B identity 检查和 paired bootstrap 测试通过
- README、算法说明、`OUR_CHANGES.md` 与实际 CLI/schema 一致

## 9. 验证命令与门禁

迁移实施时至少执行：

```bash
python -m pytest \
  vision_quant/tests/test_vision_quant.py \
  vision_quant/tests/test_vision_gptq.py \
  vision_quant/tests/test_ablation_tools.py

cmake -S . -B build-vision-contract \
  -DGGML_CUDA=ON \
  -DGGML_USE_REEX_Q64=ON \
  -DGGML_REEX_BF16_SCALE=ON
cmake --build build-vision-contract --target test-reex-q64-strict-dispatch llama-mtmd-debug -j
ctest --test-dir build-vision-contract -R reex-q64-strict-dispatch --output-on-failure
```

真实模型门禁还必须覆盖：

- 四套 contract 的 GGUF tensor type/count 检查
- v1/v2、uniform/mixed 的正向 encode
- 错误 contract、metadata、shape、scale build 的负向加载
- v2 的 27 个 padding 和 mixed Q4 strict dispatch 统计
- 旧 `w8a8-bf16-v1` artifact 的向后兼容

仅 Python 单测或 C++ helper 单测通过，不能宣称迁 converter/runtime 迁移完成。

## 10. 已知风险与未验证项

- aimet 源实现未提交；迁移前必须先固定补丁来源。
- aimet 默认 FP16 + padding 组合没有形成明确 strict contract，需在目标实现中禁止，并补负向
  E2E。
- `conversion/base.py` 和 rx 测试目录已独立演进，机械覆盖会产生回归。
- BF16 Q64 scale 是编译期全局解释；错误 build 不能靠 GGUF block 大小自动识别。
- 83/110/56/27/224/251/334 等数量绑定当前 27-layer Qwen3.5 视觉模型，不能直接泛化。
- GPTQ Q4 只生成 sidecar，当前没有 Vision GGUF 导出合同。
- C++ helper 测试不能替代真实 GGUF loader、graph padding 和 CUDA dispatch 验证。
- 本文完成了 Git/source 静态核验，但尚未重新构建、生成四套 GGUF 或运行 mtmd encode。

在第 8、9 节门禁全部产生实际日志前，状态应写为“迁移规格已明确”，不能写为“迁移已完成”。
