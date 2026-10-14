# Vision GPTQ 算法与实现说明

日期：2026-08-27

状态：Qwen3.5 Vision 的 Q8_0_64 / Q4_0_64 GPTQ 校准已实现；Q8 已接入 strict GGUF 导出，Q4 当前只产出校准 sidecar

## 1. 结论与实现边界

当前实现把 GPTQ 用于 Qwen3.5 Vision 编码器中的 Linear 权重校准。它解决的问题是：

> 给定少量代表性图片，利用真实视觉激活构造每个 Linear 的输入 Hessian，在固定的 Q8_0_64 或 Q4_0_64 物理量化网格上，逐列量化权重并补偿量化误差，使量化前后的 Linear 输出尽量接近。

这里的 GPTQ 是 weight-only 权重优化，不是对整个 Vision 计算图做静态 activation calibration。

| 项目 | 当前实现 |
|---|---|
| 权重格式 | Q8_0_64、Q4_0_64 |
| 权重 group size | 64，沿 Linear 的输入维 K 分组 |
| 权重 scale | 每个输出行、每 64 个权重一个 BF16 scale |
| Hessian 输入 | 默认使用动态 A8 group-64 quantize/dequantize 后的 Linear 输入 |
| 校准顺序 | Transformer block-sequential |
| Attention 动态 Q/K/V | 不属于 GPTQ；由 Attention/runtime 路径单独处理 |
| Softmax、Norm、GELU、Residual | 不由 GPTQ 量化 |
| 产物 | 反量化权重、BF16 scales、manifest 和统计信息 |
| Q8 GGUF | 已有 strict GPTQ W8A8/BF16 导出入口 |
| Q4 GGUF | 尚未接入 Vision converter 和 strict runtime contract |

需要特别区分两件事：

1. <code>--hessian-input a8</code> 只是在校准期间用 A8 QDQ 激活构造 Hessian，使 Hessian 更接近未来 W4A8/W8A8 的运行时输入分布。
2. 它不会生成静态 activation scale，也不会修改 Attention 内部 Q/K/V 的动态量化算法。

## 2. 端到端校准流程

当前命令的主调用链如下：

~~~text
python -m vision_quant.cli gptq-calibrate
  |
  +-- load_calibration_manifest()
  |     校验图片路径、样本 id 和可选 SHA256
  |
  +-- prepare_calibration_batches()
  |     使用 checkpoint 自带的 AutoImageProcessor
  |     生成 pixel_values 和 image_grid_thw
  |
  +-- load_qwen35_vision_model()
  |     只加载 model.visual.*，不加载文本 decoder
  |
  +-- VisionGPTQRunner.calibrate()
  |     |
  |     +-- 收集未量化参考模型的 post-merger teacher features
  |     +-- 选择 83 个可部署 Linear
  |     +-- 按 27 个 Transformer block + merger 顺序校准
  |     |     +-- 捕获当前组各 Linear 输入
  |     |     +-- A8 QDQ、token 采样、按图片归一化
  |     |     +-- 累计完整 K x K Hessian
  |     |     +-- GPTQ 逐列求解并写回反量化权重
  |     |     +-- 已量化上游参与后续 block 前向
  |     |
  |     +-- 比较最终 merger features 与 teacher
  |     +-- 恢复调用者传入模型的原始权重
  |
  +-- write_vision_sidecar()
        写入 dequant weights、BF16 scales、manifest 和哈希
~~~

GPTQ 求解本身不使用 post-merger teacher feature 作为优化损失。Teacher 来自校准前的未量化模型，计算 dtype 由 <code>--dtype</code> 决定，默认是 BF16。Teacher 只用于全部权重量化后的特征重建诊断；实际 GPTQ 优化依据是每个 Linear 输入形成的 Hessian。

## 3. 校准对象

### 3.1 Linear 定义

对一个 Linear：

\[
Y = XW^\mathsf{T} + b
\]

其中：

- \(X \in \mathbb{R}^{N\times K}\)：校准图片产生的 token 输入；
- \(W \in \mathbb{R}^{O\times K}\)：待量化权重；
- \(N\)：捕获的 token row 数；
- \(K\)：Linear 输入宽度；
- \(O\)：Linear 输出宽度。

权重 group 沿 \(K\) 维划分。每个输出行的连续 64 个权重共享一个 scale，因此 scale 形状为：

\[
[O, K/64]
\]

### 3.2 Qwen3.5 Vision 白名单

当前目标模块为：

- <code>blocks.*.attn.qkv</code>
- <code>blocks.*.attn.proj</code>
- <code>blocks.*.mlp.linear_fc1</code>
- <code>merger.linear_fc1</code>
- <code>merger.linear_fc2</code>

真实 Qwen3.5 Vision 拓扑在默认 no-padding 下共有：

\[
27\times 3 + 2 = 83
\]

个目标权重，并划分为 28 个顺序校准组。启用 <code>--vision-quant-pad</code> 后，Qwen 命名且
输入宽度未对齐的 Linear（例如 <code>blocks.*.mlp.linear_fc2.weight</code> 的 \(K=4304\)）
也进入目标集合，存储输入宽度补到下一个 64 倍数；可部署的 Q8 plan sidecar 的
<code>logical_shape</code> 仍记录原始形状，<code>stored_shape</code> 记录补齐后的形状。

- 27 个 Transformer block；
- 1 个 merger。

默认 no-padding 时，<code>blocks.*.mlp.linear_fc2.weight</code> 的输入宽度
\(K=4304\) 不能被 64 整除，因此不进入 Q64 GPTQ 目标集合；启用
<code>--vision-quant-pad</code> 后该类 Qwen 命名 Linear 会以补齐后的物理宽度进入
目标集合。Bias、Norm、patch embedding、position embedding 和其他非白名单张量仍不由
GPTQ 处理。

## 4. Vision 校准数据

### 4.1 Manifest

校准输入是 JSONL，每行描述一张图片：

~~~json
{"id":"image-0000","image":"/absolute/path/example.jpg","sha256":"..."}
~~~

加载时会检查：

- <code>id</code> 非空且唯一；
- 图片存在；
- 相对路径相对 manifest 文件所在目录解析；
- 若记录了 SHA256，则重新计算并校验。

可以用 CLI 生成带哈希的 manifest：

~~~bash
cd /path/to/llama.cpp  # 仓库根目录

python -m vision_quant.cli make-manifest \
  --output /path/to/calibration.jsonl \
  /path/to/calibration-images/*.jpg
~~~

### 4.2 Vision 预处理

每张图片通过 checkpoint 自带的 <code>AutoImageProcessor</code> 做 Qwen3.5 动态分辨率预处理，产生：

| 字段 | 含义 |
|---|---|
| <code>pixel_values</code> | Vision 模型输入 |
| <code>image_grid_thw</code> | 时间、高、宽 patch 网格 |
| <code>vision_tokens</code> | manifest 中记录的 \(t\times h\times w\) 总数 |

模型前向接口为：

~~~python
model(
    hidden_states=batch["pixel_values"],
    grid_thw=batch["image_grid_thw"],
)
~~~

GPTQ 不需要分类标签，也不需要文本 prompt。校准集应优先覆盖真实业务中的图片内容、长宽比和分辨率分布，而不是只追求图片数量。

## 5. Linear 输入如何变成 Hessian

### 5.1 Flatten 为 token rows

forward pre-hook 捕获每个目标 Linear 的第一个输入张量，并把除最后一维以外的维度全部展平：

\[
X_{\mathrm{raw}}
=
\operatorname{reshape}(x,[-1,K])
\]

因此 batch、图片网格和 token 维最终都表现为 Hessian 的样本行。

### 5.2 每图 token 限额

若某张图在某个 Linear 上产生的 row 数超过 <code>max_tokens_per_image</code>，实现使用等距索引从首行到末行确定性采样：

~~~python
indices = linspace(0, n_rows - 1, steps=max_tokens_per_image).round()
~~~

默认每张图、每个 Linear 最多使用 4096 rows。这里不是随机抽样，因此相同模型、manifest 和参数下，token 选择可复现。

### 5.3 默认 A8 QDQ Hessian 输入

默认 <code>hessian_input="a8"</code>。每个 token row 沿 \(K\) 维按 64 元素分组，对输入执行动态对称 Q8_0_64 QDQ：

\[
s_{x,n,g}
=
\operatorname{BF16}\left(
\frac{\max_{j\in g}|x_{n,j}|}{127}
\right)
\]

\[
q_{x,n,j}
=
\operatorname{clip}
\left(
\operatorname{round}_{\mathrm{away\ from\ zero}}
\left(\frac{x_{n,j}}{s_{x,n,g}}\right),
-127,127
\right)
\]

\[
\hat{x}_{n,j}=q_{x,n,j}s_{x,n,g}
\]

随后使用 \(\hat X\) 而不是原始 \(X\) 累计 Hessian。

这个步骤有三个关键点：

1. scale 是 per-token、per-group 动态 scale；
2. scale 先转成 BF16，再用于 quantize/dequantize；
3. A8 QDQ 只影响 Hessian 样本，Vision 模型前向仍由 PyTorch BF16/指定 dtype 执行。

若指定 <code>--hessian-input bf16</code>，则跳过 A8 QDQ，直接把模型捕获到的输入转成 FP32 后累计 Hessian。

### 5.4 按图片近似等权

动态分辨率 Vision 中，不同图片产生的 token 数可能相差很大。若直接累计 \(X^\mathsf{T}X\)，高分辨率图片会仅因为 token 多而占据更大权重。

默认对第 \(i\) 张图采样后的矩阵 \(X_i\) 做：

\[
\tilde X_i=\frac{X_i}{\sqrt{n_i}}
\]

于是该图对 Hessian sum 的贡献为：

\[
\tilde X_i^\mathsf{T}\tilde X_i
=
\frac{1}{n_i}X_i^\mathsf{T}X_i
\]

这相当于先求每张图片自己的输入二阶矩，再把各图片二阶矩相加，使每张图片近似等权。

实现最后仍会乘一个公共归一化系数 \(2/N\)。该公共标量同时缩放 Hessian 和相对 damping，不改变 GPTQ 的误差传播方向。使用 <code>--no-normalize-per-image</code> 可退回按 token 加权。

### 5.5 Hessian 累计

对处理后的输入 rows，求解器累计：

\[
H_{\mathrm{sum}}\leftarrow H_{\mathrm{sum}}+X^\mathsf{T}X
\]

全部图片完成后：

\[
H=\frac{2}{N}H_{\mathrm{sum}}
\]

其中 \(N\) 是该 Linear 实际送入 <code>add_batch()</code> 的 row 总数。Hessian 使用 FP32 保存，形状为 \([K,K]\)。

## 6. GPTQ 的优化目标

用量化权重 \(Q\) 替换 \(W\) 后，忽略 bias 的输出误差为：

\[
\Delta Y=X(W-Q)^\mathsf{T}
\]

对应的平方误差可以写成：

\[
\mathcal{L}(Q)
\approx
\frac{1}{2}
\operatorname{Tr}
\left(
(W-Q)H(W-Q)^\mathsf{T}
\right)
\]

如果只做 basic-quantization，每个权重独立投影到最近码点，不会考虑输入通道之间的相关性。GPTQ 使用 \(H^{-1}\) 描述通道耦合：某一列权重被量化后，把该列产生的误差传播到尚未量化的列，使后续列吸收一部分输出误差。

因此 GPTQ 改变的不只是 scale。当前实现仍以物理格式的 max-abs scale 作为每个 group 的量化网格，但通过逐列误差补偿改变后续待量化权重，最终得到比直接 basic-quantization 更适合校准激活分布的 codes。

## 7. Block-sequential Vision 校准

### 7.1 为什么按 block 顺序

如果所有 Hessian 都从未量化模型收集，后层看到的是未量化上游激活；真实量化模型中，后层输入已经包含前面 block 的量化误差。

当前实现按网络顺序处理：

~~~text
blocks.0 -> blocks.1 -> ... -> blocks.26 -> merger
~~~

一个 block 求解完成后，其 GPTQ 反量化权重立即写回 PyTorch module。后续 block 再收集激活时，会经过已经量化的上游 block，因此 Hessian 能感知前面层的误差传播。

### 7.2 一个组内如何采集

进入一个 Transformer block 时，为该 block 内的目标 Linear 分别创建 <code>GPTQQuantizer</code>，并挂载 forward pre-hook：

- qkv 捕获 qkv 的输入；
- proj 捕获 Attention 输出投影的输入；
- linear_fc1 捕获 MLP 第一层输入。

同一 block 的几个 Hessian 在一次 block 前向中同时收集。收集期间当前 block 的权重尚未量化；完成所有图片的采集后，再分别执行 GPTQ 求解。

这意味着当前粒度是 block-sequential，不是严格到每个 Linear 都立刻量化的 layer-sequential。前面 block 已量化，但同一个 block 内的 qkv、proj、fc1 在采集阶段仍共同使用该 block 的原始权重。

### 7.3 提前终止当前前向

校准当前组时，没有必要继续运行后面的 block。实现会在当前 block 或 merger 的 owner module 上挂 forward hook；owner 完成前向后抛出内部异常 <code>_StopGroupForward</code>，由校准循环捕获。

因此一张图片在校准第 \(b\) 个 block 时只执行：

~~~text
patch embedding -> blocks.0 ... blocks.b -> stop
~~~

它减少了重复执行后续网络的开销，也保证当前组内所有 hook 已经观察到输入。

### 7.4 Hessian 显存边界

完整 Hessian 的空间复杂度为 \(O(K^2)\)。实现一次只保留当前组目标 Linear 的 Hessian，组完成后释放 quantizer 并清理 CUDA cache，而不是同时保存全部 83 个 Hessian。

## 8. 单个 Linear 的 GPTQ 求解

### 8.1 Dead columns

若 \(H_{jj}=0\)，说明校准样本中第 \(j\) 个输入通道从未被激活。实现将：

\[
H_{jj}\leftarrow 1,\qquad W_{:,j}\leftarrow 0
\]

并在 tensor stats 中记录 <code>dead_columns</code>。

### 8.2 Damping 与 Cholesky

为了避免 Hessian 奇异或病态，先加入对角 damping：

\[
\lambda
=
\text{damp\_percent}
\cdot
\operatorname{mean}(\operatorname{diag}(H))
\]

\[
H_d=H+\lambda I
\]

默认 <code>damp_percent=0.01</code>，即平均对角值的 1%。

求解过程为：

1. 对 \(H_d\) 做 Cholesky；
2. 通过 Cholesky 得到 \(H_d^{-1}\)；
3. 再计算其上三角 Cholesky 因子：

\[
R=\operatorname{chol}(H_d^{-1})_{\mathrm{upper}}
\]

若 Cholesky 失败，最多尝试三档 damping：

\[
\lambda,\quad 10\lambda,\quad 100\lambda
\]

仍失败时抛出 <code>GPTQCholeskyFailed</code>，Vision runner 对该 tensor 回退到同一物理格式的 basic-quantization，并把原因记录到 manifest。

### 8.3 物理 group scale

列按原始 \(K\) 顺序处理，没有 act-order 重排。每到一个物理 64 列 group 的起点，使用当前已经过上游误差修正的 64 列权重计算一次 scale：

~~~text
columns 0..63     -> scale[:, 0]
columns 64..127   -> scale[:, 1]
...
~~~

scale 转成 BF16 后固定下来，组内 64 列都投影到这个实际可存储网格。这样 GPTQ 求出的 codes、BF16 scale、反量化权重和最终 packed block 使用同一物理语义。

### 8.4 逐列量化与误差补偿

设当前处理第 \(i\) 列，\(w_i\) 和 \(q_i\) 都是长度为 \(O\) 的列向量。实现计算：

\[
e_i=\frac{w_i-q_i}{R_{ii}}
\]

并更新当前列及后续列：

\[
W_{:,i:}
\leftarrow
W_{:,i:}
-
e_iR_{i,i:}
\]

因为当前列会减去 \(e_iR_{ii}=w_i-q_i\)，更新后当前列正好落到 \(q_i\)。对后续列的修正则用于补偿当前量化误差。

### 8.5 Lazy block

为避免一次逐列更新整个剩余权重矩阵，实现按 <code>lazy_block_size</code> 分块，默认 128 列：

1. 在当前 lazy block 内逐列更新；
2. 保存每列的标准化误差；
3. lazy block 完成后，一次矩阵乘把累计误差传播到右侧所有未量化列。

<code>lazy_block_size</code> 必须是 64 的正整数倍，确保物理 group 不跨 lazy block。默认 128 表示一个 lazy block 包含两个 Q64 group。

## 9. Q8_0_64 物理量化网格

对每个输出行的 64 个权重：

\[
s
=
\operatorname{BF16}
\left(
\frac{\max |w|}{127}
\right)
\]

\[
q
=
\operatorname{clip}
\left(
\operatorname{round}_{\mathrm{away\ from\ zero}}(w/s),
-127,127
\right)
\]

\[
\hat w=qs
\]

实现特征：

- code 范围为 \([-127,127]\)，不使用 \(-128\)；
- half-way case 使用 away-from-zero rounding，以匹配 C <code>roundf</code>；
- scale 实际保存为 BF16，GPTQ 量化时使用 BF16 后的 scale；
- 每个物理 block 为 66 bytes：
  - 2 bytes BF16 scale；
  - 64 bytes INT8 codes。

## 10. Q4_0_64 物理量化网格

Q4_0_64 使用 ggml/REEX 的有符号 q4_0 语义，而不是简单的 \([-7,7]\) 对称量化。

对每个输出行的 64 个权重，先找到绝对值最大的元素，并保留其符号：

\[
w_{\mathrm{signed\_max}}
=
w_{\arg\max_j|w_j|}
\]

\[
s
=
\operatorname{BF16}
\left(
\frac{w_{\mathrm{signed\_max}}}{-8}
\right)
\]

随后：

\[
q
=
\operatorname{clip}
\left(
\operatorname{round}_{\mathrm{ties\ to\ even}}(w/s),
-8,7
\right)
\]

\[
\hat w=qs
\]

实现特征：

- code 范围为 \([-8,7]\)；
- rounding 使用 nearest、ties-to-even；
- scale 可以为正，也可以为负；
- scale 先存成 BF16，GPTQ 使用 BF16 scale 对每列投影；
- 每个 block 为 34 bytes：
  - 2 bytes BF16 scale；
  - 32 bytes packed INT4；
- pack 时前 32 个 code 放低 nibble，后 32 个 code 放高 nibble。

### 10.1 与早期 W4A8 设计口径的差异

早期 NPU ViT 设计文档曾使用 \([-7,7]\)、<code>max_abs/7</code> 的严格对称 W4 假设。当前 GPTQ Q4_0_64 实现为了匹配现有 ggml/REEX 物理格式，采用 \([-8,7]\) 和 signed scale。

因此在接入 NPU W4A8 runtime 前必须先统一格式合同：

- 如果 runtime 采用 ggml/REEX Q4_0_64，应沿用本文的 \([-8,7]\) 与 signed BF16 scale；
- 如果 runtime 坚持严格对称 \([-7,7]\)，则需要新增独立格式实现，不能把当前 Q4 sidecar 直接解释为该格式。

## 11. Sidecar 产物

校准输出目录包含：

~~~text
vision_quant_manifest.json
vision_weights.safetensors
vision_scales.safetensors
~~~

### 11.1 vision_weights.safetensors

保存 GPTQ codes 按对应 BF16 scale 反量化后的权重，而不是原始权重，也不是最终 packed bytes。当前反量化权重为 FP32 tensor。

校准期间这些反量化权重会写回模型，以便传播到后续 block；写入 sidecar 前复制到 CPU。校准函数退出时，无论成功或异常，都会恢复调用者模型原始权重。

### 11.2 vision_scales.safetensors

保存每个目标权重的 BF16 scales。对于形状 \([O,K]\) 的权重，scale 形状为 \([O,K/64]\)。

### 11.3 vision_quant_manifest.json

Manifest 记录：

- sidecar 格式、版本和算法名称；
- 源 checkpoint signature 与 digest；
- 校准图片路径、SHA256、原图尺寸、grid 和 token 数；
- GPTQ 参数与部署格式；
- 每个 tensor 的 shape、group、方法、loss、dead columns、实际 damping；
- <code>gptq</code> 或 <code>basic-quantization</code> fallback 状态；
- observed images 和 observed rows；
- 跳过 tensor 及原因；
- post-merger feature metrics；
- weights/scales 文件 SHA256。

由于 sidecar 保存的是 FP32 反量化权重，它的目录大小不等于 Q4/Q8 packed GGUF 的理论大小。sidecar 是校准交换产物，不是最终部署文件。

## 12. Q4_0_64 校准命令

推荐从以下参数开始：

~~~bash
cd /path/to/llama.cpp  # 仓库根目录

CUDA_VISIBLE_DEVICES=2 python -m vision_quant.cli gptq-calibrate \
  --model /path/to/Qwen3.5-model \
  --manifest /path/to/calibration.jsonl \
  --output /path/to/vision-gptq-q4-sidecar \
  --device cuda \
  --dtype bf16 \
  --max-samples 32 \
  --format Q4_0_64 \
  --max-tokens-per-image 4096 \
  --lazy-block-size 128 \
  --damp-percent 0.01 \
  --hessian-input a8 \
  --vision-quant-pad
~~~

Q8 使用相同流程，只需改成：

~~~text
--format Q8_0_64
~~~

输出目录中若已存在 manifest、weights 或 scales，writer 会拒绝覆盖，避免不小心混合两次校准产物。

## 13. 参数含义

| 参数 | 默认值 | 含义 |
|---|---:|---|
| <code>--format</code> | Q8_0_64 | 权重物理网格，可选 Q4_0_64 |
| <code>--max-samples</code> | 32 | 从 manifest 开头读取的最大图片数 |
| <code>--max-tokens-per-image</code> | 4096 | 每张图、每个 Linear 用于 Hessian 的最大 rows |
| <code>--hessian-input</code> | a8 | 用 A8 QDQ 输入或原始 BF16 输入构造 Hessian |
| <code>--damp-percent</code> | 0.01 | Hessian 平均对角值的 damping 比例 |
| <code>--lazy-block-size</code> | 128 | GPTQ 列更新块大小，必须是 64 的倍数 |
| <code>--no-normalize-per-image</code> | false | 开启后取消按图等权，改为 token 多的图片权重更大 |
| <code>--vision-quant-pad</code> | false | 将选中的未对齐 Qwen Linear 输入补到 64 倍数；仅可部署 Q8 plan sidecar 在 policy 中记录 |
| <code>--dtype</code> | bf16 | Vision PyTorch 前向 dtype |

## 14. 如何判断一次校准是否正常

### 14.1 Tensor 级检查

重点检查 manifest 的 <code>tensor_stats</code>：

- 目标 tensor 数是否符合预期；
- <code>observed_images</code> 是否等于实际校准图片数；
- <code>observed_rows</code> 是否大于 0；
- <code>method</code> 是否为 <code>gptq</code>；
- 是否出现 <code>fallback_reason</code>；
- <code>dead_columns</code> 是否异常增多；
- 实际 <code>damp</code> 是否频繁升到默认值的 10 倍或 100 倍。

单个 tensor 的 Cholesky 失败不会终止全局校准，而会对该 tensor 使用 basic-quantization。因而“命令成功退出”不等于“所有 tensor 都使用 GPTQ”，必须统计 <code>method</code> 字段。

### 14.2 Feature 级检查

全部组求解后，模型使用所有 GPTQ 反量化权重再次前向，并将 merger 输出与校准前缓存的 teacher 比较：

\[
\text{cosine}
=
\operatorname{mean}_n
\cos(\hat f_n,f_n)
\]

\[
\text{relative L2}
=
\frac{\|\hat F-F\|_2}{\|F\|_2}
\]

\[
\text{MSE}
=
\operatorname{mean}((\hat F-F)^2)
\]

这些指标只表示 PyTorch Vision merger features 的重建质量，不代表：

- llama.cpp Q4/Q8 kernel 的真实数值；
- Attention 动态 A8 的最终误差；
- Vision SageAttention 的误差；
- decoder 输出质量；
- MMStar 或其他任务精度；
- NPU runtime 性能。

## 15. 当前限制

1. 默认只处理输入宽度能被 64 整除的 <code>nn.Linear</code>；使用
   <code>--vision-quant-pad</code> 可处理选中的未对齐 Qwen Linear。
2. 使用完整 \(K\times K\) Hessian；显存和 Cholesky 时间随 \(K^2\)、\(K^3\) 增长。
3. 没有 act-order、GPTQ column permutation 或 true-sequential layer 模式。
4. 同一个 Transformer block 内的目标 Linear 同时采集，只有 block 之间是 sequential。
5. 每个物理 group 的 scale 仍由格式自带的 max-abs 规则确定，没有额外搜索 clipping ratio。
6. 校准数据只影响权重 codes，不生成静态 activation scale。
7. Q4 sidecar 的 writer/loader 已实现，但 <code>VisionQuantGGUFAdapter</code> 当前只支持 Q8_0/Q8_0_64 映射与 pack；Q4 还不能直接导出 strict Vision GGUF。
8. 当前 Q4 物理定义与早期 \([-7,7]\) NPU 对称 W4 设计不同，runtime 接入前必须先统一合同。

## 16. 关键代码地图

| 文件 | 职责 |
|---|---|
| <code>vision_quant/gptq.py</code> | Vision block-sequential runner、hook、A8 Hessian rows、目标分组和最终评估 |
| <code>llm_quant/gptq/hessian.py</code> | 单 Linear 完整 Hessian GPTQ、Cholesky、逐列误差补偿和 basic-quantization fallback |
| <code>llm_quant/gptq/formats.py</code> | Q64 格式抽象与 Q4/Q8 格式选择 |
| <code>llm_quant/gptq/q8_0_64.py</code> | Q8_0_64 scale、round、quant/dequant、pack/unpack |
| <code>llm_quant/gptq/q4_0_64.py</code> | Q4_0_64 signed scale、INT4 codes、pack/unpack |
| <code>vision_quant/methods/ptq4vit.py</code> | Qwen Vision 权重白名单与跳过策略 |
| <code>vision_quant/qwen3vl.py</code> | Vision-only 模型加载、图片预处理和 batch metadata |
| <code>vision_quant/cli.py</code> | <code>gptq-calibrate</code> 参数和 sidecar 写出入口 |
| <code>vision_quant/sidecar.py</code> | sidecar 文件格式、哈希、加载与一致性检查 |
| <code>vision_quant/gguf_adapter.py</code> | Q8 sidecar 到 GGUF converter 的 overlay 和 packed block 重建 |
| <code>vision_quant/tests/test_vision_gptq.py</code> | block-sequential、Q8 packed identity、Q4 sidecar 和 CLI 测试 |

## 17. 实现摘要

当前 Vision GPTQ 校准的核心可以概括为：

~~~text
代表性图片
  -> Qwen 动态分辨率预处理
  -> 捕获当前 block 的 Linear 输入
  -> 每图限额 + 默认 A8 group-64 QDQ + 按图归一化
  -> 累计完整输入 Hessian
  -> damping + inverse-Hessian Cholesky
  -> 在 BF16-scale Q4_0_64/Q8_0_64 网格上逐列量化
  -> 把当前列误差补偿到未量化列
  -> 写回反量化权重并传播到后续 block
  -> 输出可复现 sidecar 和诊断指标
~~~

因此，Q4_0_64 “可以做 GPTQ 校准”的准确含义是：Q4 codes 以及后续 group 基于修正权重得到的 BF16 scale，来自真实 Vision 激活 Hessian 引导的逐列误差补偿过程，而不是对原始权重直接做一次 Q4 basic-quantization。它目前已经完成算法校准与 sidecar 落盘，但还不是可直接运行的 Q4 Vision GGUF。
