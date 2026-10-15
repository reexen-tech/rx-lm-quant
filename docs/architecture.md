# 系统架构

## 目标与范围

`rx-lm-quant` 将模型转换、硬件 block-64 量化、可选校准、评测和制品记录收敛为
一个 CLI。系统边界是离线量化；在线推理由消费生成 GGUF 的运行时负责。

本文档描述仓库根目录中的编排、构建和发布结构。`llama.cpp/` 的算法与 kernel
说明由该目录自己的文档维护。

## 系统上下文

```text
用户 v1 JSON
    |
    v
rx-lm-quant CLI
    |
    +--> Python 方法 adapter
    +--> llama.cpp native 工具
    +--> cache / manifest / report
    |
    v
block-64 GGUF + 可选 PPL 基线对比
```

用户接口只表达模型、量化意图和可选数据。二进制路径、硬件数值合同、阶段排序、
缓存和报告由实现管理。

## 模块与接口

| 模块 | 接口 | 职责 |
| --- | --- | --- |
| `quant_pipeline.schema` | v1 JSON → resolved config | 严格字段校验、默认值和路径校验 |
| `quant_pipeline.methods` | resolved config → method plan | basic-quantization、GPTQ、AWQ、SmoothQuant、SpinQuant adapter |
| `quant_pipeline.pipeline` | config → summary | 阶段编排、执行、日志和报告 |
| `quant_pipeline.cache` | stage + artifact → cache decision | 输入签名、sidecar 校验和复用 |
| `quant_pipeline.artifacts` | task 根目录 → 制品布局 | 统一管理可复用产物和 execution 记录 |
| `quant_pipeline.cli` | resolved config → argv | 生成 native 工具命令 |
| `quant_pipeline.paths` | 安装布局 → 工具路径 | 解析 runtime 和开发构建中的二进制 |
| `llama.cpp` native 工具 | 命令行 | 转换、imatrix、量化和 PPL |

用户和测试通过相同的 v1 schema 进入 pipeline。每次 execution 的
`reports/resolved_config.json` 是审计制品，不属于稳定用户接口。

## 数据流

### 默认 block-64 量化

```text
HF 模型 --convert_hf_to_gguf--> BF16 GGUF --llama-perplexity--> 基线 PPL
                                   |
可选文本 --llama-imatrix----------+
                                   |
                                   v
                         llama-quantize --pure
                                   |
                                   v
                           block-64 GGUF --llama-perplexity--> 量化后 PPL
                                                                  |
基线 PPL ---------------------------------------------------------+--> PPL 变化
```

输入已经是浮点 GGUF 时跳过 HF 转换。

### 校准方法

| 用户方法 | 执行阶段 | 最终量化器 |
| --- | --- | --- |
| `gptq` | GPTQ packed sidecar、GGUF converter、validator | packed converter |
| `awq` | AWQ HF staging、GGUF converter | basic-quantization |
| `smoothquant` | SmoothQuant HF staging、GGUF converter | basic-quantization |
| `spinquant` | SpinQuant R1、GPTQ sidecar、validator | packed converter |

每条 recipe 是经过验证的有序阶段组合。GPTQ 内部使用舍入量化并在部分 tensor 上允许
basic-quantization fallback；packed sidecar converter 负责把结果写入 GGUF，不表示 GPTQ 与 basic-quantization
在算法上互斥。
basic-quantization、AWQ 和 SmoothQuant 的评测基线是进入最终量化器前的浮点 GGUF。GPTQ 和
SpinQuant 直接生成 packed GGUF；启用评测时，pipeline 会从原始 HuggingFace 模型
额外生成并缓存一个浮点 GGUF 作为基线。

## 配置来源

配置按以下顺序产生：

1. 用户 v1 JSON 提供显式意图。
2. `schema.py` 注入公开字段的缺省值。
3. pipeline 实现注入硬件合同和方法默认值。
4. `paths.py` 根据安装布局解析工具和动态库。
5. resolved config 写入本次 execution 的 reports 目录供审计。

未知用户字段和非法组合在任何工具启动前失败。配置字段和默认值由
[配置说明](../examples/config/README.md)维护。

## 缓存与制品

转换、预处理、imatrix 和量化阶段可以复用。每个可复用产物对应一个
`.rx-cache.json`，记录产品身份、输入、配置、工具和产物信息。量化签名不包含评测
配置，因此同一组中间与量化 GGUF 可以在不同数据集上重复评测。两次 PPL 评测不做
产物缓存，每次使用同一评测配置运行，便于直接比较。
imatrix 缓存签名包含 SageAttention 运行时设置，切换 Sage 路径后不会复用不匹配的
校准产物。

运行结束后生成以下审计制品：

- `gguf/`：中间与最终 GGUF；
- `calibration/`：imatrix 和 activation scale cache；
- `staging/`：方法预处理的中间模型；
- `executions/<execution-id>/logs/`：单次执行的命令和工具输出；
- `executions/<execution-id>/reports/`：单次执行的 resolved config、manifest 和报告。

`quant_pipeline.artifacts.OutputLayout` 是任务目录合同的统一 interface。schema、
方法 adapter、cache 和 pipeline 均通过该 module 获取路径。可复用产物属于 task，
日志和报告属于 execution。

## 构建与发布结构

`Dockerfile.environment` 构建稳定依赖环境。`Dockerfile` 在稳定环境上构建项目
wheel 与 native 工具，并输出独立应用包。安装器将应用安装到版本目录，运行时只读挂载到公共 runtime。

依赖和平台的机器可读权威源是：

- `pyproject.toml`：Python 直接依赖范围；
- `docker/variants.json`：镜像、Python、CUDA、架构、驱动和精确依赖；
- `VERSION`：产品版本；
- `docker/environment-images.json`：公共环境配置摘要、固定镜像 ID 和 runtime 归档身份。

详细流程见[构建与发布](Release_packaging.md)。

## 验证策略

| 层级 | 验证 |
| --- | --- |
| 配置 | 严格字段、默认值、非法组合和路径错误 |
| 计划 | 五种方法生成确定性命令 |
| 缓存 | 模型、校准、版本和产物变化使签名失效 |
| 编排 | 中间与量化 GGUF 使用相同参数评测；评测变化复用量化产物 |
| 依赖 | 精确 lock、wheel tag 和 SHA-256 |
| 发布 | CLI、Python 导入、native 链接、Torch 和可选 GPU 执行 |

## 约束与风险

- Q64 权重和运行时量化 scale 必须符合 BF16 硬件合同。
- Q64 GGUF 的格式身份需要与 runtime 构建保持一致。
- 高级方法依赖本地校准数据，runtime 不下载数据集。
- GPU 镜像兼容性同时受驱动和计算能力约束。
- SpinQuant R2/R4 需要额外运行时实现。
- `llama.cpp` 同步可能改变工具参数和模块接口，发布验证需要覆盖完整命令链。

## 关联决策

- [ADR-0001：用户配置采用严格 v1 接口](adr/0001-user-config-v1.md)
