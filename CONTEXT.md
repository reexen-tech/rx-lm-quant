# LLM 量化领域模型

本文档定义从源语言模型生成硬件兼容量化模型，并保留可比较评测记录时使用的核心
概念。

## 术语

**Model（模型）**：
由 HuggingFace 模型目录或浮点 GGUF 标识的源语言模型。不要使用 job 或 run 指代
模型。

**Output Format（输出格式）**：
量化流程生成的硬件 block-64 权重格式。不要用 precision 或 method 指代输出格式。

**Basic Quantization（基础量化）**：
公开方法标识与默认流程目录均为 `basic-quantization`。它直接按选定的硬件格式量化权重，
可选使用 imatrix；AWQ 和 SmoothQuant 也使用这个最终量化分支。内部 Python 标识符使用
`BasicQuantizationMethod` 或 `basic_quantization`。该名称与 block-64 输出格式分开描述，
旧方法名不作为兼容别名。

**Quantization Stage（量化阶段）**：
量化流程中一个有序的转换、校准、量化、验证或评测步骤。描述组合流程中的单个步骤
时，不使用 method。

**Quantization Recipe（量化流程）**：
经过命名和验证、用于生成一种输出格式的有序量化阶段组合。用户选择命名流程，不提供
任意阶段数组；描述完整流程时不使用 method。

**Task（任务）**：
模型、输出格式和量化流程的稳定组合。同一任务的可复用产物共享一个目录。不要用
execution 或 experiment 指代任务。

**Execution（执行记录）**：
一次任务调用及其独立的日志、resolved config、manifest 和报告。不要用 task 或
artifact 指代执行记录。

**Reusable Artifact（可复用产物）**：
缓存身份匹配时，可供同一任务后续执行复用的模型、校准结果或 staging 结果。不要用
execution record 指代可复用产物。
