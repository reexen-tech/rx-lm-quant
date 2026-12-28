# REEX 文档

`docs/reex/` 只放相对官方 llama.cpp **我们新增的文档**。官方原有文档仍在 `docs/` 其他目录。

一份文档只讲一件事：

| 要查什么 | 文件 |
|----------|------|
| **现在**相对官方多了哪些功能、接缝、类型号、开关 | [OUR_CHANGES.md](OUR_CHANGES.md) |
| GLM-ASR-Nano 的模型如何量化、音频如何推理、识别结果如何比较 | [GLM-ASR-Nano 量化与评测](GLM_ASR_NANO.md) |
| **某一次**官方快照怎么合进来的（冻结 SHA、分类、接缝处理） | [official-merge-log/](official-merge-log/README.md) |
| 本期同步的精度数字与 KL 例外 | [official-merge-log/20260916-e13469a-quality-compare.md](official-merge-log/20260916-e13469a-quality-compare.md)；历史各期见合并日志索引 |
| **以后怎么再合官方** | [sync.md](sync.md) |
| 合官方已审核政策（兼容、门禁矩阵、停审） | [MERGE_CONSTRAINTS.md](MERGE_CONSTRAINTS.md) |
| 合官方产品门禁评测（`--pure`、PPL 口径） | [MERGE_QUALITY.md](MERGE_QUALITY.md) |
| Q64 实现改了哪些文件 | [REEX_Q64_CHANGES.md](REEX_Q64_CHANGES.md) |
| Q64 怎么编译、量化、评测；LUT / DSP SFU 怎么开 | [REEX_Q64_USAGE.md](REEX_Q64_USAGE.md) |
| 日常从哪个脚本开始做验证 | [REEX_VALIDATION_GUIDE.md](REEX_VALIDATION_GUIDE.md) |
| Docker 里 datasets / models 怎么挂 | [docker-mount-datasets-models.md](docker-mount-datasets-models.md) |

## 说明类（内部阅读用）

| 文件 | 讲什么 |
|------|--------|
| [量化链路_F16到W4_GGUF_梳理.md](量化链路_F16到W4_GGUF_梳理.md) | F16→量化 GGUF 链路 |
| [llama_model_loader_梳理.md](llama_model_loader_梳理.md) | 模型加载 |
| [common_params_parser_init_参数说明.md](common_params_parser_init_参数说明.md) | CLI 公共参数 |
| [LLAMA_CPP_ARCHITECTURE_CN.md](LLAMA_CPP_ARCHITECTURE_CN.md) | 代码架构 |
| [LLAMA_CPP_目录架构与文件说明_CN.md](LLAMA_CPP_目录架构与文件说明_CN.md) | 目录与文件 |
| [LLAMA_CPP_LEARNING_GUIDE_CN.md](LLAMA_CPP_LEARNING_GUIDE_CN.md) | 阅读路线 |

`llm_quant/`、`tools/reex*`、`scripts/reex/` 旁的说明跟模块走，不搬到这里。验证入口：`./scripts/reex/reex_validate.sh`。

下一次合官方：`@` [sync.md](sync.md)、[MERGE_CONSTRAINTS.md](MERGE_CONSTRAINTS.md)、[MERGE_QUALITY.md](MERGE_QUALITY.md)。日志写入 [official-merge-log/](official-merge-log/README.md)，差异清单改 [OUR_CHANGES.md](OUR_CHANGES.md)。
