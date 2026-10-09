# rx-lm-quant

`rx-lm-quant` 是面向 REEX block-64 硬件格式的大模型离线量化工具。项目使用一份
JSON 配置完成 HuggingFace 模型转换、校准、量化、缓存复用和 PPL 评测，并生成
可审计的 manifest 与 Markdown 报告。

## 支持范围

- 输入：HuggingFace 模型目录或浮点 GGUF。
- 输出：`Q4_0_64`、`Q4_1_64`、`Q5_0_64`、`Q5_1_64`、`Q8_0_64`、
  `Q8_1_64`。
- 方法：直接 block-64 量化，以及面向 Qwen2、Qwen3 和 Qwen3.5 的 GPTQ、AWQ、
  SmoothQuant、SpinQuant R1 + GPTQ。
- 平台：Linux x86_64，以及 CUDA 11.8、12.6、13.0 runtime 镜像。
- 评测：可选 PPL；自动对比中间浮点 GGUF 与最终量化 GGUF，更换评测数据不会使
  量化缓存失效。

SpinQuant 流程固定使用 R1；R2/R4 需要配套的推理运行时实现。

## 快速开始

以下流程使用已经加载到本机的 CUDA 12.6 runtime 镜像。宿主机需要 Docker、
NVIDIA Container Toolkit、兼容驱动、模型目录、评测数据和可写工作目录。镜像的
选择与加载方式见[用户指南](docs/user-guide.md)。

在 `/path/to/workspace/config.json` 写入：

```json
{
  "model": "/models/Qwen3.5-9B",
  "quant": "Q4_0_64",
  "eval": "/datasets/test.txt"
}
```

在任意宿主机目录执行预检：

```bash
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -v /path/to/models:/models:ro \
  -v /path/to/datasets:/datasets:ro \
  -v /path/to/workspace:/workspace \
  rx-lm-quant:v1.0.0-cu126 \
  rx-lm-quant --dry-run /workspace/config.json
```

预检成功时，命令退出码为 `0`，并输出模型、方法、格式、目标 GGUF 和执行阶段。
去掉 `--dry-run` 后执行量化。省略 `output` 时，任务目录为
`runs/<model>/<format>/<recipe>/`，其中包含：

- `gguf/`：中间与最终 GGUF；
- `calibration/`：imatrix 和 activation scale cache；
- `staging/`：量化方法的中间 HuggingFace 模型；
- `executions/<execution-id>/logs/`：单次执行的阶段日志；
- `executions/<execution-id>/reports/`：单次执行的 manifest、resolved config 和实验报告。

`.rx-cache.json` 缓存 sidecar 与对应产物放在同一目录。

配置包含 `eval` 时，终端和实验报告会同时给出基线 PPL、量化后 PPL、绝对变化和
相对变化。

## Runtime 镜像

| 变体 | CUDA | Python | 用途 |
| --- | --- | --- | --- |
| `cu118` | 11.8 | 3.10 | CUDA 11 环境 |
| `cu126` | 12.6 | 3.10 | CUDA 12 环境 |
| `cu130` | 13.0 | 3.12 | CUDA 13 和 Blackwell 环境 |

镜像标签格式为 `rx-lm-quant:v<version>-<variant>`。完整 CUDA 架构、依赖和最低
驱动版本由 [`docker/variants.json`](docker/variants.json) 维护。

## 文档

- [用户指南](docs/user-guide.md)：镜像选择、完整运行流程、输出和常见问题。
- [配置说明](examples/config/README.md)：字段、默认值、错误行为和示例。
- [系统架构](docs/architecture.md)：模块、接口、数据流、缓存和制品关系。
- [构建与发布](docs/Release_packaging.md)：环境镜像、产品镜像、验证和导出。
- [贡献指南](CONTRIBUTING.md)：开发环境、测试和提交要求。
- [变更记录](CHANGELOG.md)：公开版本和迁移说明。

## 开发

在仓库根目录安装 Python 编排层并运行测试：

```bash
python3 -m pip install -e . pytest
python3 -m quant_pipeline.tests
pytest -q tests/test_dependencies.py
```

测试成功时退出码为 `0`，并分别显示 `All ... tests passed` 和 pytest 通过统计。
native 工具和 Docker 制品的构建流程见[构建与发布](docs/Release_packaging.md)。

## 贡献与许可证

提交代码或文档前请阅读[贡献指南](CONTRIBUTING.md)。项目使用
[BSD-3-Clause](LICENSE) 许可证；内嵌第三方源码继续适用其各自许可证。
