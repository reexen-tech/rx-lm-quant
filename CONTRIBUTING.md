# 贡献指南

## 开发环境

项目要求 Linux x86_64、带 `venv` 和 pip 的 Python 3.10 或更高版本、Git 和
CMake。CUDA 修改还需要对应 CUDA Toolkit、NVIDIA GPU 和兼容驱动。

在仓库根目录创建虚拟环境，安装 Python 编排层和测试工具：

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e . pytest
```

安装成功时 `rx-lm-quant --help` 和 `pytest --version` 均返回退出码 `0`。native 工具
和 Docker 环境的构建方式见[构建与发布](docs/Release_packaging.md)。

## 修改原则

- 用户配置通过 `quant_pipeline.schema` 的 v1 接口进入系统。
- 硬件约束和底层工具参数由 pipeline 实现管理，不直接暴露为用户字段。
- 新增量化方法时提供方法适配器、缓存签名、配置校验和测试。
- 新增用户字段时说明类型、默认值、错误行为和缓存影响。
- 修改 `docker/variants.json` 后重新生成并检查依赖 lock。
- 更新内嵌第三方源码时同步维护来源基线，并保留版权和许可证。

## 测试

Python 编排修改至少执行：

```bash
python3 -m quant_pipeline.tests
pytest -q tests/test_dependencies.py
```

依赖矩阵修改执行：

```bash
python3 scripts/dependencies.py lock
python3 scripts/dependencies.py check
```

构建或发布修改按照[构建与发布](docs/Release_packaging.md)执行对应环境和产品验证。
CUDA/native 数值路径修改还需要运行相关模型 PPL 或 logits 对比，记录模型、数据、
命令、硬件和结果。

## 文档

- 文档使用中文，代码标识和标准名称保留原文。
- 根 README 保持项目入口职责，详细内容放入专题文档。
- 示例使用 `/path/to/...`、`/models`、`/datasets` 和 `/workspace` 等公开路径。
- 用户行为、配置、命令、制品或默认值变化时同步更新文档和 `CHANGELOG.md`。
- 文档描述当前实现；开发过程和失效方案由 Git 历史保存。
- 提交前检查相对链接、Markdown 围栏、表格和敏感路径。

## 公共环境与应用包

GPU 环境使用 rx-quant-env v1，两个仓库独立维护相同公共配置和发布身份记录。
修改公共定义后核对 `python3 scripts/environment/common.py digest`，按 [公共环境](docs/Shared_environment.md)
完成两边验收；已发布环境不覆盖。产品 VERSION 与环境版本独立。
发布相关改动补充运行安装器、当前版本日志和环境身份测试，并从真实应用包执行离线安装与只读挂载验收。

## 提交前检查

```bash
git diff --check
python3 -m quant_pipeline.tests
pytest -q tests/test_dependencies.py
python3 scripts/dependencies.py check
```

提交应聚焦一个可独立验证的目标。提交信息说明行为变化，不记录临时调试过程。

## 许可证

贡献内容按项目的 [BSD-3-Clause](LICENSE) 许可证提供。第三方内容继续适用其原始
许可证和版权声明。
