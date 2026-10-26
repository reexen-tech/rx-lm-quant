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

CPU/GPU 环境使用 rx-quant-env 固定月份版本 202610，两个仓库独立维护公共定义，通过环境版本标签复用兼容镜像。
构建来源摘要和镜像 ID 用于追踪，不作为跨仓库复用条件，也不需要同步镜像身份记录。
ORT 离线构建材料保存在 `docker/environment/third_party/`；业务原生源码按产品职责维护。
环境定义变化时更新 YYYYMM 月份版本；重复或跨月构建、产品升级不改变环境版本。
Docker 镜像归档使用 .docker.tar.gz，产品应用包使用 .tar.gz；构建时间、源码提交和镜像 ID 独立记录。
发布相关修改需验证安装器、环境类型检查、归档完整性和当前版本日志，并执行真实离线安装与只读挂载验收。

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
