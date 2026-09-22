# 测试目录

本目录维护仓库级 pytest 测试。`test_dependencies.py` 检查镜像矩阵、精确依赖 lock、
wheel tag 和 SHA-256 等构建合同。先按照[贡献指南](../CONTRIBUTING.md)安装项目和
pytest。

在仓库根目录执行：

```bash
pytest -q tests/test_dependencies.py
```

全部用例通过且命令退出码为 `0` 时，依赖配置检查成功。pipeline 自身测试通过
`python3 -m quant_pipeline.tests` 执行，完整提交要求见[贡献指南](../CONTRIBUTING.md)。
