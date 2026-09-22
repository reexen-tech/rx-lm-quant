# 构建与发布脚本

本目录提供依赖、稳定环境、native 制品和产品镜像的维护入口。命令均从仓库根目录
执行。完整流程见[构建与发布](../docs/Release_packaging.md)。

## 稳定入口

| 入口 | 职责 |
| --- | --- |
| `dependencies.py` | 校验依赖矩阵，生成 lock，下载离线 wheelhouse |
| `environment/build.sh` | 构建可复用的 build-env/runtime-env 镜像对 |
| `environment/verify.sh` | 校验环境身份、工具、依赖和可选 GPU 执行 |
| `environment/export.sh` | 导出带 SHA-256 manifest 的环境归档 |
| `environment/load.sh` | 校验、加载并复查环境归档 |
| `package_native.sh` | 编译并打包 llama.cpp native 工具和 Python converter |
| `build_wheel.sh` | 构建项目 wheel |
| `release/build.sh` | 构建、验证并导出产品 runtime 镜像 |
| `release/verify_bundle.sh` | 验证产品 metadata、CLI、converter、native 链接和 GPU |

`internal/` 和 `lib/` 保存稳定入口使用的实现与共享函数，不作为独立用户命令。

## 常用命令

检查机器可读依赖配置：

```bash
python3 scripts/dependencies.py check
```

构建并验证默认三个 GPU 产品镜像：

```bash
./scripts/release/build.sh --no-export
```

成功时脚本退出码为 `0`，并输出 `images built and verified`。正式导出时去掉
`--no-export`，制品写入 `.release/export/`。

## 修改要求

- 依赖版本只在 `docker/variants.json` 中维护。
- 产品版本只在根 `VERSION` 中维护。
- 新增公开入口时同步更新本文件、根 README 和构建发布文档。
- 脚本输出错误时返回非零退出码，并说明失败对象。
