# Docker 构建目录

本目录维护稳定依赖环境和产品 runtime 镜像。完整发布流程见
[构建与发布](../docs/Release_packaging.md)。

## 主要文件

| 文件 | 职责 |
| --- | --- |
| `variants.json` | Python、CUDA、架构、驱动和精确依赖的权威源 |
| `Dockerfile.environment` | GPU build-env/runtime-env 环境镜像 |
| `Dockerfile` | GPU 产品构建和 runtime 安装 |
| `docker-bake.hcl` | 由依赖工具生成的 Buildx target |
| `requirements/*.lock` | 由依赖工具生成的精确依赖 lock |

`docker-bake.hcl` 和 `requirements/*.lock` 不应手工修改。

## 更新依赖矩阵

在仓库根目录修改 `docker/variants.json` 后执行：

```bash
python3 scripts/dependencies.py lock
python3 scripts/dependencies.py check
docker buildx bake -f docker/docker-bake.hcl --print
```

成功时，依赖检查退出码为 `0`，Bake 输出包含 `cu118`、`cu126` 和 `cu130`
target。

## Target

默认 target 为 `cu118`、`cu126` 和 `cu130`。

每个变体由稳定环境镜像和产品 runtime 镜像组成。源码变化只重建产品层；
`environment_version` 变化时重建稳定环境层。

产品 runtime 镜像默认设置 `LLAMA_REEX_SAGE_A8W8=1` 和
`LLAMA_REEX_SAGE_GROUP=64`，启用已编译的文本 SageAttention A8W8 路径。
