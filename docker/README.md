# Docker images

`Dockerfile.environment` 维护稳定的第三方环境，按 CUDA 变体生成 build-env 和
runtime-env。`Dockerfile` 使用这两类环境编译当前源码并生成最终产品 runtime。

项目直接依赖范围来自 `pyproject.toml`，Docker 精确依赖矩阵来自
`variants.json`；`docker-bake.hcl` 和 `requirements/*.lock` 是生成物：

```bash
python3 scripts/dependencies.py lock
docker buildx bake -f docker/docker-bake.hcl --print
```

默认 bake target 为 `cu118`、`cu126`、`cu130`。CPU 使用
`Dockerfile.environment.cpu` 和 `Dockerfile.cpu`，生命周期与 GPU 一致，但必须
显式构建 `cpu` target。`all` group 用于一次选择 CPU 和三个 GPU target。
