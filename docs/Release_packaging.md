# Docker 构建与发布

## 生命周期

构建分为稳定依赖环境和当前产品源码两个生命周期：

```text
Dockerfile.environment
  NVIDIA devel -> build-env
  NVIDIA base/runtime -> runtime-env

Dockerfile
  build-env   -> native tar + project wheel
  runtime-env -> install project artifacts -> user runtime
```

环境版本默认是 `deps-v2`，只有 CUDA、Python、Torch、Ubuntu、工具链或锁定依赖
变化时递增。普通源码和产品版本变化继续复用已有环境镜像。

## 依赖矩阵

项目直接依赖及其兼容范围维护在 `pyproject.toml`。Docker 环境的完整精确依赖
矩阵只在 `docker/variants.json` 中手工维护；以下文件由
`python3 scripts/dependencies.py lock` 生成，不应直接修改：

- `docker/docker-bake.hcl`
- `docker/requirements/build.lock`
- `docker/requirements/cpu-py310.lock`
- `docker/requirements/cu118-py310.lock`
- `docker/requirements/cu126-py310.lock`
- `docker/requirements/cu130-py312.lock`

环境构建会下载精确 wheel，验证包名、版本、Python/platform tag 和 SHA-256，
然后离线安装。产品构建只安装项目产物，不访问 Python package index。

## 环境镜像

```bash
./scripts/environment/build.sh --no-export
./scripts/environment/verify.sh --gpu
```

每个变体对应一对镜像：

```text
rx-lm-quant-build-env:deps-v2-cu118
rx-lm-quant-runtime-env:deps-v2-cu118
```

`cu126` 和 `cu130` 同理。导出或加载可搬运环境：

CPU 环境使用 `rx-lm-quant-build-env:deps-v2-cpu` 和
`rx-lm-quant-runtime-env:deps-v2-cpu`，不包含 CUDA 工具链或 NVIDIA wheel。
CPU 环境不是默认目标，需要执行 `./scripts/environment/build.sh --no-export cpu`。

```bash
./scripts/environment/export.sh
./scripts/environment/load.sh --directory .release/environment-images/deps-v2
```

## 产品镜像

默认构建并验证三个 GPU 变体：

```bash
./scripts/release/build.sh
```

CPU 是可选变体：

```bash
./scripts/release/build.sh cpu
```

单独构建一个变体：

```bash
./scripts/release/build.sh --no-export cu126
```

默认输出目录 `.release/export/` 包含三个 GPU `tar.zst`、examples、镜像 manifest、
README、ChangeLog 和统一 `SHA256SUMS`。

## 验收范围

每个变体均检查：

- 环境角色、环境版本、CUDA/Python/Torch 版本；
- `pip check` 和项目 wheel 版本；
- `rx-lm-quant --help`；
- converter、GPTQ/AWQ/SmoothQuant/SpinQuant exporter 和 GPTQ validator 的
  `--help` 及完整 Python 导入链；
- 四个 native 工具及其动态库解析；
- GPU Torch 张量运算和 native 工具启动。

本机高版本驱动上的成功不能证明最低驱动承诺。520.61.05、560.35.05 和
580.126.20 仍应在对应最低驱动机器上单独验收。
