# 构建与发布

本文档面向维护者，说明稳定依赖环境、native 制品、产品 runtime 镜像和发布归档。
命令均从仓库根目录执行。

## 前置条件

- Linux x86_64；
- Docker 和 Buildx；
- `zstd`、Python 3 和 Git；
- 构建 GPU 镜像时可访问对应 CUDA/PyTorch 软件源；
- 执行 GPU 验证时具有 NVIDIA GPU、Container Toolkit 和兼容驱动。

CPU target 不要求 NVIDIA GPU。仅构建不代表 GPU runtime 已通过验证。

## 生命周期

构建分为两个生命周期：

```text
Dockerfile.environment
  NVIDIA devel        -> build-env
  NVIDIA base/runtime -> runtime-env

Dockerfile
  build-env   -> native tar + project wheel
  runtime-env -> install project artifacts -> product runtime
```

稳定环境由 `environment_version` 标识。CUDA、Python、Torch、Ubuntu、工具链或精确
依赖变化时更新环境版本。普通源码和产品版本变化继续复用现有环境镜像。

## 权威配置与生成文件

| 内容 | 权威源 |
| --- | --- |
| 产品版本 | `VERSION` |
| Python 直接依赖范围 | `pyproject.toml` |
| 镜像、CUDA、Python、架构、驱动、精确依赖 | `docker/variants.json` |
| native 产品宏 | `scripts/package_native.sh` |

以下文件由 `scripts/dependencies.py` 生成，不应手工修改：

- `docker/docker-bake.hcl`；
- `docker/requirements/build.lock`；
- `docker/requirements/cpu-py310.lock`；
- `docker/requirements/cu118-py310.lock`；
- `docker/requirements/cu126-py310.lock`；
- `docker/requirements/cu130-py312.lock`。

修改 `docker/variants.json` 后执行：

```bash
python3 scripts/dependencies.py lock
python3 scripts/dependencies.py check
```

检查成功时退出码为 `0`。环境构建会校验 wheel 名称、版本、Python/platform tag 和
SHA-256，并在产品构建阶段离线安装 Python 依赖。

## Native 产品合同

`scripts/package_native.sh` 显式设置产品宏，不依赖 `llama.cpp` 的 CMake 默认值。

| 开关 | 值 | 用途 |
| --- | --- | --- |
| `GGML_USE_REEX_Q64` | `ON` | block-64 权重量化 |
| `GGML_REEX_BF16_SCALE` | `ON` | 权重和运行时 activation scale 使用 BF16 |
| `GGML_REEX_LUT` | `ON` | REEX LUT 数学路径 |
| `GGML_REEX_LUT_SFU` | `ON` | DSP SFU 定点 LUT |
| `GGML_REEX_LUT_SFU_TANH` | `ON` | 专用 tanh/sigmoid/silu LUT |
| `GGML_REEX_LUT_DIV_HIGH_PRECISION` | `ON` | DSP SFU 高精度除法 |
| `GGML_REEX_BF16_PIPELINE` | `ON` | 层间 BF16 activation pipeline |
| `GGML_REEX_GDN_STEP_BF16` | `ON` | GDN BF16 state 和 GEMM |
| `REEX_SAGE_A8W8` | `ON` | 编译文本 SageAttention；运行时默认关闭 |
| `REEX_HW_CONVERT` | `ON` | 构建离线硬件权重转换工具 |

发布构建显式关闭单算子 native LUT fallback、REEX GEMM、BF16 FMA、Linear
Attention fixed simulation、GDN state quant、TurboQuant、视觉 SageAttention、
视觉 PPL 和 GEMM datagen。多项式 LUT 参数不参与产品 SFU 配置。

`REEX_Q64_HW_DUMP` 仅用于诊断，产品构建不定义该宏。

## 构建稳定环境

默认构建并验证三个 GPU 环境镜像对，不导出归档：

```bash
./scripts/environment/build.sh --no-export
```

CPU 环境需要显式选择：

```bash
./scripts/environment/build.sh --no-export cpu
```

每个 target 生成匹配的 build-env/runtime-env。示例：

```text
rx-lm-quant-build-env:deps-v2-cu126
rx-lm-quant-runtime-env:deps-v2-cu126
```

命令退出码为 `0`，且日志显示环境验证通过时，环境镜像对可供产品构建使用。

## 导出和加载稳定环境

导出默认 GPU 环境：

```bash
./scripts/environment/export.sh
```

默认输出目录为 `.release/environment-images/<environment_version>/`，包含环境归档、
manifest、README 和 `SHA256SUMS`。

在另一台机器加载并验证：

```bash
./scripts/environment/load.sh \
  --directory .release/environment-images/deps-v2
```

加载脚本会先校验 SHA-256，随后加载镜像并重新执行环境验证。

## 构建产品镜像

构建、验证并导出三个 GPU runtime 镜像：

```bash
./scripts/release/build.sh
```

只构建和验证，不导出：

```bash
./scripts/release/build.sh --no-export
```

构建 CPU 或单个 GPU 变体：

```bash
./scripts/release/build.sh cpu
./scripts/release/build.sh --no-export cu126
```

缺少稳定环境镜像时，发布脚本会先构建对应环境。也可以通过
`--environment-dir DIR` 从已导出的环境归档加载。

## 产品验证

每个 target 验证以下内容：

- 镜像身份、产品版本和环境版本；
- CUDA、Python 和 Torch 版本；
- `pip check` 和 wheel 版本；
- `rx-lm-quant --help`；
- converter、方法 exporter、validator 及 Python 导入链；
- native 工具和动态库解析；
- Torch 张量运算和可选 GPU 执行。

成功时发布脚本退出码为 `0`，并输出 `images built and verified`。最低驱动兼容性
需要在对应最低驱动环境中单独验收。

## 发布制品

默认输出目录 `.release/export/` 包含：

- 每个 target 的 `tar.zst` 镜像归档；
- `examples/`；
- `image-manifest.json`；
- 发布 README 和 ChangeLog；
- `SHA256SUMS`。

发布脚本在写入最终文件名前使用 `.partial` 文件，并对压缩归档和完整
`SHA256SUMS` 执行校验。发布包使用方式由
`packaging/release-bundle/README.md.in` 维护。

## 版本发布检查

1. `VERSION` 与目标版本一致。
2. `docker/variants.json` 和生成 lock 一致。
3. `CHANGELOG.md` 包含用户可见变化和兼容性说明。
4. 内嵌源码的来源基线和许可证保持一致。
5. 目标环境镜像已验证。
6. 产品镜像构建与验证通过。
7. `SHA256SUMS` 严格校验通过。
8. 最低驱动环境的验证结果已记录。
