# rx-lm-quant 应用包发布

只更新产品版本时，修改仓库根目录的 `VERSION`，并在 `CHANGELOG.md` 中为该版本填写
唯一且非空的 `## [<版本>]` 章节。发布脚本将产品版本传给 Docker Bake，无需重新生成
Bake 配置或依赖锁文件。

公共 `rx-quant-env` 的版本由 `docker/variants.json` 中的 `environment_version` 指定。
CPU、cu118、cu126 和 cu130 按变体交付和校验。环境定义和构建材料由本仓库维护，
应用安装与环境发布独立。环境版本和复用规则见[公共环境](Shared_environment.md)。

## 日常发布

本机准备好对应版本标签的 build/runtime 镜像后执行：

```bash
./scripts/release/build.sh cu118 cu126 cu130
```

省略变体时默认仅构建 `cu118`、`cu126`、`cu130`；CPU 必须显式指定 `cpu`，
也可与 CUDA 变体同时选择，例如 `./scripts/release/build.sh cpu cu126`。

新构建机器可直接指定已归档的环境目录，两个参数可以指向同一目录：

```bash
./scripts/release/build.sh cu126 \
  --build-env-dir /path/to/environment-images \
  --runtime-env-dir /path/to/environment-images
```

本地已有兼容版本标签时直接复用；缺少时校验并加载对应归档，不要求 `.json` 身份记录。
实际环境的版本、角色、变体或平台不符时直接报错。两个目录参数用于复用环境，不会重新构建镜像；只有 `--with-env` 会自动导出缺失的 runtime 归档。

脚本核对环境元数据、Python ABI 和实际运行依赖，在对应 build 环境中生成一个 Python wheel 和对应 CUDA 的 native 工具包，
组装应用包，并在纯 runtime 中实际离线安装、自检。默认不生成公共环境交付目录，不执行 docker save。
输出目录为 `.release/export/rx-lm-quant-v<VERSION>/`。每个应用包默认在独立临时目录
完成安装验收，成功或失败后自动清理，不受已有安装目录影响。

产品交付目录可以存在，脚本只检查本次所选变体的目标应用归档是否已存在。
未指定 `--replace` 且任一目标归档重名时，在调用 Docker、编译或导出前一次性报告所有冲突。
不同变体可分批追加到同一产品目录，例如先构建 CPU 并附带环境，再追加默认 CUDA 包：

```bash
./scripts/release/build.sh cpu --with-env
./scripts/release/build.sh
```

上述命令要求本机已准备好对应的 build/runtime 镜像。第二次构建保留 CPU 归档及其校验文件，
追加三个 CUDA 归档；未带 `--with-env` 不会补齐 CUDA 环境附件。
CPU 环境附件保存在公共 `rx-quant-env-202610/`；后续附带 CUDA 环境时追加相应变体。

使用 `--replace` 时，仅替换本次所选变体的目标归档及其 `.sha256`。
本次全部目标先在暂存区完成构建和安装验收，再发布到产品目录；构建或发布失败时保留或恢复原有产物。
未选择的归档、已解压的应用目录及目录内其他内容保留，已有安装目录和环境不受此参数影响。
成功发布时会更新产品目录的通用 `README.md`，列出目录内实际已有变体及安装步骤。
首次成功发布到旧版产品目录时，会清理原外层 `CHANGELOG.md`、`release.json`
和聚合 `SHA256SUMS`，并为保留的旧归档补齐缺少的独立 `.sha256`。
旧聚合清单中有对应摘要时，补齐前必须通过校验；旧归档不匹配则发布失败，原目录保持。
包内及已解压应用目录中的同名文档和校验文件保留。
展开的应用及临时验收内容位于 `.release/staging/`，完成后自动清理。
产品发布和环境导出的互斥锁位于 `.release/locks/`，不写入 `export/` 或环境交付目录。
锁按输出目录的规范绝对路径区分，构建结束自动释放，锁文件保留以供后续复用。
自定义输出目录时优先复用上层的 `.release/locks/`；否则在输出父目录建立 `.release/locks/`。
路径包含 `export/` 时，工作目录放在其外层，嵌套的交付目录也不会包含锁文件。

应用包包含 install.sh、README、当前版本 CHANGELOG、manifest、SHA256SUMS、wheels、examples 和 native。
用户运行 install.sh 后按 README 使用原生 Docker 命令，不提供 run.sh。
同版本重新安装或修复安装内容时，使用 `./install.sh --replace`；先安装自检，再替换同名目录，
替换失败时恢复原安装，其他版本保留。
每个变体的应用包只生成对应的一套启动命令；安装器核对环境元数据并准备可读的版本标签，用户无需填写长 SHA-256。

LM 的安装布局包含 python/、bin/、lib/、examples/ 和安装时生成的 docker.env。
Docker 启动时用 `--env-file` 读取该文件，自动配置 PATH 和 PYTHONPATH，容器内直接使用 `rx-lm-quant`。定制 GGUF 模块随 native 包交付，
SageAttention 默认值来自应用 manifest，缓存身份包含产品源码、native 和公共 runtime 身份。

## 首次离线交付

本机已有匹配的 build/runtime 镜像时，一条命令生成应用包及镜像附件：

```bash
./scripts/release/build.sh --with-env cu126
```

省略 `cu126` 时处理全部三个 CUDA 变体。归档默认缓存于 `.release/runtime-images/<环境版本>/`：
已有完整归档则校验复用，缺失则从本机版本标签 自动导出。删除 `.release` 后也可重新执行，
无需先手动导出镜像。Docker 中的环境镜像和构建缓存不会随 `.release` 删除；脚本不会重建已发布环境。

需要复用共享盘归档时，加上 `--runtime-env-dir /path/to/public-runtime-archives`。
带 `--with-env` 时，该目录不存在会自动创建；已有归档损坏时会报错，不会覆盖。
本机缺少 build 镜像时，用 `--build-env-dir` 指定归档目录。缺少 runtime 镜像时，脚本从
`.release/runtime-images/<环境版本>/` 导入，归档位于其他目录时用 `--runtime-env-dir` 指定。

交付目录布局如下，产品与公共环境独立，应用包内部不嵌入镜像：

```text
.release/export/
├── rx-lm-quant-v<VERSION>/
│   ├── README.md
│   ├── rx-lm-quant-v<VERSION>-cpu-linux-amd64.tar.gz
│   ├── rx-lm-quant-v<VERSION>-cpu-linux-amd64.tar.gz.sha256
│   ├── rx-lm-quant-v<VERSION>-cu126-linux-amd64.tar.gz
│   └── rx-lm-quant-v<VERSION>-cu126-linux-amd64.tar.gz.sha256
└── rx-quant-env-202610/              # --with-env 导出或复用所选 CPU/CUDA 变体
    ├── rx-quant-env-runtime-202610-cpu-linux-amd64.docker.tar.gz
    ├── rx-quant-env-runtime-202610-cpu-linux-amd64.docker.tar.gz.json
    ├── rx-quant-env-runtime-202610-cpu-linux-amd64.docker.tar.gz.sha256
    ├── rx-quant-env-runtime-202610-cu126-linux-amd64.docker.tar.gz
    ├── rx-quant-env-runtime-202610-cu126-linux-amd64.docker.tar.gz.json
    ├── rx-quant-env-runtime-202610-cu126-linux-amd64.docker.tar.gz.sha256
    └── README.md
```

`--with-env` 只附带所选变体的运行环境，不附带构建环境镜像。
归档通过硬链接或复制放入产品目录平级的 `<环境名>-<环境版本>/`；已有环境校验复用、
按变体补齐，不覆盖其他变体或版本。不带此参数时已有环境目录保持原样。

首次离线交付同时提供产品目录和对应环境目录；后续已安装相同环境的用户只需产品目录。
在产品目录内解压所选应用包并运行包内 `install.sh`，安装器自动查找平级环境目录；
也支持将解压后的应用目录与环境目录直接平级放置，或使用 `--runtime-image FILE` 显式指定归档。
产品目录生成通用 `README.md`、应用归档及各自的 `.sha256`；README 说明文件用途、
已提供的 CPU/CUDA 变体、宿主机条件、归档校验与解压、环境目录布局和安装步骤，
分批追加变体时会同步更新。不生成外层 CHANGELOG、`release.json` 或聚合 `SHA256SUMS`。
版本、变体和环境要求由每个应用包内的
`manifest.json` 描述，使用说明和当前版本日志分别保存在包内 README、CHANGELOG 中，
包内 `SHA256SUMS` 校验应用文件；wheel、examples 和 native 仍随应用包完整交付。
所需运行环境的完整归档文件名也列在包内 README 中。

分发或解压前，在应用归档所在目录检查对应的独立校验文件，例如 1.0.0 的 CPU 包：

```bash
sha256sum -c rx-lm-quant-v1.0.0-cpu-linux-amd64.tar.gz.sha256
```

公共环境导出目录生成 README 和每份归档的三个文件：
`.docker.tar.gz` 为 Docker 镜像归档，追加 `.sha256` 的文件供传输完整性校验，
追加 `.json` 的文件记录镜像来源、环境类型和归档校验值，以及对应镜像的实际系统、
主要组件版本和完整的 Python、系统依赖清单。README 说明文件用途、校验和加载方式。
环境归档的 `.json` 和 `.sha256` 均为辅助文件，
不是产品 `install.sh` 的必需输入；仅提供 Docker 归档也可离线安装。
环境目录不生成 `manifest.json` 和聚合 `SHA256SUMS`，重新导出到旧目录时会移除这两个旧文件。
应用包继续使用 `.tar.gz`，Docker 镜像归档使用 `.docker.tar.gz`；应用归档校验不绑定环境归档文件的字节校验值。

### 环境标签与文件校验

应用包通过版本标签要求公共环境，不绑定本地镜像 ID、构建脚本摘要或归档文件的 SHA256。
镜像 ID 自动记录在构建资料中，供问题排查和编译缓存判断使用。

环境归档实际 SHA256 保存在同名 `.sha256` 和环境说明 `.json` 中。
安装器支持环境归档同名 `.sha256`（一行 SHA256 或标准 sha256sum 格式），以及归档同目录
旧版 `SHA256SUMS` 中对应文件的记录。有校验记录时必须通过检查；没有记录时检查 gzip 完整性，
由 Docker 加载并验证镜像内容。存在的校验文件格式错误或摘要不匹配仍会阻止安装。
应用包自身的 `manifest.json`、包内 `SHA256SUMS` 和已安装内容的校验不属于可选环境辅助文件，
继续作为应用完整性检查的一部分。

安装器验证本次实际导入镜像的环境名称、版本、runtime 角色、CUDA/CPU 变体和平台，
再补齐公共版本标签。安装中的容器使用本次解析出的同一个本地镜像，避免标签变化影响单次安装。
宿主机无需 Python。相同环境版本下重新构建的兼容镜像可以复用，错误角色或变体会被拒绝。

配置 `--runtime-base-url` 后，安装器下载对应归档，并尝试下载 `<归档URL>.sha256`。
校验文件返回 404/410 时按无校验文件处理，网络错误、其他 HTTP 错误或校验失败停止安装。
下载通过加载和环境检查后才写入缓存。更新兼容环境的归档不要求重新生成应用包。

独立环境导出和加载命令采用相同的版本标签约定，不要求仓库内存在镜像身份记录。

## 参数与版本记录

- `--build-env-dir DIR`：缺少本地 build 镜像时，从该目录导入；未指定时要求镜像已在本机。
- `--runtime-env-dir DIR`：运行环境归档的导入、复用及自动导出缓存，默认 `.release/runtime-images/<环境版本>/`。
- `--with-env`：向产品目录平级的环境目录附带所选变体的运行环境镜像，缺少归档时自动导出；CPU/GPU 共用 `rx-quant-env-202610/`，默认关闭。
- `--jobs N`：编译并行数，默认 8。
- `--output-dir DIR`：最终产品交付目录；环境附件放在其父目录下的 `<环境名>-<环境版本>/`。
- `--install-prefix DIR`：指定并保留安装验收目录；默认使用临时目录并自动清理。
- `--skip-build`：源码和 build/runtime 身份完全匹配时复用已有编译产物，重新组装交付文档。
- `--replace`：验收通过后，仅替换本次所选变体的同名应用归档及其 `.sha256`；保留未选择的归档、已解压应用目录及其他内容，不覆盖已有安装目录或环境。
- `--runtime-base-url https://...`：预留固定归档下载地址，当前留空、离线交付。

根 CHANGELOG 保留历史；打包前按 VERSION 校验并提取唯一且非空的当前版本，
应用包和安装目录内的 CHANGELOG 均只保留当前版本内容，产品外层不再放置 CHANGELOG。
已安装内容参与完整性校验。

本机已有对应的 build 环境镜像时，可以在仓库根目录向 Docker Bake 显式传入 `VERSION`，
构建 wheel 和 native 工具包。

```bash
VERSION="$(cat VERSION)" docker buildx bake -f docker/docker-bake.hcl cu126
```

产物位于 `.release/artifacts/<产品版本>/<环境版本>/cu126/`。应用包的组装与验收由发布脚本
完成，步骤见[日常发布](#日常发布)。

## 验证

需要保留安装结果用于 GPU 或示例验证时，构建时显式指定验收目录。
已有不同内容的目录不会被构建脚本覆盖，请使用新目录：

```bash
./scripts/release/build.sh cu126 --replace --install-prefix .release/installed-validation
./scripts/release/verify_bundle.sh --install-prefix .release/installed-validation --gpu --gpu-device 0 cu126
```

构建时自检使用非 root、断网、只读应用挂载；GPU 验证单独运行。发布前还需运行真实 examples，
检查默认 runtime 复用、归档导入、重复安装、失败恢复、目录迁移、升级和回滚。

## CPU 发布

CPU 和 GPU 使用同一套应用包构建、install.sh、manifest、当前版本 CHANGELOG 和校验规则。
默认不指定变体时仍构建三个 CUDA 包；CPU 需要显式指定 `cpu`：

```bash
./scripts/release/build.sh cpu --with-env
```

CPU 使用公共环境 `rx-quant-env` 的 `202610` 版本，依赖 Python 3.10；
PyTorch 固定为 `2.9.1+cpu`，torchvision 为 `0.24.1+cpu`，torchaudio 为 `2.9.1+cpu`，
ONNX Runtime 为 `1.23.2`；完整依赖由 `docker/variants.json` 维护。
Transformers 5.5.1 的 Qwen3.5 MoE CPU 路径依赖 grouped matrix multiplication，
PyTorch 2.8.0 缺少对应 CPU 实现，因此公共 CPU 采用 2.9.1。
该版本已通过同一依赖环境下的 43 项模型数值及小模型测试、35 项 pipeline 测试。
环境镜像标签为 `rx-quant-env-build:202610-cpu` 和 `rx-quant-env-runtime:202610-cpu`。
首次准备 CPU 环境时执行：

```bash
./scripts/environment/build.sh cpu
./scripts/environment/export_runtime.sh cpu
```

环境构建使用独立上下文，不包含产品 VERSION 或应用源码。构建不自动导出，
导出元数据和归档校验文件写入输出目录；后续产品版本按环境标签复用兼容镜像。
`--wheelhouse-dir DIR` 可指定已有 CPU 依赖 wheel，缺少的依赖在环境构建时下载。
同一版本的兼容重建不改变应用环境要求；环境定义变化时更新公共月份版本，并重新验证应用包。

CPU 发布支持与 GPU 相同的 `--build-env-dir`、`--runtime-env-dir`、`--output-dir`、`--install-prefix`、
`--jobs`、`--skip-build`、`--replace`、`--with-env` 和下载地址参数。
需要在其他构建机器复用 build 镜像时，可执行 `scripts/environment/export.sh cpu --role all`，
build 和 runtime 分别输出独立 `.docker.tar.gz`，以及完整归档名后追加的 `.json` 和 `.sha256` 文件；应用交付只附带 runtime。

默认 CPU 编译产物位于 `.release/artifacts/<产品版本>/202610/cpu/`，
交付目录为 `.release/export/rx-lm-quant-v<产品版本>/`。
应用包名为 `rx-lm-quant-v<产品版本>-cpu-linux-amd64.tar.gz`，包含一个 Python wheel 和 CPU native 包，
配套同名 `.sha256`。CPU 和 GPU 应用包可增量追加到同一产品目录，单独重建 CPU 时
`--replace` 只替换 CPU 归档及其校验文件；CPU 环境附件位于平级的 `rx-quant-env-202610/`。
不再生成预装应用的 CPU 产品镜像。日志统一从根 CHANGELOG 提取，旧 CHANGELOG 模板已移除。

用户执行 `install.sh` 后，按包内 CPU README 挂载应用和数据运行；无需 NVIDIA 驱动、CUDA 或 `--gpus`，
不启用 Sage CUDA 默认值。安装验收使用非 root、断网、只读挂载，并检查 CPU native 工具不依赖 CUDA 库：

```bash
./scripts/release/build.sh cpu --replace --install-prefix .release/installed-cpu-validation
./scripts/release/verify_bundle.sh cpu --install-prefix .release/installed-cpu-validation
```

环境管理和应用发布均使用统一入口，显式填写 `cpu`，也可同时指定 CUDA 变体。
旧的完整产品镜像参数（例如 `--image-repository`、`--no-export`、`--skip-gpu-verify`）不再用于应用发布。

已有 `v1` 公共环境及 `deps-v2` 私有 CPU 镜像和归档保留。新环境按定义正常构建，
不将旧镜像直接改标签作为新版本；新产品包需要匹配的 `202610` 环境。
