# 公共 CPU/GPU 环境

rx-lm-quant 通过版本标签复用兼容的公共环境，环境版本独立于产品 VERSION。
环境定义、构建脚本和离线材料均由本仓库维护。

## 版本与复用

公共环境名为 `rx-quant-env`，当前环境版本为固定字符串 `202610`，支持 cpu、cu118、cu126、cu130。
环境版本在 `docker/variants.json` 的 `environment_version` 中统一维护，格式为 `YYYYMM`。
它表示环境定义发布的月份，重复构建或跨月构建都保持不变；产品或算子升级也不改变环境版本。
调整基础镜像、Python、CUDA、PyTorch、ORT 等环境定义后，再改为调整当月的版本。

公共 CPU 环境统一使用 PyTorch `2.9.1+cpu`、torchvision `0.24.1+cpu` 和
torchaudio `2.9.1+cpu`，ONNX Runtime 保持 `1.23.2`。受控对比中，
Qwen3.5 MoE CPU grouped_mm 路径在 PyTorch 2.8.0 上失败，2.9.1 通过对应的
43 项模型测试和 35 项 pipeline 测试，因此 CPU 环境选择 2.9.1。
切换 Torch 版本后必须从源码重新编译原生扩展，不能复用旧 Torch 构建的 wheel。
镜像提供可覆盖的 `HOME=/tmp`、`USER=rx-quant` 和 `LOGNAME=rx-quant` 默认值，
支持使用宿主机数值 UID/GID 运行，无需为每个用户写入镜像内的 passwd。
挂载数据的访问权限仍由实际 UID/GID 和补充组决定；缓存或用户目录可通过环境变量和挂载自行指定。
每个变体提供两个标签：

- `rx-quant-env-build:202610-<变体>`：编译器、开发依赖和 ORT 构建头文件。
- `rx-quant-env-runtime:202610-<变体>`：运行依赖，供已安装的应用挂载运行。

`docker/variants.json` 定义 Python、CUDA、Torch、ONNX Runtime 和精确依赖。
环境构建入口优先复用已有版本标签，缺少对应角色的镜像时才构建。
消费环境时检查环境名称、版本、build/runtime 角色、CPU/CUDA 变体和 linux/amd64 平台；
环境验收还检查实际包版本、导入、pip check 和可选 GPU 运算。

镜像 ID 和构建来源摘要用于追踪，不作为兼容镜像复用的前提。
重新构建的镜像 ID 可以不同，兼容性由环境版本、元数据、ABI、实际依赖和行为验收判断，
不永久绑定某次构建的源码摘要或镜像 ID。
目录移动、文档或构建脚本调整不会使已有兼容镜像失效。
一个月份版本对应一套固定的环境定义。依赖、ABI 或工具链变化时使用新的环境版本，
并重新验收应用包。真实构建时间、来源提交和镜像 ID/摘要独立记录，环境版本不从当前时间生成。

当前 `202610` 尚未正式交付，允许本次内部更新在该版本下重建全部变体。
完成最终镜像、产品流程和离线归档验收后再冻结为交付基线；正式交付后不再原地替换该基线。

## 构建材料

ORT 离线头文件位于 `docker/environment/third_party/`：

- `onnxruntime/`：固定的 1.23.2 头文件。
- `onnxruntime-prepared/`：1.20.1 和 1.27.0 的已准备头文件。

每份材料保留来源、许可证、版本和 SHA256SUMS，准备时检查完整性。
公共 build 镜像统一把所需头文件准备到 `/opt/rx-quant-env/onnxruntime`。

镜像构建使用 `.release/environment-context/<环境版本>/<变体>/` 下的独立上下文，
不把产品 VERSION、pyproject 或业务源码装入公共环境。
构建来源摘要可通过下面的命令查看，它不参与已有环境的兼容性判断：

```bash
python3 scripts/environment/common.py digest
```

## 构建与验收

```bash
./scripts/environment/build.sh --gpu cu126
./scripts/environment/verify.sh --gpu cu126
```

未指定变体时仅处理 `cu118`、`cu126`、`cu130`。CPU 需显式指定：

```bash
./scripts/environment/build.sh cpu
./scripts/environment/verify.sh cpu
```

`--wheelhouse-dir DIR` 可以指定本地依赖缓存，按 cpu/cu118/cu126/cu130 分目录。
缓存中的 wheel 必须与依赖定义匹配。build 不自动导出镜像。

暂存依赖时，全部变体的 `onnxsim==0.7.0` 已核对源码会应用退出引用修复：将
`_model_executor` 的类型注解延迟为字符串，避免 `typing` 缓存间接保留原生 executor。
该修复由 `scripts/environment/patch_onnxsim_wheel.py` 检查源文件 SHA-256 后执行，
为 wheel 添加 `1rxmet` build tag，重写 `WHEEL` / `RECORD`，并更新依赖缓存校验清单；
包版本和原生扩展保持不变。未知源码会报错，不能静默套用补丁。

四个变体的 Torch 已核对源码都会应用 FX 生成源码缓存的生命周期修复：
CPU 为 `2.9.1` / `2.9.1+cpu`，`cu118` 为 `2.7.1` / `2.7.1+cu118`，
`cu126` 为 `2.8.0` / `2.8.0+cu126`，`cu130` 为 `2.10.0` / `2.10.0+cu130`。
自动生成的唯一文件名由编译代码对象持有，最后一个代码对象及其 traceback 释放后，
才回收对应源码；仍存活的函数、生成器和 traceback 可以继续查阅源码。
显式文件名和 profiler 内容哈希保留 Torch 原有缓存语义。fork 子进程保守保留继承的源码快照，
子进程新编译的源码继续正常回收，避免在 fork 前引入跨组件锁顺序。
`scripts/environment/patch_torch_wheel.py` 同样校验源文件和修复模块的 SHA-256，添加
`1rxmet` build tag 并重写 wheel 元数据，不升级 Torch、CUDA，也不修改原生库或 ABI。
该 tag 与 rx-met 保持一致，用于标识两个仓库共享的依赖补丁。
已审核版本的源文件不匹配时会报错，避免把补丁应用到未经核对的源码。
其他 Torch 版本会警告且不自动修改源码，随后仍须通过真实 FX 行为验收。
该修复针对自动生成的 FX 源码生命周期，不宣称消除所有 Torch 缓存。

环境验收在独立进程中按 Torch、onnxsim 的顺序导入，执行三次真实常量折叠并检查
ONNX 和 ORT 输出。等待解释器正常退出后，还会检查完整 stderr 中的 nanobind 泄漏告警；
退出码为 0 不足以通过此项检查。
四个配置变体都必须检查真实 GraphModule 的函数输出、重复追踪后的 FX 缓存释放，
以及存活代码和 traceback 的源码可用性。验收不因 Torch 版本未知而 `SKIP`，
也不要求特定私有补丁模块或类型；上游实现满足这些行为即可通过此项检查。
已有镜像的复用规则不变，源码修改不会修补现有镜像；受影响的旧镜像会在新增验收中报错。
发布时须按环境版本规则构建并验收修复后的环境，不能用产品运行时修改依赖私有状态代替。

## 离线导出与加载

```bash
./scripts/environment/export_runtime.sh cu126
./scripts/environment/load.sh --directory /path/to/rx-quant-env-202610 cu126

# 开发构建环境可独立导出、加载；all 同时处理 build 和 runtime。
./scripts/environment/export.sh --role all --output-dir /path/to/rx-quant-env-202610 cu126
./scripts/environment/load.sh --role all --directory /path/to/rx-quant-env-202610 cu126
```

导出和加载省略变体时同样仅处理 CUDA；CPU 使用显式参数，例如
`./scripts/environment/export_runtime.sh cpu`。

导出默认写入 `.release/runtime-images/202610/`，`--role` 默认值为 `runtime`。
Docker 归档名称为 `rx-quant-env-<角色>-202610-<变体>-linux-amd64.docker.tar.gz`，
例如 `rx-quant-env-build-202610-cu126-linux-amd64.docker.tar.gz`。
镜像归档是交给 `docker load` 的镜像本体；同名 `.sha256` 用于单个归档的完整性校验，
同名 `.json` 记录镜像来源、环境类型和归档校验值，以及从对应镜像采集的实际环境信息：
操作系统、架构、Python、CUDA、cuDNN、PyTorch、torchvision、torchaudio、ONNX、ONNX Runtime、
NumPy 和完整的 Python、系统依赖清单。README 说明文件用途、校验和加载方式。
环境目录不再生成 `manifest.json` 和聚合 `SHA256SUMS`；再次导出时会清理这两个旧文件，
已有归档和独立 `.sha256` 保留，加载时仍兼容旧校验清单。
产品应用归档继续使用 `.tar.gz`，Docker 镜像归档使用 `.docker.tar.gz`，加载方式为 `docker load`。
这些文件属于构建输出，不写回仓库配置。

产品 `install.sh` 不要求环境归档的 `.json` 和 `.sha256`；
仅提供 Docker 归档也可离线安装。存在 `.sha256` 时优先检查，并兼容读取旧目录的 `SHA256SUMS`，
已有校验记录错误仍会阻止安装。缺少这些辅助文件时检查 gzip 完整性，
由 Docker 加载镜像内容，再检查实际镜像的环境元数据。
应用包自身的 `manifest.json`、包内 `SHA256SUMS` 和已安装内容的校验仍为必需，
不属于这些可选环境辅助文件。
已有兼容版本标签时直接复用。
旧的无标签归档可以根据本次 docker load 返回的镜像引用验证并补齐版本标签。

产品发布使用 `--with-env` 时，将 runtime 归档放入产品目录平级的
`<环境名>-<环境版本>/`，后续兼容的应用包可以复用该目录。
内部构建还可以通过 `--build-env-dir DIR` 与 `--runtime-env-dir DIR` 导入环境。
用户通常直接运行应用包 install.sh；应用包要求环境版本标签，不锁定某次构建的镜像 ID。

已有归档经过完整性检查后复用，损坏归档报错，不自动覆盖。
兼容环境的重新导出文件可以继续用于同一应用包，归档文件校验值独立维护。
构建和导出不会自动删除旧环境。清理旧镜像和归档前，应确认容器引用并保留所需的回退材料；
不要求永久保存所有历史副本。新版本通过正常构建和导出生成，使标签、内部环境元数据和归档名一致。
不能仅将旧镜像重新打标签作为新环境版本。
完整交付命令见 [应用包发布](Release_packaging.md)。

## 产品验收

环境验证不能替代产品验收：还需验证真实模型转换、量化、imatrix/PPL 和支持的算法路径，
以及离线安装、非 root、只读挂载、重复安装、失败恢复和错误环境拒绝。

冻结基线前，记录本次实际验收的 build/runtime 镜像 ID，并在这些最终镜像中运行真实
GraphModule 生命周期检查、产品流程和重复运行检查。导出归档后还须重新加载并复验，
核对归档校验值与实际加载的镜像，避免把旧缓存归档作为新环境交付。
这些检查完成前不能仅凭环境标签、依赖版本或单元测试宣布基线验收通过。
