# 工具脚本

- environment/build.sh、verify.sh：准备和验证公共 CPU/GPU 环境。
- environment/export_runtime.sh、export.sh：导出公共 `.docker.tar.gz` 归档，默认 runtime；`--role build|runtime|all` 选择环境角色。
- environment/load.sh：校验并导入公共环境，`--role` 默认 runtime。
- environment/common.py：公共环境定义和构建入口；runtime_archives.py 处理独立归档的导出和加载。
- release/build.sh：默认只构建应用包并执行离线安装自检，输出 .release/export/rx-lm-quant-v<VERSION>/；产品目录 README 说明变体选择及安装步骤，--with-env 将运行环境归档导出或复用到平级环境目录。
- release/verify_bundle.sh：验证应用安装目录及 GPU 流程。
- release/artifacts.py、verify_install.py、verify_runtime_archive.py：维护者实现，不独立交付给用户。

详见 [发布说明](../docs/Release_packaging.md) 和 [公共环境](../docs/Shared_environment.md)。

CPU 使用 `scripts/release/build.sh cpu` 输出相同布局的应用包，支持 `--with-env`。
CPU 环境由相同的公共定义和入口构建，显式指定 `cpu`；固定月份版本 `202610` 与 GPU 共用。
