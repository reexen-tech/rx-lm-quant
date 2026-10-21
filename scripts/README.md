# 工具脚本

- environment/build.sh、verify.sh：准备和验证公共 GPU 环境。
- environment/export_runtime.sh、export.sh：导出公共 runtime 归档，记录固定镜像身份。
- environment/load.sh：校验并导入公共 runtime。
- environment/common.py：两仓库独立保存的公共环境定义；runtime_archives.py 处理独立归档的导出和加载。
- release/build.sh：默认只构建应用包并执行离线安装自检，输出 .release/export/rx-lm-quant-v<VERSION>/；--with-env 将运行环境归档导出或复用到平级环境目录。
- release/verify_bundle.sh：验证应用安装目录及 GPU 流程。
- release/artifacts.py、verify_install.py、verify_runtime_archive.py：维护者实现，不独立交付给用户。

详见 [发布说明](../docs/Release_packaging.md) 和 [公共环境](../docs/Shared_environment.md)。

CPU 使用 `scripts/release/build.sh cpu` 输出相同布局的应用包，支持 `--with-env`。
CPU 环境由 `scripts/environment/cpu.py` 独立构建和发布，身份记录位于 `docker/cpu-environment-images.json`。
