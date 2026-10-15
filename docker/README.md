# Docker 构建配置

`Dockerfile.environment` 与另一个产品仓库保持公共配方一致，由 `scripts/environment/build.sh`
使用独立上下文构建 rx-quant-env-build/runtime。环境身份见 environment-images.json。
`Dockerfile` 只输出一个 Python wheel 和对应 CUDA 的 native 工具包，由 release/build.sh 组装应用包。
variants.json 定义精确依赖，requirements 和 docker-bake.hcl 由 scripts/dependencies.py lock 生成。
公共 GPU 环境构建不通过产品 Bake 目标运行；产品编译使用 Bake。
CPU 使用 `scripts/release/build.sh cpu` 输出相同布局的应用包，支持 `--with-images`。
CPU 环境由 `scripts/environment/cpu.py` 独立构建和发布，身份记录位于 `docker/cpu-environment-images.json`。
