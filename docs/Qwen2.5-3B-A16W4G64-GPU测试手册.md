# Qwen2.5-3B-Instruct A16W4G64-GPU 测试使用说明

本文说明如何在 Linux 服务器上加载 runtime 镜像，完成 Qwen2.5-3B-Instruct 的 A16W4G64 量化，并在 NVIDIA GPU 上记录生成结果、WikiText-2 困惑度、prefill / decode 吞吐和整卡功耗。

源码地址：[https://github.com/reexen-tech/rx-lm-quant](https://github.com/reexen-tech/rx-lm-quant)

完成后，工作目录中应有量化 GGUF、`reports/manifest.json`、含整数路径日志的困惑度记录、三份吞吐日志和一份功耗采样。512 上下文、8 个块的困惑度用于确认本次评测可以出数。比较不同量化时，数据集、上下文长度和块数必须相同。

A16W4G64 在本仓库中的做法是：权重收成 `Q4_0_64`，每 64 个元素一组、4 bit 存储；运行时设置 `LLAMA_REEX_A16W4G64=1`，激活按同一组量化成 int16，与 int4 尾数做整数点积，int32 累加后再乘权重 scale 和激活 scale。计算在 CUDA core 上。未设置该变量时，同一份权重走 int8 激活的 MMVQ。组大小固定为 64。镜像默认启用 SageAttention A8W8。本文的 `qwen_run` 将其关闭，使矩阵乘走 A16W4G64。用户指南中的 `docker run` 未设置这两个环境变量，后续步骤使用 `qwen_run`。

宿主机不安装 CUDA Toolkit、CMake 或 Python 虚拟环境。转换、量化和推理在镜像内完成。模型和结果通过目录挂载放在数据盘上。原始权重大约 6.2 GB，量化结果大约 1.6 GB，中间浮点 GGUF 另占数 GB，`$WORK` 所在磁盘至少保留 40 GB。Docker 数据目录通常位于根分区，只存放镜像。发布包放在数据盘。

文中变量如下：


| 变量       | 含义                        |
| -------- | ------------------------- |
| `$WORK`  | 数据盘上的工作目录。后续命令沿用此值        |
| `$IMAGE` | 已加载的 runtime 镜像标签         |
| `$GGUF`  | 容器内的量化模型路径。量化完成后方可用于生成和评测 |




## 1. 宿主机环境

要求 Linux x86_64 和一张 NVIDIA GPU。先查看系统、磁盘和显卡：

```bash
uname -m
df -h
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
docker ps
command -v nvidia-ctk
```

`uname -m` 应为 `x86_64`。`nvidia-smi` 已打印显卡名称、计算能力和驱动版本时，跳过驱动安装，不重启。`docker ps` 可以执行（列表允许为空）时，跳过 Docker 安装。`nvidia-ctk` 有输出时，跳过 NVIDIA Container Toolkit 安装。在共享机器上重新安装驱动会中断其他使用者。

从 `df -h` 选择剩余空间不少于 40 GB 的挂载点。下例使用 `/mnt/data1/qwen25-a16w4`，执行前改为本机路径。许多机器没有 `/data`，直接创建该目录会因权限失败。

```bash
export WORK=/mnt/data1/qwen25-a16w4
mkdir -p "$WORK/models" "$WORK/datasets" "$WORK/workspace/tmp" "$WORK/workspace/bench" "$WORK/release"
```

`echo "$WORK"` 应打印所选目录。新开终端后，重新执行该赋值，以及后面的 `IMAGE` 和 `qwen_run`。

上述检查未通过时，再安装对应组件。安装命令按 Ubuntu / Debian 书写。容器使用镜像内的 CUDA，本机是否安装 `nvcc` 不影响镜像选择。

`nvidia-smi` 不存在时安装驱动。先查看推荐版本，将 `XXX` 替换为列出的版本号，然后重启：

```bash
sudo ubuntu-drivers devices
sudo apt-get install -y nvidia-driver-XXX
sudo reboot
```

重启后重新执行本节开头的 `nvidia-smi` 查询。

`docker ps` 失败时安装 Docker Engine 和 `zstd`。软件源采用 Docker 文档中的 apt 配置：

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl zstd
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
sudo tee /etc/apt/sources.list.d/docker.sources <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
```

将当前用户加入 `docker` 组后，退出并重新登录。重新登录后执行 `docker ps`，确认当前用户可以直接运行 Docker，再继续后续步骤。`sudo docker run --rm hello-world` 能打印欢迎信息，表示 Docker 服务可用。后续命令仍由当前用户执行。

`nvidia-ctk` 不存在，或后文带 `--gpus all` 的命令报告找不到驱动或 runtime 时，安装 NVIDIA Container Toolkit：

```bash
sudo apt-get install -y --no-install-recommends ca-certificates curl gnupg2
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```



## 2. 源码与发布包

镜像加载方式以仓库用户指南为准：[docs/user-guide.md](user-guide.md)。发布包内的对应说明由 `packaging/release-bundle/README.md.in` 生成。

`git clone` 取得源码和文档，其中不包含 runtime 镜像。仓库 Release 页面也可能没有附件。克隆失败或仓库不可访问时，可以跳过克隆，不影响后续量化。本机已有源码时，不重复克隆。

```bash
cd "$WORK"
git clone https://github.com/reexen-tech/rx-lm-quant.git
```

发布包是一个目录，由发布方提供。目录中应包含 `SHA256SUMS`，以及该校验文件列出的全部分件，通常有 `README.md`、`ChangeLog.md`、`image-manifest.json`、`examples/` 和一个或多个 `tar.zst`。将这些文件按原相对路径放入 `$WORK/release`。若只复制一个 `tar.zst` 和 `SHA256SUMS`，校验会因缺少文件而失败。保留 `SHA256SUMS` 原内容。

从源码构建镜像的步骤见[构建与发布](Release_packaging.md)，供维护者使用。按本文操作时，加载发布包即可。

## 3. 镜像选择与加载

根据第 1 节 `nvidia-smi` 输出的 `compute_cap` 和 `driver_version` 选择镜像。本机 `nvcc` 不参与选择。

`compute_cap` 采用 `主版本.次版本`。表中的编译架构去掉小数点：`8.9` 对应 `89`，`9.0` 对应 `90`，`12.0` 对应 `120`。H200 的输出为 `9.0`，对应表中的 `90`。


| 镜像标签                       | 发布包文件                                          | CUDA | 编译架构            | 最低驱动       |
| -------------------------- | ---------------------------------------------- | ---- | --------------- | ---------- |
| `rx-lm-quant:v1.0.0-cu118` | `rx-lm-quant-v1.0.0-cu118-linux-amd64.tar.zst` | 11.8 | 80、86、89、90     | 520.61.05  |
| `rx-lm-quant:v1.0.0-cu126` | `rx-lm-quant-v1.0.0-cu126-linux-amd64.tar.zst` | 12.6 | 80、86、89、90     | 560.35.05  |
| `rx-lm-quant:v1.0.0-cu130` | `rx-lm-quant-v1.0.0-cu130-linux-amd64.tar.zst` | 13.0 | 80、86、89、90、120 | 580.126.20 |


可用行须同时满足：

1. 编译架构包含本机计算能力。
2. 最低驱动低于或等于本机 `driver_version`。

没有可用行时停止。多行可用时，在发布目录实际提供的归档中选择 CUDA 版本最高者。目录中只有 `cu126` 时加载 `cu126`。计算能力 `9.0`、驱动 `580.173.02` 时，三行都包含 `90`，驱动也满足三行的最低版本；三个归档都存在时加载 `cu130`。计算能力 `12.0` 时，只有 `cu130` 包含 `120`。

下文文件名和标签以 `cu126` 为例。选用其他变体时，只替换 `tar.zst` 文件名和 `IMAGE`。后续挂载、配置和评测命令不变。

加载前确认发布目录里已经有归档：

```bash
ls "$WORK/release"/*.tar.zst
```

这条命令报 `No such file` 时停止，向发布方索取完整发布包。名称中含 `env` 的依赖镜像，以及仓库里的编译目录，都不能代替上表中的 runtime 镜像。

在发布目录校验全部文件，再加载所选归档。计算能力 `9.0`、驱动不低于 `580.126.20` 且三个归档都在时，把下面两处 `cu126` 改成 `cu130`。

```bash
export IMAGE=rx-lm-quant:v1.0.0-cu126
cd "$WORK/release"
sha256sum --check --strict SHA256SUMS
zstd -dc rx-lm-quant-v1.0.0-cu126-linux-amd64.tar.zst | docker load
docker image inspect "$IMAGE" >/dev/null
echo "inspect_exit:$?"
```

每一行均为 `OK`，`docker load` 打印 `Loaded image:` 且标签与 `$IMAGE` 相同，`inspect_exit` 为 `0`，即加载成功。出现 `FAILED open` 或 `No such file` 时，补齐发布目录中缺少的文件后重新校验。

确认容器可以访问 GPU，且本文使用的四个程序均存在：

```bash
docker run --rm --gpus all "$IMAGE" rx-lm-quant --help
docker run --rm --gpus all --entrypoint python3 "$IMAGE" \
  -c 'import torch; print(torch.cuda.get_device_name(0))'
docker run --rm --entrypoint bash "$IMAGE" -lc \
  'command -v rx-lm-quant; command -v llama-perplexity; command -v llama-completion; command -v llama-bench'
```

第一条应打印帮助，退出码为 0。第二条应打印显卡名称，并与 `nvidia-smi` 一致。第三条应打印四个路径。缺少其中任何一个，说明当前镜像不是上表中的发布镜像。名称中含 `env` 的依赖镜像不能替代该发布镜像。

`nvidia-smi` 列出多张卡时，后续测试只使用其中一张。选定序号，例如 `0`，在定义 `qwen_run` 时加入 `-e CUDA_VISIBLE_DEVICES=0`。功耗采样加入 `-i 0`。

## 4. 模型下载

模型为 Qwen/Qwen2.5-3B-Instruct。下载在容器内进行，文件写入宿主机 `$WORK/models`。官方站点与镜像站的仓库相同。先使用官方站点。连接无进展、超时或报网络不可达时，改用镜像站。镜像站打印 `Rate limited. Waiting` 时，等待自动重试，出现该提示期间保持命令运行。

官方站点：[https://huggingface.co/Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e HF_HOME=/workspace/tmp/hf \
  -v "$WORK/models":/models \
  -v "$WORK/workspace":/workspace \
  --entrypoint hf \
  "$IMAGE" \
  download Qwen/Qwen2.5-3B-Instruct --local-dir /models/Qwen2.5-3B-Instruct
```

官方站点不可达时，设置镜像站地址后重新下载。`huggingface_hub` 的版本提示和 skill 提示可以忽略。

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HOME=/workspace/tmp/hf \
  -v "$WORK/models":/models \
  -v "$WORK/workspace":/workspace \
  --entrypoint hf \
  "$IMAGE" \
  download Qwen/Qwen2.5-3B-Instruct --local-dir /models/Qwen2.5-3B-Instruct
```

两个站点都不可用时，使用 ModelScope：[https://www.modelscope.cn/models/Qwen/Qwen2.5-3B-Instruct](https://www.modelscope.cn/models/Qwen/Qwen2.5-3B-Instruct)

镜像内未预装 `modelscope`。下面的命令将其安装到工作目录，并以当前用户下载，使权重归当前用户所有。命令形式为 `modelscope download --local-dir 目录 仓库名`。`--help` 不列出 `--model` 和 `--local_dir`，那是隐藏的旧参数，按下面的命令执行。

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e PYTHONUSERBASE=/workspace/tmp/pyuser \
  -e PATH=/workspace/tmp/pyuser/bin:/usr/local/bin:/usr/bin \
  -e MODELSCOPE_CACHE=/workspace/tmp/modelscope \
  -v "$WORK/models":/models \
  -v "$WORK/workspace":/workspace \
  --entrypoint bash \
  "$IMAGE" -lc \
  'python3 -m pip install -q --user modelscope && modelscope download --local-dir /models/Qwen2.5-3B-Instruct Qwen/Qwen2.5-3B-Instruct'
```

下载后核对文件和分片大小。两个分片应分别为 3968658944 字节和 2203268048 字节。

```bash
test -f "$WORK/models/Qwen2.5-3B-Instruct/config.json"
test -f "$WORK/models/Qwen2.5-3B-Instruct/tokenizer.json"
test -f "$WORK/models/Qwen2.5-3B-Instruct/model.safetensors.index.json"
test -f "$WORK/models/Qwen2.5-3B-Instruct/model-00001-of-00002.safetensors"
test -f "$WORK/models/Qwen2.5-3B-Instruct/model-00002-of-00002.safetensors"
stat -c '%n %s' "$WORK/models/Qwen2.5-3B-Instruct"/model-*.safetensors
```

任一 `test` 失败，或字节数不符时，删除未完成的目录后重新下载。量化前目录必须完整：

```bash
rm -rf "$WORK/models/Qwen2.5-3B-Instruct"
```



## 5. 评测数据

WikiText-2 测试集用于困惑度。`llama-bench` 不读取该文件。直接 `Q4_0_64` 不需要 GPTQ 校准 JSONL。

压缩包与仓库脚本 `llama.cpp/scripts/get-wikitext-2.sh` 使用同一文件。容器内先请求官方地址，失败后再请求镜像站。官方地址超时或网络不可达时的第一次报错可以忽略。成功时先打印 `used` 和所用地址，再打印 `bytes 1290590`。

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -v "$WORK/datasets":/datasets \
  --entrypoint python3 \
  "$IMAGE" -c 'import io, pathlib, urllib.request, zipfile
p = pathlib.Path("/datasets")
p.mkdir(parents=True, exist_ok=True)
urls = [
    "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip",
    "https://hf-mirror.com/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip",
]
last = None
data = None
for url in urls:
    try:
        with urllib.request.urlopen(url, timeout=20) as resp:
            data = resp.read()
        print("used", url)
        break
    except Exception as exc:
        last = exc
        print("failed", url, exc)
if data is None:
    raise SystemExit("download failed: %s" % last)
zipfile.ZipFile(io.BytesIO(data)).extractall(p)
target = p / "wikitext-2-raw/wiki.test.raw"
print("bytes", target.stat().st_size)
print(target.read_text(encoding="utf-8")[:40])'
test -f "$WORK/datasets/wikitext-2-raw/wiki.test.raw"
```

`bytes` 应为 `1290590`。文件以一个空格和换行开始，下一行以 `= Robert Boulter =` 开头。两个地址都失败时，将同一份 `wikitext-2-raw/wiki.test.raw` 放到 `$WORK/datasets/wikitext-2-raw/wiki.test.raw`，再执行上面的 `test`。

## 6. 容器运行方式

后续量化、生成、困惑度和吞吐都通过下面的函数执行。函数启用 A16W4G64，并关闭镜像默认的 SageAttention A8W8。新开终端后，先重新执行 `export WORK` 和 `export IMAGE`，再定义该函数。多卡时在 `docker run` 下一行加入 `-e CUDA_VISIBLE_DEVICES=0`。

```bash
mkdir -p "$WORK/workspace/tmp" "$WORK/workspace/bench"

qwen_run() {
  docker run --rm --gpus all \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -e TMPDIR=/workspace/tmp \
    -e LLAMA_REEX_A16W4G64=1 \
    -e LLAMA_REEX_SAGE_A8W8=0 \
    -v "$WORK/models":/models:ro \
    -v "$WORK/datasets":/datasets:ro \
    -v "$WORK/workspace":/workspace \
    "$IMAGE" "$@"
}
```

量化完成前不使用 `$GGUF`。量化成功后执行：

```bash
export GGUF=/workspace/runs/Qwen2.5-3B-Instruct-Q4_0_64/gguf/Qwen2.5-3B-Instruct-Q4_0_64.gguf
```

这是容器内路径。宿主机上的对应文件位于 `$WORK/workspace/runs/Qwen2.5-3B-Instruct-Q4_0_64/gguf/`。

## 7. 量化

在宿主机写入 `$WORK/workspace/config.json`。JSON 中的路径为容器内路径：

```bash
cat > "$WORK/workspace/config.json" <<'EOF'
{
  "model": "/models/Qwen2.5-3B-Instruct",
  "quant": "Q4_0_64",
  "eval": {
    "dataset": "/datasets/wikitext-2-raw/wiki.test.raw",
    "context": 512,
    "chunks": 8
  },
  "output": "/workspace/runs/Qwen2.5-3B-Instruct-Q4_0_64"
}
EOF
qwen_run python3 -m json.tool /workspace/config.json >/dev/null
```

第二条命令退出码为 0 时，JSON 已被容器读到。`eval` 使同一次任务先评测中间浮点 GGUF，再评测最终 `Q4_0_64`。512×8 只覆盖 WikiText-2 的前 8 个 512 token 块。

执行量化：

```bash
qwen_run rx-lm-quant /workspace/config.json
echo "quant_exit:$?"
```

3B 模型的转换、量化和两次短评测通常需要数分钟到几十分钟。终端长时间无新输出时，另开窗口用 `nvidia-smi` 查看是否存在对应计算进程。进程存在且显存占用增加时，继续等待。

工具启动前的错误直接打印在终端，形式为 `rx-lm-quant: 错误：...`，退出码为 2。进入某个阶段后失败时，查看 `$WORK/workspace/runs/Qwen2.5-3B-Instruct-Q4_0_64/logs/` 中最新的日志。

成功时 `quant_exit` 为 `0`，终端包含以下三行：

```text
基线 PPL：...
量化 PPL：...
PPL 变化：...
```

同时存在以下文件：

```text
$WORK/workspace/runs/Qwen2.5-3B-Instruct-Q4_0_64/gguf/Qwen2.5-3B-Instruct-Q4_0_64.gguf
$WORK/workspace/runs/Qwen2.5-3B-Instruct-Q4_0_64/reports/manifest.json
```

流水线使用 `llama-quantize --pure`。本模型 `tie_word_embeddings` 为 true，词嵌入和输出层共用 `token_embd.weight`，该张量进入 `Q4_0_64`。norm 和一维张量保持输入精度。最终文件大约 1.53 GiB。后文 `llama-bench` 表中的 size 使用 GiB，与按 1000 进位的 GB 不同。

量化后评测日志为 `logs/perplexity_quantized.log`。加载日志中的 `A16W4G64 requested` 只表示环境变量已被读取。矩阵乘是否进入整数核，以下一行为准：

```bash
grep -F 'reex: A16W4G64 CUDA path on (Q4_0_64 int4 x int16, group 64, CUDA core)' \
  "$WORK/workspace/runs/Qwen2.5-3B-Instruct-Q4_0_64/logs/perplexity_quantized.log"
```

`grep` 无输出时，矩阵乘仍在 int8 MMVQ 上，停止后续评测。核对 `qwen_run` 中的 `LLAMA_REEX_A16W4G64=1`，以及 `$IMAGE` 是否为第 3 节加载的发布镜像。日志中若出现 `integer kernel skipped one shape, FP16 cuBLAS used`，该次矩阵乘已退回 FP16。Qwen2.5-3B-Instruct 的本次评测和后续 `llama-bench` 不应出现该行。若出现，保留日志，本次吞吐不作为 A16W4G64 结果。

然后执行第 6 节末尾的 `export GGUF=...`。

## 8. 生成检查

`--temp 0` 使用贪心解码，相同提示得到稳定输出。默认温度为 0.8，同一问题可能产生不同文本。加载日志在 stderr，生成正文在 stdout。终端会先回显 `system` 和 `user`，回答在 `assistant` 的下一行。stderr 中也应有上一节的整数路径日志。

```bash
qwen_run llama-completion -m "$GGUF" \
  -ngl 99 -c 512 -n 64 --temp 0 --single-turn --jinja \
  -sys "你是助手，只按要求回答。" \
  -p "北京是哪个国家的首都？只回答国家名。"
```

`-ngl 99` 覆盖本模型的 36 层，这些层放在 GPU 上。`assistant` 下一行应包含「中国」，行末的 `[end of text]` 是结束标记。

```bash
qwen_run llama-completion -m "$GGUF" \
  -ngl 99 -c 512 -n 64 --temp 0 --single-turn --jinja \
  -sys "你是助手，只按要求回答。" \
  -p "1+1等于几？只回答数字。"
```

`assistant` 下一行应包含数字 `2`。若报错指出没有 chat template，保留该报错。去掉 `--jinja` 后的输出是纯文本补全，不能作为本次对话检查的结果。

## 9. 困惑度

第 7 节已用同一份 WikiText-2 运行过 512×8。流水线那次评测传入 `--flash-attn on`。下面的命令不写该参数，使用默认的 `auto`；在支持 Flash Attention 的 NVIDIA GPU 上，`auto` 会打开它，PPL 与显式 `on` 相同。不要改成 `off`。

需要单独重跑时，把 stdout 和 stderr 写入同一份日志。`Final estimate` 和整数路径都在 stderr，只重定向 stdout 会丢掉这两项。

```bash
set -o pipefail
qwen_run llama-perplexity -m "$GGUF" -ngl 99 \
  -f /datasets/wikitext-2-raw/wiki.test.raw \
  -c 512 --chunks 8 \
  2>&1 | tee "$WORK/workspace/bench/ppl.log"
grep -F 'Final estimate: PPL =' "$WORK/workspace/bench/ppl.log"
grep -F 'A16W4G64 CUDA path on' "$WORK/workspace/bench/ppl.log"
```

`Final estimate: PPL = ... +/- ...` 可能和进度行连在同一行。记录该数值，并注明 GPU 型号、驱动、镜像标签，以及当时是否有其他计算进程。第二条 `grep` 无输出时，按第 7 节停止。日志中若出现 `integer kernel skipped`，本次 PPL 不作为 A16W4G64 结果。

## 10. 吞吐

测量前查看卡上是否已有其他计算进程：

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
```

存在其他进程时，读数包含其占用，不能单独作为本模型的吞吐。温度过高，或 `nvidia-smi -q -d CLOCK` 显示降频时，先处理后再测。

`-p` 是 prefill 的 token 数，`-n` 是 decode 的 token 数，`-d` 是先写入 KV 的 token 数。`-n 0` 或 `-p 0` 表示跳过该项。`-b` 和 `-ub` 是请求的 batch 与 ubatch。KV 使用工具默认的 FP16。表中 `t/s` 列的 ± 是 `llama-bench` 输出的标准差。

表里的 `n_batch`、`n_ubatch` 是命令中的请求值。请求值等于默认的 2048 和 512 时，对应列不出现，所以第二条 decode 日志没有这两列。因果注意力下，实际 batch 取请求值和对齐前上下文长度中的较小者，ubatch 再取实际 batch 和请求 ubatch 中的较小者：


| 测试         | 表中的 batch / ubatch | 实际 batch / ubatch |
| ---------- | ------------------ | ----------------- |
| pp512      | 4096 / 2048        | 512 / 512         |
| pp2048     | 4096 / 2048        | 2048 / 2048       |
| pp4096 及以上 | 4096 / 2048        | 4096 / 2048       |
| tg128      | 列不出现               | 128 / 128         |
| tg300      | 列不出现               | 300 / 300         |
| tg512      | 列不出现               | 512 / 512         |


第三条的 `-b 4096 -ub 2048` 小于当时的上下文，表中的 batch / ubatch 就是实际值。`tg` 的计时每次向模型送 1 个 token。实际 batch 是上下文单次能接收的 token 上限。引用吞吐时写日志表里的 `test` 和 `t/s`，并写明上表中的实际 batch。

本模型训练长度为 32768。第三条 `-d 32768 -n 128` 的上下文先是 32896，再按 256 向上对齐为 33024。`llama-bench` 不加 `-v` 时不打印 `llama_context` 日志，默认的 `tg-depth.log` 里因此没有 `n_ctx_seq (33024) > n_ctx_train (32768)`。这句是警告，不会单独让进程退出。显存足够时命令会跑完，表中对应行是 `tg128 @ d32768`。进程非零退出时，把 `-d 32768` 改为 `-d 32640`，使对齐后的上下文等于 32768，并在记录中写明实际深度。需要核对上下文数字时，只给这一条加上 `-v`。

三条分开运行。标准输出和标准错误写入同一日志，以保留整数路径记录。第一条只测 prefill，第二条只测深度为 0 的 decode，第三条先将 KV 填到指定深度，再测随后 128 个 token。32k prefill 耗时通常长于量化。`nvidia-smi` 中利用率仍在变化时，保持命令运行。

```bash
set -o pipefail

qwen_run llama-bench -m "$GGUF" -ngl 99 \
  -p 512,2048,4096,8192,16384,32768 -n 0 -r 3 -b 4096 -ub 2048 \
  2>&1 | tee "$WORK/workspace/bench/pp.log"

qwen_run llama-bench -m "$GGUF" -ngl 99 \
  -p 0 -n 128,300,512 -r 3 -b 2048 -ub 512 \
  2>&1 | tee "$WORK/workspace/bench/tg.log"

qwen_run llama-bench -m "$GGUF" -ngl 99 \
  -p 0 -n 128 -d 4096,32768 -r 2 -b 4096 -ub 2048 \
  2>&1 | tee "$WORK/workspace/bench/tg-depth.log"
```

`set -o pipefail` 使管道采用 `llama-bench` 的退出码，只影响当前终端。任一命令失败时，后面的命令不会继续。每份日志末尾应有 markdown 表。表头中的 `pp` 是 prefill，`tg` 是 decode，`t/s` 是 token/s。三份日志都应包含整数路径，且不应出现形状退回：

```bash
grep -F 'A16W4G64 CUDA path on' "$WORK/workspace/bench"/*.log
grep -F 'integer kernel skipped' "$WORK/workspace/bench"/*.log || true
```

第一条应有输出。第二条没有输出时，这些吞吐走了整数核。第二条有输出时保留日志，不把这三份结果写成 A16W4G64。

## 11. 功耗

另开一个终端，设置与第 1 节相同的 `$WORK`，然后开始采样。采样开始后，回到原终端运行第 10 节。三条都结束后，回到采样终端按 Ctrl-C。该命令在宿主机执行，不进入容器。多卡时将 `-i 0` 改为选定序号。

```bash
# 与第 1 节使用同一路径。
export WORK=/mnt/data1/qwen25-a16w4
test -d "$WORK/workspace/bench"
nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu,memory.used,clocks.sm,temperature.gpu \
  --format=csv,noheader -lms 200 | tee "$WORK/workspace/bench/power.csv"
```

`power.draw` 是整张板的功耗，约每 200 ms 一行，数值后带单位。卡上还有其他进程时，该列是整卡合计。若要单独记录模型加压期间的功耗，先确认第 10 节的进程列表为空，采集一段空闲数据，再采集加压期间的同一列。

## 12. 结果文件


| 路径                                                                                       | 内容                        |
| ---------------------------------------------------------------------------------------- | ------------------------- |
| `$WORK/workspace/runs/Qwen2.5-3B-Instruct-Q4_0_64/gguf/Qwen2.5-3B-Instruct-Q4_0_64.gguf` | 量化模型                      |
| `$WORK/workspace/runs/Qwen2.5-3B-Instruct-Q4_0_64/reports/manifest.json`                 | 输入、工具和产物记录                |
| `$WORK/workspace/runs/Qwen2.5-3B-Instruct-Q4_0_64/logs/perplexity_quantized.log`         | 量化后困惑度，含整数路径日志            |
| `$WORK/workspace/bench/ppl.log`                                                          | 按第 9 节单独重跑时的困惑度；不重跑则没有此文件 |
| `$WORK/workspace/bench/pp.log`                                                           | prefill 表和日志              |
| `$WORK/workspace/bench/tg.log`                                                           | decode 表和日志               |
| `$WORK/workspace/bench/tg-depth.log`                                                     | 带 KV 深度的 decode 表和日志      |
| `$WORK/workspace/bench/power.csv`                                                        | 整卡功耗采样                    |


引用数字时注明 GPU 型号、驱动版本、`$IMAGE`、当时是否有其他计算进程，以及温度。512×8 的困惑度只表明本次评测已经跑通。