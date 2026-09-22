# 发布模板目录

本目录保存发布制品中的文档模板。`scripts/release/build.sh` 会替换模板中的版本、
环境和 target 占位符，并将结果写入 `.release/export/`。

模板内容面向 runtime 镜像使用者。发布流程和制品校验规则由
[构建与发布](../docs/Release_packaging.md)统一维护。
