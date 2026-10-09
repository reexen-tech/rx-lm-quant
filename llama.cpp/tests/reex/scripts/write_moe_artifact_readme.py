#!/usr/bin/env python3
"""Generate a self-contained, run-specific README for a MoE reorder artifact."""

import argparse
import json
from pathlib import Path


def table_row(name, metadata, root, layer_dir):
    path = layer_dir / metadata["file"]
    relative = path.relative_to(root)
    return "| `%s` | `%s` | `%s` | `%s` | %s |" % (
        name,
        relative,
        metadata["dtype"],
        metadata["shape_expression"],
        metadata.get("description_zh", metadata["semantics"]),
    )


def main():
    parser = argparse.ArgumentParser(description="Write MoE artifact README")
    parser.add_argument("--root", required=True)
    args = parser.parse_args()

    root = Path(args.root)
    manifests = sorted(root.glob("**/expert_reorder_manifest.json"))
    if not manifests:
        raise SystemExit("no expert_reorder_manifest.json under %s" % root)

    loaded = [(path, json.loads(path.read_text(encoding="utf-8"))) for path in manifests]
    run_roots = sorted({root if path.parent == root else path.parents[2] for path, _ in loaded})
    dimensions = loaded[0][1]["dimensions"]
    for path, manifest in loaded[1:]:
        if manifest["dimensions"] != dimensions:
            raise SystemExit("mixed T/D/K/E dimensions are not supported: %s" % path)

    T, D, K, E = (dimensions[key] for key in ("T", "D", "K", "E"))
    lines = [
        "# MoE 专家重排验证产物",
        "",
        "```text",
        "T = %d" % T,
        "D = %d" % D,
        "K = %d" % K,
        "E = %d" % E,
        "```",
        "",
        "- `T`：token 数",
        "- `D`：hidden size",
        "- `K`：每个 token 选择的 expert 数",
        "- `E`：总 expert 数",
        "",
        "本目录是可直接交付给模拟器的自包含产物。数值使用 `.npy`，接口约定、",
        "shape、dtype、语义与 SHA-256 记录在每层的 `expert_reorder_manifest.json`。",
        "",
    ]

    for manifest_path, manifest in loaded:
        layer_dir = manifest_path.parent
        heading = (
            "layer_%02d" % manifest["layer"]
            if layer_dir == root
            else "%s / %s" % (layer_dir.parent.name, layer_dir.name)
        )
        lines.extend([
            "## %s" % heading,
            "",
            "### 初始数据（重排前）",
            "",
            "| 参数 | 文件 | dtype | shape | 含义 |",
            "| --- | --- | --- | --- | --- |",
        ])
        for name in ("hidden_states", "expert_ids", "gate_weights"):
            lines.append(table_row(name, manifest["inputs"][name], root, layer_dir))
        detail_lines = [
            "",
            "### 重排结果",
            "",
            "| 参数 | 文件 | dtype | shape | 含义 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name in (
            "expert_counts",
            "expert_offsets",
            "sorted_expert_ids",
            "dispatch_indices",
            "sorted_gate_weights",
            "sorted_hidden_states",
        ):
            detail_lines.append(table_row(name, manifest["tensors"][name], root, layer_dir))

        contract = manifest["interface_contract"]
        detail_lines.extend([
            "",
            "### 两个算子",
            "",
            "1. `operator_1_expert_sort`",
            "   - 输入：`expert_ids [T,K]`",
            "   - 输出：`expert_counts [E]`、`expert_offsets [E+1]`、",
            "     `sorted_expert_ids [T*K]`、`dispatch_indices [T*K]`",
            "2. `operator_2_payload_gather`",
            "   - 输入：`dispatch_indices [T*K]`、`gate_weights [T,K]`、",
            "     `hidden_states [T,D]`",
            "   - 输出：`sorted_gate_weights [T*K]`、",
            "     `sorted_hidden_states [T*K,D]`",
            "",
            "### 接口约定",
            "",
            "- 索引从 0 开始，包括 token、top-k slot、expert 和 sorted row。",
            "- 输入是 token-major，flatten 公式：`%s`。" % contract["source_layout"]["flat_index"],
            "- 按 expert ID 升序稳定排序；同一 expert 内按 token、top-k slot 排序。",
            "- `dispatch_indices` 方向：sorted row → source flat index。",
            "- `expert_offsets` 是 `[E+1]` exclusive prefix sum，首项为 0，末项为 `T*K`。",
            "- gate weight dtype：`%s`；只做 gather，不进行算术，按 bit-exact 比较。"
            % contract["gate_weights"]["output_dtype"],
            "- byte order：`%s`。" % contract["byte_order"],
            "",
        ])
        bundle = layer_dir / "expert_reorder.npz"
        if bundle.exists():
            detail_lines.extend([
                "核心六输出也打包在 `%s`。" % bundle.relative_to(root),
                "",
            ])
        lines.extend(detail_lines)

    lines.extend(["## 其他文件", ""])
    for run_root in run_roots:
        prefix = run_root.relative_to(root)
        display = "" if str(prefix) == "." else str(prefix) + "/"
        for filename, description in (
            ("run_metadata.json", "模型、层、token 数、GPU offload 和运行命令"),
            ("validation_report.json", "结构、mapping 和 MoE reduction 校验结果"),
        ):
            if (run_root / filename).exists():
                lines.append("- `%s%s`：%s。" % (display, filename, description))
        if (run_root / "case_00" / "input_token_ids.npy").exists():
            lines.append(
                "- `%scase_XX/input_token_ids.npy`：用于复现完整模型输入，不是重排算子的直接输入。"
                % display
            )
    if (root / "REFERENCE.md").exists():
        lines.append("- `REFERENCE.md`：生成方法和通用格式说明。")
    lines.append("")

    has_raw = any(root.glob("**/raw")) or any(root.glob("**/mmid_raw"))
    if has_raw:
        lines.extend([
            "## 原始采数目录",
            "",
            "### `case_XX/raw/`",
            "",
            "llama.cpp graph callback 输出的原始 tensor，每项由 `.bin` 数据和 `.json`",
            "sidecar 组成。包含原始 top-k IDs、gate weights、初始 hidden states、expert",
            "输出、加权输出和最终 `moe_out`。它用于重新生成 `.npy`、数值问题定位以及",
            "验证 weighted expert outputs 求和是否等于 `moe_out`。",
            "",
            "### `case_XX/mmid_raw/`",
            "",
            "CUDA `mul_mat_id` backend 的原始 mapping 证据，包含 router、dispatch、expert",
            "counts 和 offsets。它用于将 backend mapping 与 graph router 的稳定排序结果",
            "交叉验证。纯 BF16 gate/up 可能直接走 MMF/cuBLAS，因此该目录不一定包含完整",
            "gate/up payload，不能作为模拟器正式接口。",
            "",
            "### 是否需要交付",
            "",
            "- `inputs/`、`outputs/`、manifest 和本 README 是模拟器正式接口。",
            "- `raw/`、`mmid_raw/` 不是模拟器必需输入；精简交付可以不包含。",
            "- 完整归档建议保留两者，以便追溯和重新后处理。",
            "",
        ])
    else:
        lines.extend([
            "## 交付范围",
            "",
            "本目录是精简模拟器交付包，只包含正式输入、期望输出、接口 manifest 和",
            "验证结果；不包含 GGUF、raw、mmid_raw、兼容副本或完整 MoE 调试 tensor。",
            "",
        ])
    (root / "README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
