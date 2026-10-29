#!/usr/bin/env python3
"""Build and safely execute a three-way llama.cpp synchronization inventory.

Inventory mode compares an old official base, a target official tree, and the
current internal tree.  Execution mode only consumes explicit operation lists;
it never derives operations while applying them.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import fnmatch
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Iterable, Sequence


DEFAULT_EXCLUDES = (
    ".git/",
    ".git/**",
    ".build/",
    ".build/**",
    ".cache/",
    ".cache/**",
    ".venv/",
    ".venv/**",
    "build*/",
    "build*/**",
    "out/",
    "out/**",
    "output/",
    "output/**",
    "tmp/",
    "tmp/**",
    "__pycache__/",
    "__pycache__/**",
    "**/__pycache__/",
    "**/__pycache__/**",
    "node_modules/",
    "node_modules/**",
    "**/node_modules/",
    "**/node_modules/**",
)
CLASSIFICATIONS = (
    "unchanged",
    "official_changed_only",
    "internal_changed_only",
    "both_changed_same",
    "conflict",
)
OPERATIONS = ("copy", "replace", "delete")
COMMIT_RE = re.compile(r"^[0-9a-fA-F]{40}$")


@dataclass
class RootContext:
    label: str
    path: Path
    commit: str
    commit_source: str
    git_dirty_tracked: bool | None
    tracked_paths: set[str] | None
    tracked_source: str | None

    def as_json(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "commit": self.commit,
            "commit_source": self.commit_source,
            "git_dirty_tracked": self.git_dirty_tracked,
            "tracked_path_source": self.tracked_source,
        }


@dataclass(frozen=True)
class ParsedOperationList:
    operation: str
    path: Path
    paths: tuple[str, ...]
    metadata: dict[str, str]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "三方分类旧官方、目标官方与当前内部树；默认只盘点，不修改源码。"
        )
    )
    parser.add_argument("--base", type=Path, help="旧官方快照（盘点模式必需）")
    parser.add_argument("--official", type=Path, required=True, help="目标官方树")
    parser.add_argument("--internal", type=Path, required=True, help="当前内部树")
    parser.add_argument("--base-commit", help="旧官方完整 commit（无法自动检测时必需）")
    parser.add_argument("--official-commit", help="目标官方完整 commit 覆盖值")
    parser.add_argument("--internal-commit", help="当前内部完整 commit 覆盖值")
    parser.add_argument("--report", type=Path, help="全量机器可读 JSON 输出路径")
    parser.add_argument(
        "--copy-list",
        type=Path,
        help="盘点模式写入 copy 清单；执行模式读取 copy 清单",
    )
    parser.add_argument(
        "--replace-list",
        type=Path,
        help="盘点模式写入 replace 清单；执行模式读取 replace 清单",
    )
    parser.add_argument(
        "--delete-list",
        type=Path,
        help="盘点模式写入 delete 清单；执行模式读取唯一允许删除的清单",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="GLOB",
        help="附加 POSIX glob 排除规则（可重复）",
    )
    parser.add_argument(
        "--no-default-excludes",
        action="store_true",
        help="禁用默认的构建、缓存和输出目录排除规则",
    )
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument(
        "--apply",
        action="store_true",
        help="严格按显式清单执行；不进行分类推导",
    )
    execution.add_argument(
        "--dry-run",
        action="store_true",
        help="读取并校验显式清单，但不修改内部树",
    )
    return parser.parse_args(argv)


def normalize_root(path: Path, label: str) -> Path:
    root = path.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"{label}目录不存在或不是目录：{root}")
    return root


def _run_git(root: Path, arguments: Sequence[str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(root), *arguments],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def _decode_paths(raw: bytes) -> set[str]:
    return {
        value.decode("utf-8", errors="surrogateescape")
        for value in raw.split(b"\0")
        if value
    }


def discover_root(
    label: str,
    root: Path,
    commit_override: str | None,
) -> RootContext:
    if commit_override is not None and not COMMIT_RE.fullmatch(commit_override):
        raise ValueError(f"--{label}-commit 必须是 40 位十六进制 commit")
    override = commit_override.lower() if commit_override else None

    head_result = _run_git(root, ["rev-parse", "--verify", "HEAD^{commit}"])
    detected = (
        head_result.stdout.decode("ascii").strip().lower()
        if head_result.returncode == 0
        else None
    )
    if override and detected and override != detected:
        raise ValueError(
            f"{label} commit 覆盖值与工作树 HEAD 不一致："
            f"{override} != {detected}"
        )
    if not override and not detected:
        raise ValueError(
            f"无法从 {label}目录检测 commit；请显式提供 --{label}-commit"
        )

    commit = override or detected
    assert commit is not None
    if detected:
        status_result = _run_git(
            root, ["status", "--porcelain", "--untracked-files=no", "--", "."]
        )
        if status_result.returncode != 0:
            raise ValueError(
                f"无法读取 {label} Git 状态："
                f"{status_result.stderr.decode(errors='replace').strip()}"
            )
        tracked_result = _run_git(root, ["ls-files", "-z", "--", "."])
        if tracked_result.returncode != 0:
            raise ValueError(
                f"无法读取 {label} tracked 文件："
                f"{tracked_result.stderr.decode(errors='replace').strip()}"
            )
        tracked_paths = _decode_paths(tracked_result.stdout)
        return RootContext(
            label=label,
            path=root,
            commit=commit,
            commit_source="override-verified-against-head" if override else "git-head",
            git_dirty_tracked=bool(status_result.stdout),
            tracked_paths=tracked_paths,
            tracked_source=f"git-index:{root}",
        )

    return RootContext(
        label=label,
        path=root,
        commit=commit,
        commit_source="explicit",
        git_dirty_tracked=None,
        tracked_paths=None,
        tracked_source=None,
    )


def populate_exported_tree_tracking(
    context: RootContext,
    repositories: Iterable[RootContext],
) -> None:
    if context.tracked_paths is not None:
        return
    for repository in repositories:
        exists = _run_git(
            repository.path,
            ["cat-file", "-e", f"{context.commit}^{{commit}}"],
        )
        if exists.returncode != 0:
            continue
        listing = _run_git(
            repository.path,
            ["ls-tree", "-r", "-z", "--name-only", context.commit],
        )
        if listing.returncode != 0:
            continue
        context.tracked_paths = _decode_paths(listing.stdout)
        context.tracked_source = (
            f"git-tree:{repository.path}@{context.commit}"
        )
        return
    raise ValueError(
        f"无法从可用 Git 仓库验证 {context.label} commit 并恢复 tracked 路径："
        f"{context.commit}"
    )


def is_tracked_pyc(relative: str) -> bool:
    path = PurePosixPath(relative)
    return (
        path.suffix == ".pyc"
        and len(path.parts) >= 2
        and path.parent.name == "__pycache__"
    )


def is_excluded(
    relative: str,
    patterns: tuple[str, ...],
    is_directory: bool,
) -> bool:
    candidate = f"{relative}/" if is_directory else relative
    return any(fnmatch.fnmatchcase(candidate, pattern) for pattern in patterns)


def _contains_forced_path(directory: str, forced_paths: set[str]) -> bool:
    prefix = f"{directory}/"
    return any(path.startswith(prefix) for path in forced_paths)


def scan_tree(
    root: Path,
    excludes: tuple[str, ...],
    forced_paths: set[str] | None = None,
) -> dict[str, str]:
    forced = forced_paths or set()
    entries: dict[str, str] = {}

    def visit(directory: Path) -> None:
        with os.scandir(directory) as iterator:
            for entry in iterator:
                path = Path(entry.path)
                relative = path.relative_to(root).as_posix()
                is_directory = entry.is_dir(follow_symlinks=False)
                excluded = is_excluded(relative, excludes, is_directory)
                if excluded and relative not in forced:
                    if not (is_directory and _contains_forced_path(relative, forced)):
                        continue
                if entry.is_symlink():
                    entries[relative] = "symlink"
                elif is_directory:
                    entries[relative] = "directory"
                    visit(path)
                elif entry.is_file(follow_symlinks=False):
                    entries[relative] = "file"
                else:
                    entries[relative] = "special"

    visit(root)
    return entries


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe_entry(root: Path, relative: str, entry_type: str | None) -> dict[str, object]:
    if entry_type is None:
        return {"type": "missing"}
    path = root / relative
    if entry_type == "file":
        details = path.stat()
        return {
            "type": "file",
            "size": details.st_size,
            "sha256": sha256(path),
            "executable": bool(details.st_mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)),
        }
    if entry_type == "symlink":
        return {"type": "symlink", "target": os.readlink(path)}
    return {"type": entry_type}


def entry_fingerprint(entry: dict[str, object]) -> tuple[object, ...]:
    entry_type = entry["type"]
    if entry_type == "file":
        return (
            "file",
            entry["size"],
            entry["sha256"],
            entry["executable"],
        )
    if entry_type == "symlink":
        return ("symlink", entry["target"])
    return (entry_type,)


def classify_entry(
    base: dict[str, object],
    official: dict[str, object],
    internal: dict[str, object],
) -> tuple[str, bool, bool, bool]:
    base_value = entry_fingerprint(base)
    official_value = entry_fingerprint(official)
    internal_value = entry_fingerprint(internal)
    official_changed = official_value != base_value
    internal_changed = internal_value != base_value
    official_internal_equal = official_value == internal_value

    if not official_changed and not internal_changed:
        classification = "unchanged"
    elif official_changed and not internal_changed:
        classification = "official_changed_only"
    elif not official_changed and internal_changed:
        classification = "internal_changed_only"
    elif official_internal_equal:
        classification = "both_changed_same"
    else:
        classification = "conflict"
    return (
        classification,
        official_changed,
        internal_changed,
        official_internal_equal,
    )


def derive_operation(
    classification: str,
    official: dict[str, object],
    internal: dict[str, object],
) -> tuple[str | None, str | None]:
    if classification != "official_changed_only":
        return None, None
    official_type = str(official["type"])
    internal_type = str(internal["type"])
    copyable = {"file", "symlink"}

    if official_type == "missing":
        if internal_type in copyable:
            return "delete", None
        if internal_type in {"missing", "directory"}:
            return None, None
        return None, f"不能自动删除 {internal_type} 条目"
    if official_type in copyable:
        if internal_type == "missing":
            return "copy", None
        if internal_type in copyable:
            return "replace", None
        return None, (
            f"官方 {official_type} 与内部 {internal_type} 类型转换不能自动执行"
        )
    if official_type == "directory":
        if internal_type in {"missing", "directory"}:
            return None, None
        return None, (
            f"官方 directory 与内部 {internal_type} 类型转换不能自动执行"
        )
    return None, f"不能从官方 {official_type} 条目自动同步"


def build_inventory(
    roots: dict[str, RootContext],
    excludes: tuple[str, ...],
) -> dict[str, object]:
    tracked_pyc_by_tree = {
        label: {
            path
            for path in (context.tracked_paths or set())
            if is_tracked_pyc(path)
        }
        for label, context in roots.items()
    }
    scans = {
        label: scan_tree(context.path, excludes, tracked_pyc_by_tree[label])
        for label, context in roots.items()
    }
    all_paths: set[str] = set()
    for entries in scans.values():
        all_paths.update(entries)

    categories: dict[str, list[str]] = {
        classification: [] for classification in CLASSIFICATIONS
    }
    operations: dict[str, list[str]] = {
        operation: [] for operation in OPERATIONS
    }
    entries: list[dict[str, object]] = []
    warnings: list[dict[str, str]] = []

    for relative in sorted(all_paths):
        side_entries = {
            label: describe_entry(
                roots[label].path, relative, scans[label].get(relative)
            )
            for label in ("base", "official", "internal")
        }
        classification, official_changed, internal_changed, equal = classify_entry(
            side_entries["base"],
            side_entries["official"],
            side_entries["internal"],
        )
        operation, warning = derive_operation(
            classification,
            side_entries["official"],
            side_entries["internal"],
        )
        categories[classification].append(relative)
        if operation:
            operations[operation].append(relative)
        if warning:
            warnings.append({"path": relative, "warning": warning})
        tracked_trees = [
            label
            for label in ("base", "official", "internal")
            if relative in tracked_pyc_by_tree[label]
        ]
        entries.append(
            {
                "path": relative,
                "classification": classification,
                "official_changed_from_base": official_changed,
                "internal_changed_from_base": internal_changed,
                "official_equals_internal": equal,
                "operation": operation,
                "tracked_pyc_in": tracked_trees,
                **side_entries,
            }
        )

    tracked_pyc_paths = sorted(
        set().union(*tracked_pyc_by_tree.values())
    )
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "roots": {
            label: roots[label].as_json()
            for label in ("base", "official", "internal")
        },
        "excludes": list(excludes),
        "default_models_directory_excluded": any(
            pattern in {"models/", "models/**"} for pattern in excludes
        ),
        "counts": {
            "entries": len(entries),
            "classifications": {
                key: len(value) for key, value in categories.items()
            },
            "operations": {
                key: len(value) for key, value in operations.items()
            },
            "tracked_pyc": len(tracked_pyc_paths),
            "warnings": len(warnings),
        },
        "tracked_pyc": [
            {
                "path": path,
                "trees": [
                    label
                    for label in ("base", "official", "internal")
                    if path in tracked_pyc_by_tree[label]
                ],
            }
            for path in tracked_pyc_paths
        ],
        "classifications": categories,
        "operations": operations,
        "warnings": warnings,
        "entries": entries,
    }


def atomic_write_text(path: Path, content: str) -> None:
    destination = path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.tmp-",
        dir=destination.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def write_json_report(path: Path, inventory: dict[str, object]) -> None:
    atomic_write_text(
        path,
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
    )


def operation_list_text(
    operation: str,
    paths: Iterable[str],
    inventory: dict[str, object],
) -> str:
    roots = inventory["roots"]
    assert isinstance(roots, dict)
    lines = [
        "# sync_official_snapshot operation list v1",
        f"# operation: {operation}",
    ]
    for label in ("base", "official", "internal"):
        root = roots[label]
        assert isinstance(root, dict)
        lines.extend(
            (
                f"# {label}_path: {root['path']}",
                f"# {label}_commit: {root['commit']}",
            )
        )
    lines.append("")
    lines.extend(paths)
    return "\n".join(lines) + "\n"


def write_operation_list(
    path: Path,
    operation: str,
    inventory: dict[str, object],
) -> None:
    operations = inventory["operations"]
    assert isinstance(operations, dict)
    selected = operations[operation]
    assert isinstance(selected, list)
    atomic_write_text(path, operation_list_text(operation, selected, inventory))


def validate_relative_path(raw: str) -> str:
    if "\0" in raw or "\n" in raw or "\r" in raw:
        raise ValueError(f"非法相对路径：{raw!r}")
    value = raw.strip()
    path = PurePosixPath(value)
    normalized = path.as_posix()
    if (
        not value
        or value.startswith("/")
        or value in {".", ".."}
        or ".." in path.parts
        or normalized != value
    ):
        raise ValueError(f"非法相对路径：{raw!r}")
    return normalized


def read_operation_list(path: Path, expected_operation: str) -> ParsedOperationList:
    source = path.expanduser().resolve()
    metadata: dict[str, str] = {}
    selected: list[str] = []
    seen: set[str] = set()
    for line_number, raw in enumerate(
        source.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            header = stripped[1:].strip()
            if ":" in header:
                key, value = header.split(":", 1)
                metadata[key.strip()] = value.strip()
            continue
        try:
            relative = validate_relative_path(raw)
        except ValueError as error:
            raise ValueError(f"{source}:{line_number}: {error}") from error
        if relative in seen:
            raise ValueError(f"{source}:{line_number}: 重复路径：{relative}")
        seen.add(relative)
        selected.append(relative)

    declared_operation = metadata.get("operation")
    if declared_operation != expected_operation:
        raise ValueError(
            f"{source} operation 标头必须为 {expected_operation!r}，"
            f"实际为 {declared_operation!r}"
        )
    return ParsedOperationList(
        operation=expected_operation,
        path=source,
        paths=tuple(selected),
        metadata=metadata,
    )


def validate_list_context(
    operation_list: ParsedOperationList,
    official: RootContext,
    internal: RootContext,
) -> None:
    expected = {
        "official_path": str(official.path),
        "official_commit": official.commit,
        "internal_path": str(internal.path),
        "internal_commit": internal.commit,
    }
    for key, current in expected.items():
        listed = operation_list.metadata.get(key)
        if listed is None:
            raise ValueError(f"{operation_list.path} 缺少安全标头 {key}")
        if listed != current:
            raise ValueError(
                f"{operation_list.path} 的 {key} 已过期："
                f"{listed!r} != {current!r}"
            )


def path_lexists(path: Path) -> bool:
    return os.path.lexists(path)


def ensure_safe_ancestors(root: Path, relative: str) -> None:
    current = root
    for part in PurePosixPath(relative).parts[:-1]:
        current = current / part
        if not path_lexists(current):
            continue
        if current.is_symlink():
            raise ValueError(f"路径祖先是符号链接，拒绝操作：{current}")
        if not current.is_dir():
            raise ValueError(f"路径祖先不是目录，拒绝操作：{current}")


def validate_operation(
    operation: str,
    relative: str,
    official_root: Path,
    internal_root: Path,
) -> None:
    ensure_safe_ancestors(official_root, relative)
    ensure_safe_ancestors(internal_root, relative)
    source = official_root / relative
    destination = internal_root / relative
    source_copyable = source.is_symlink() or source.is_file()
    destination_exists = path_lexists(destination)
    destination_copyable = destination.is_symlink() or destination.is_file()

    if operation == "copy":
        if not source_copyable:
            raise ValueError(f"copy 源不是普通文件或符号链接：{relative}")
        if destination_exists:
            raise ValueError(f"copy 目标已经存在：{relative}")
    elif operation == "replace":
        if not source_copyable:
            raise ValueError(f"replace 源不是普通文件或符号链接：{relative}")
        if not destination_exists or not destination_copyable:
            raise ValueError(f"replace 目标不是现有普通文件或符号链接：{relative}")
    elif operation == "delete":
        if path_lexists(source):
            raise ValueError(f"delete 路径仍存在于目标官方树：{relative}")
        if not destination_exists or not destination_copyable:
            raise ValueError(f"delete 目标不是现有普通文件或符号链接：{relative}")
    else:
        raise ValueError(f"未知操作：{operation}")


def atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_symlink():
        temporary_directory = Path(
            tempfile.mkdtemp(
                prefix=f".{destination.name}.sync-",
                dir=destination.parent,
            )
        )
        temporary = temporary_directory / "entry"
        try:
            temporary.symlink_to(os.readlink(source))
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
            temporary_directory.rmdir()
        return

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.sync-",
        dir=destination.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        shutil.copy2(source, temporary, follow_symlinks=False)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def execute_operation_lists(
    official_root: Path,
    internal_root: Path,
    lists: Sequence[ParsedOperationList],
    apply: bool,
) -> dict[str, int]:
    all_selected: dict[str, str] = {}
    for operation_list in lists:
        for relative in operation_list.paths:
            previous = all_selected.get(relative)
            if previous is not None:
                raise ValueError(
                    f"路径同时出现在 {previous} 与 {operation_list.operation} "
                    f"清单中：{relative}"
                )
            all_selected[relative] = operation_list.operation

    for operation_list in lists:
        for relative in operation_list.paths:
            validate_operation(
                operation_list.operation,
                relative,
                official_root,
                internal_root,
            )

    counts = {operation: 0 for operation in OPERATIONS}
    for operation_list in lists:
        for relative in operation_list.paths:
            if apply:
                source = official_root / relative
                destination = internal_root / relative
                if operation_list.operation in {"copy", "replace"}:
                    atomic_copy(source, destination)
                else:
                    destination.unlink()
            counts[operation_list.operation] += 1
            prefix = "已执行" if apply else "dry-run"
            print(f"[{prefix}] {operation_list.operation}: {relative}")
    return counts


def run_inventory(args: argparse.Namespace) -> int:
    if args.base is None:
        raise ValueError("盘点模式必须提供 --base")
    base = normalize_root(args.base, "旧官方")
    official = normalize_root(args.official, "目标官方")
    internal = normalize_root(args.internal, "内部")
    if len({base, official, internal}) != 3:
        raise ValueError("--base、--official 与 --internal 必须是三个不同目录")

    roots = {
        "base": discover_root("base", base, args.base_commit),
        "official": discover_root(
            "official", official, args.official_commit
        ),
        "internal": discover_root(
            "internal", internal, args.internal_commit
        ),
    }
    populate_exported_tree_tracking(
        roots["base"], (roots["official"], roots["internal"])
    )
    excludes = (
        () if args.no_default_excludes else DEFAULT_EXCLUDES
    ) + tuple(args.exclude)
    inventory = build_inventory(roots, excludes)

    if args.report:
        write_json_report(args.report, inventory)
    for operation, output in (
        ("copy", args.copy_list),
        ("replace", args.replace_list),
        ("delete", args.delete_list),
    ):
        if output:
            write_operation_list(output, operation, inventory)

    print(json.dumps(inventory["counts"], ensure_ascii=False, indent=2))
    return 0


def run_execution(args: argparse.Namespace) -> int:
    official = normalize_root(args.official, "目标官方")
    internal = normalize_root(args.internal, "内部")
    if official == internal:
        raise ValueError("--official 与 --internal 不能是同一目录")
    list_arguments = {
        "copy": args.copy_list,
        "replace": args.replace_list,
        "delete": args.delete_list,
    }
    if not any(list_arguments.values()):
        raise ValueError("--apply/--dry-run 至少需要一份显式操作清单")
    if args.report:
        raise ValueError("执行模式不生成盘点报告；请先单独运行盘点模式")

    official_context = discover_root(
        "official", official, args.official_commit
    )
    internal_context = discover_root(
        "internal", internal, args.internal_commit
    )
    lists = [
        read_operation_list(path, operation)
        for operation, path in list_arguments.items()
        if path is not None
    ]
    for operation_list in lists:
        validate_list_context(
            operation_list, official_context, internal_context
        )
    counts = execute_operation_lists(
        official,
        internal,
        lists,
        apply=args.apply,
    )
    print(json.dumps({"applied": args.apply, "counts": counts}, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.apply or args.dry_run:
            return run_execution(args)
        return run_inventory(args)
    except (OSError, ValueError) as error:
        print(f"错误：{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
