#!/usr/bin/env python3
"""Independent unittest coverage for sync_official_snapshot.py."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sync_official_snapshot as sync


def write(root: Path, relative: str, content: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def context(
    label: str,
    root: Path,
    commit_character: str,
    tracked_paths: set[str] | None = None,
) -> sync.RootContext:
    return sync.RootContext(
        label=label,
        path=root.resolve(),
        commit=commit_character * 40,
        commit_source="test",
        git_dirty_tracked=False,
        tracked_paths=tracked_paths or set(),
        tracked_source="test",
    )


def list_inventory(
    base: sync.RootContext,
    official: sync.RootContext,
    internal: sync.RootContext,
    operations: dict[str, list[str]],
) -> dict[str, object]:
    return {
        "roots": {
            "base": base.as_json(),
            "official": official.as_json(),
            "internal": internal.as_json(),
        },
        "operations": operations,
    }


class InventoryTests(unittest.TestCase):
    def test_three_way_classification_and_explicit_lists(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            base = workspace / "base"
            official = workspace / "official"
            internal = workspace / "internal"
            for root in (base, official, internal):
                root.mkdir()

            for root in (base, official, internal):
                write(root, "unchanged.txt", "same")
            write(base, "replace.txt", "old")
            write(official, "replace.txt", "new official")
            write(internal, "replace.txt", "old")
            write(official, "copy.txt", "new official")
            write(base, "delete.txt", "old")
            write(internal, "delete.txt", "old")

            write(base, "internal-only.txt", "old")
            write(official, "internal-only.txt", "old")
            write(internal, "internal-only.txt", "custom")
            write(base, "both-same.txt", "old")
            write(official, "both-same.txt", "shared new")
            write(internal, "both-same.txt", "shared new")
            write(base, "conflict.txt", "old")
            write(official, "conflict.txt", "official")
            write(internal, "conflict.txt", "internal")

            write(official, "models/model.cpp", "source directory included")
            pyc_path = "pkg/__pycache__/tracked.cpython-314.pyc"
            for root in (base, official, internal):
                write(root, pyc_path, "tracked bytecode")
                write(
                    root,
                    "pkg/__pycache__/untracked.cpython-314.pyc",
                    "untracked bytecode",
                )

            roots = {
                "base": context("base", base, "a", {pyc_path}),
                "official": context("official", official, "b", {pyc_path}),
                "internal": context("internal", internal, "c", {pyc_path}),
            }
            inventory = sync.build_inventory(roots, sync.DEFAULT_EXCLUDES)
            categories = inventory["classifications"]
            operations = inventory["operations"]

            self.assertIn("unchanged.txt", categories["unchanged"])
            self.assertIn(
                "replace.txt", categories["official_changed_only"]
            )
            self.assertIn(
                "internal-only.txt", categories["internal_changed_only"]
            )
            self.assertIn("both-same.txt", categories["both_changed_same"])
            self.assertIn("conflict.txt", categories["conflict"])
            self.assertEqual(
                operations,
                {
                    "copy": ["copy.txt", "models/model.cpp"],
                    "replace": ["replace.txt"],
                    "delete": ["delete.txt"],
                },
            )
            self.assertFalse(inventory["default_models_directory_excluded"])
            self.assertEqual(
                inventory["tracked_pyc"],
                [{"path": pyc_path, "trees": ["base", "official", "internal"]}],
            )
            inventoried_paths = {
                entry["path"] for entry in inventory["entries"]
            }
            self.assertIn(pyc_path, inventoried_paths)
            self.assertNotIn(
                "pkg/__pycache__/untracked.cpython-314.pyc",
                inventoried_paths,
            )

    def test_executable_bit_is_a_change(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            roots_on_disk = {
                label: workspace / label
                for label in ("base", "official", "internal")
            }
            for root in roots_on_disk.values():
                root.mkdir()
                write(root, "tool.sh", "#!/bin/sh\n")
                (root / "tool.sh").chmod(0o644)
            (roots_on_disk["official"] / "tool.sh").chmod(0o755)
            roots = {
                label: context(label, root, character)
                for (label, root), character in zip(
                    roots_on_disk.items(), ("a", "b", "c"), strict=True
                )
            }

            inventory = sync.build_inventory(roots, ())
            self.assertEqual(
                inventory["operations"]["replace"], ["tool.sh"]
            )


class OperationListTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temporary.name)
        self.base_root = self.workspace / "base"
        self.official_root = self.workspace / "official"
        self.internal_root = self.workspace / "internal"
        for root in (self.base_root, self.official_root, self.internal_root):
            root.mkdir()
        self.base = context("base", self.base_root, "a")
        self.official = context("official", self.official_root, "b")
        self.internal = context("internal", self.internal_root, "c")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write_lists(
        self,
        operations: dict[str, list[str]],
    ) -> dict[str, Path]:
        inventory = list_inventory(
            self.base, self.official, self.internal, operations
        )
        paths: dict[str, Path] = {}
        for operation in sync.OPERATIONS:
            destination = self.workspace / f"{operation}.txt"
            sync.write_operation_list(destination, operation, inventory)
            paths[operation] = destination
        return paths

    def run_main(self, extra: list[str]) -> tuple[int, str, str]:
        arguments = [
            "--official",
            str(self.official_root),
            "--internal",
            str(self.internal_root),
            "--official-commit",
            self.official.commit,
            "--internal-commit",
            self.internal.commit,
            *extra,
        ]
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            result = sync.main(arguments)
        return result, stdout.getvalue(), stderr.getvalue()

    def test_dry_run_then_apply_requires_separate_delete_list(self) -> None:
        write(self.official_root, "new.txt", "new")
        write(self.official_root, "replace.txt", "official")
        write(self.internal_root, "replace.txt", "internal")
        write(self.internal_root, "obsolete.txt", "obsolete")
        lists = self.write_lists(
            {
                "copy": ["new.txt"],
                "replace": ["replace.txt"],
                "delete": ["obsolete.txt"],
            }
        )

        result, _, error = self.run_main(
            [
                "--copy-list",
                str(lists["copy"]),
                "--replace-list",
                str(lists["replace"]),
                "--delete-list",
                str(lists["delete"]),
                "--dry-run",
            ]
        )
        self.assertEqual(result, 0, error)
        self.assertFalse((self.internal_root / "new.txt").exists())
        self.assertEqual(
            (self.internal_root / "replace.txt").read_text(), "internal"
        )
        self.assertTrue((self.internal_root / "obsolete.txt").exists())

        result, _, error = self.run_main(
            [
                "--copy-list",
                str(lists["copy"]),
                "--replace-list",
                str(lists["replace"]),
                "--apply",
            ]
        )
        self.assertEqual(result, 0, error)
        self.assertEqual((self.internal_root / "new.txt").read_text(), "new")
        self.assertEqual(
            (self.internal_root / "replace.txt").read_text(), "official"
        )
        self.assertTrue((self.internal_root / "obsolete.txt").exists())

        result, _, error = self.run_main(
            ["--delete-list", str(lists["delete"]), "--apply"]
        )
        self.assertEqual(result, 0, error)
        self.assertFalse((self.internal_root / "obsolete.txt").exists())

    def test_rejects_wrong_list_type_and_stale_context(self) -> None:
        write(self.official_root, "new.txt", "new")
        lists = self.write_lists(
            {"copy": ["new.txt"], "replace": [], "delete": []}
        )

        with self.assertRaisesRegex(ValueError, "operation 标头"):
            sync.read_operation_list(lists["copy"], "replace")

        parsed = sync.read_operation_list(lists["copy"], "copy")
        stale_internal = context("internal", self.internal_root, "d")
        with self.assertRaisesRegex(ValueError, "internal_commit 已过期"):
            sync.validate_list_context(
                parsed, self.official, stale_internal
            )

    def test_rejects_overlapping_lists_before_mutation(self) -> None:
        write(self.official_root, "same-path.txt", "official")
        write(self.internal_root, "same-path.txt", "internal")
        lists = self.write_lists(
            {
                "copy": ["same-path.txt"],
                "replace": ["same-path.txt"],
                "delete": [],
            }
        )
        parsed = [
            sync.read_operation_list(lists["copy"], "copy"),
            sync.read_operation_list(lists["replace"], "replace"),
        ]
        with self.assertRaisesRegex(ValueError, "同时出现在"):
            sync.execute_operation_lists(
                self.official_root,
                self.internal_root,
                parsed,
                apply=True,
            )
        self.assertEqual(
            (self.internal_root / "same-path.txt").read_text(), "internal"
        )

    def test_rejects_destination_symlink_ancestor(self) -> None:
        outside = self.workspace / "outside"
        outside.mkdir()
        write(self.official_root, "linked/new.txt", "new")
        (self.internal_root / "linked").symlink_to(outside, target_is_directory=True)
        lists = self.write_lists(
            {"copy": ["linked/new.txt"], "replace": [], "delete": []}
        )
        parsed = [sync.read_operation_list(lists["copy"], "copy")]

        with self.assertRaisesRegex(ValueError, "路径祖先是符号链接"):
            sync.execute_operation_lists(
                self.official_root,
                self.internal_root,
                parsed,
                apply=True,
            )
        self.assertFalse((outside / "new.txt").exists())


class ValidationTests(unittest.TestCase):
    def test_default_excludes_keep_models_source(self) -> None:
        self.assertFalse(
            sync.is_excluded("models/model.cpp", sync.DEFAULT_EXCLUDES, False)
        )
        self.assertTrue(
            sync.is_excluded(
                "pkg/__pycache__/module.pyc",
                sync.DEFAULT_EXCLUDES,
                False,
            )
        )

    def test_relative_path_validation(self) -> None:
        self.assertEqual(sync.validate_relative_path("src/file.cpp"), "src/file.cpp")
        for unsafe in ("", "/etc/passwd", "../outside", "a/../outside", "a//b"):
            with self.subTest(unsafe=unsafe):
                with self.assertRaises(ValueError):
                    sync.validate_relative_path(unsafe)


if __name__ == "__main__":
    unittest.main()
