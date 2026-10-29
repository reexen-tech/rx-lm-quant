#!/usr/bin/env python3
"""Offline coverage for the official upstream revision query helper."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import query_official as query


OFFICIAL_URL = "https://github.com/ggml-org/llama.cpp.git"
COMMIT = "a" * 40
OTHER_COMMIT = "b" * 40
HEAD_OUTPUT = f"ref: refs/heads/master\tHEAD\n{COMMIT}\tHEAD\n".encode()
TLS_ERROR = (
    b"fatal: unable to access 'https://github.com/ggml-org/llama.cpp.git/': "
    b"GnuTLS recv error (-110): The TLS connection was non-properly terminated.\n"
)


@contextlib.contextmanager
def mock_retry_sleep():
    # Keep subprocess's own time.sleep intact when it waits for local Git.
    with mock.patch.object(query, "time", wraps=time) as clock:
        clock.sleep = mock.Mock()
        yield clock.sleep


class QueryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temporary.name)
        self.output = self.workspace / "query"

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def run_main(self, extra: list[str] | None = None) -> int:
        with contextlib.redirect_stdout(io.StringIO()):
            with contextlib.redirect_stderr(io.StringIO()):
                return query.main(
                    ["--output-dir", str(self.output), *(extra or [])]
                )

    def result(self) -> dict[str, object]:
        result = json.loads((self.output / "result.json").read_text())
        self.assertEqual(result["schema_version"], 1)
        self.assertTrue((self.output / "report.md").is_file())
        for attempt in result["attempts"]:
            for field in ("stdout", "stderr"):
                relative = Path(attempt[field])
                self.assertFalse(relative.is_absolute())
                self.assertNotIn("..", relative.parts)
                self.assertEqual(
                    hashlib.sha256((self.output / relative).read_bytes()).hexdigest(),
                    attempt[f"{field}_sha256"],
                )
            self.assertTrue(attempt["started_at"])
            self.assertGreaterEqual(attempt["elapsed_seconds"], 0)
            self.assertIsInstance(attempt["classification"], str)
            self.assertIsInstance(attempt["retryable"], bool)
        return result

    def assert_no_target(self, result: dict[str, object]) -> None:
        self.assertIn(result["status"], ("failed", "error"))
        self.assertIsNone(result["target_ref"])
        self.assertIsNone(result["target_commit"])
        self.assertIsNone(result["successful_attempt"])

    def test_transient_tls_failure_then_success_freezes_only_success(self) -> None:
        partial = f"ref: refs/heads/stale\tHEAD\n{OTHER_COMMIT}\tHEAD\n".encode()
        with mock.patch.object(
            query,
            "run_query",
            side_effect=[(128, partial, TLS_ERROR, False), (0, HEAD_OUTPUT, b"", False)],
        ) as run:
            with mock_retry_sleep() as sleep:
                self.assertEqual(self.run_main(), 0)
        result = self.result()
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["source_url"], OFFICIAL_URL)
        self.assertEqual(result["requested_ref"], "HEAD")
        self.assertEqual(result["target_ref"], "refs/heads/master")
        self.assertEqual(result["target_commit"], COMMIT)
        self.assertEqual(result["successful_attempt"], 2)
        self.assertEqual(len(result["attempts"]), 2)
        first, second = result["attempts"]
        self.assertEqual(first["number"], 1)
        self.assertEqual(first["exit_code"], 128)
        self.assertTrue(first["retryable"])
        self.assertEqual(first["retry_delay_seconds"], 2)
        self.assertEqual(first["stdout"], "attempt-1.stdout.log")
        self.assertEqual(first["stderr"], "attempt-1.stderr.log")
        self.assertEqual((self.output / first["stdout"]).read_bytes(), partial)
        self.assertEqual((self.output / first["stderr"]).read_bytes(), TLS_ERROR)
        self.assertEqual(second["number"], 2)
        self.assertEqual(second["exit_code"], 0)
        self.assertFalse(second["timed_out"])
        self.assertEqual(second["retry_delay_seconds"], 0)
        self.assertEqual(run.call_count, 2)
        sleep.assert_called_once_with(2)

    def test_transient_failure_exhausts_attempts(self) -> None:
        with mock.patch.object(
            query, "run_query", return_value=(128, b"", TLS_ERROR, False)
        ) as run:
            with mock_retry_sleep() as sleep:
                self.assertEqual(self.run_main(), 2)
        result = self.result()
        self.assert_no_target(result)
        self.assertEqual(run.call_count, 3)
        self.assertEqual(sleep.call_args_list, [mock.call(2), mock.call(5)])
        self.assertEqual(
            [attempt["retry_delay_seconds"] for attempt in result["attempts"]],
            [2, 5, 0],
        )

    def test_timeout_can_retry_and_honors_options(self) -> None:
        with mock.patch.object(
            query,
            "run_query",
            side_effect=[(None, b"partial", b"", True), (0, HEAD_OUTPUT, b"", False)],
        ) as run:
            with mock_retry_sleep():
                self.assertEqual(
                    self.run_main(["--attempts", "2", "--timeout-seconds", "0.5"]),
                    0,
                )
        result = self.result()
        self.assertTrue(result["attempts"][0]["timed_out"])
        self.assertTrue(result["attempts"][0]["retryable"])
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            timeout = call.kwargs.get("timeout", call.args[1] if len(call.args) > 1 else None)
            self.assertEqual(timeout, 0.5)

    def test_permanent_git_errors_do_not_retry(self) -> None:
        errors = [
            b"fatal: Authentication failed for 'https://github.com/ggml-org/llama.cpp.git/'\n",
            b"fatal: could not read Username for 'https://github.com': terminal prompts disabled\n",
            b"fatal: unable to access 'https://github.com/ggml-org/llama.cpp.git/': "
            b"server certificate verification failed. CAfile: none CRLfile: none\n",
            b"fatal: unable to access 'https://github.com/ggml-org/llama.cpp.git/': "
            b"SSL certificate problem: certificate has expired\n",
            b"fatal: unable to access 'https://github.com/ggml-org/llama.cpp.git/': "
            b"The requested URL returned error: 403\n",
            b"fatal: unable to access 'https://github.com/ggml-org/llama.cpp.git/': "
            b"The requested URL returned error: 404\n",
            b"fatal: unexpected repository error\n",
        ]
        for index, error in enumerate(errors):
            with self.subTest(error=error):
                self.output = self.workspace / f"permanent-{index}"
                with mock.patch.object(
                    query, "run_query", return_value=(128, b"", error, False)
                ) as run:
                    with mock_retry_sleep() as sleep:
                        self.assertEqual(self.run_main(), 2)
                result = self.result()
                self.assert_no_target(result)
                self.assertEqual(len(result["attempts"]), 1)
                self.assertFalse(result["attempts"][0]["retryable"])
                run.assert_called_once()
                sleep.assert_not_called()

    def test_transient_http_server_error_retries(self) -> None:
        error = (
            b"fatal: unable to access 'https://github.com/ggml-org/llama.cpp.git/': "
            b"The requested URL returned error: 503\n"
        )
        with mock.patch.object(
            query,
            "run_query",
            side_effect=[(128, b"", error, False), (0, HEAD_OUTPUT, b"", False)],
        ):
            with mock_retry_sleep() as sleep:
                self.assertEqual(self.run_main(), 0)
        self.assertEqual(self.result()["successful_attempt"], 2)
        sleep.assert_called_once_with(2)

    def test_known_transient_transport_errors_retry(self) -> None:
        errors = [
            *(
                (
                    "fatal: unable to access 'https://github.com/ggml-org/llama.cpp.git/': "
                    f"The requested URL returned error: {status}\n"
                ).encode()
                for status in (408, 429, 502, 503, 504)
            ),
            b"fatal: unable to access 'https://github.com/ggml-org/llama.cpp.git/': "
            b"Recv failure: Connection reset by peer\n",
            b"fatal: unable to access 'https://github.com/ggml-org/llama.cpp.git/': "
            b"Failed to connect to github.com port 443: Connection timed out\n",
            b"fatal: unable to access 'https://github.com/ggml-org/llama.cpp.git/': "
            b"Operation timed out after 45000 milliseconds with 0 bytes received\n",
            b"fatal: unable to access 'https://github.com/ggml-org/llama.cpp.git/': "
            b"Could not resolve host: github.com: Temporary failure in name resolution\n",
        ]
        for index, error in enumerate(errors):
            with self.subTest(error=error):
                self.output = self.workspace / f"transport-{index}"
                with mock.patch.object(
                    query,
                    "run_query",
                    side_effect=[(128, b"", error, False), (0, HEAD_OUTPUT, b"", False)],
                ) as run:
                    with mock_retry_sleep() as sleep:
                        self.assertEqual(self.run_main(), 0)
                result = self.result()
                self.assertEqual(result["successful_attempt"], 2)
                self.assertTrue(result["attempts"][0]["retryable"])
                self.assertEqual(run.call_count, 2)
                sleep.assert_called_once_with(2)

    def test_unqualified_dns_failure_does_not_retry(self) -> None:
        error = (
            b"fatal: unable to access 'https://github.com/ggml-org/llama.cpp.git/': "
            b"Could not resolve host: github.com\n"
        )
        with mock.patch.object(
            query, "run_query", return_value=(128, b"", error, False)
        ) as run:
            with mock_retry_sleep() as sleep:
                self.assertEqual(self.run_main(), 2)
        result = self.result()
        self.assert_no_target(result)
        self.assertFalse(result["attempts"][0]["retryable"])
        run.assert_called_once()
        sleep.assert_not_called()

    def test_single_attempt_never_sleeps_after_retryable_failure(self) -> None:
        with mock.patch.object(
            query, "run_query", return_value=(128, b"", TLS_ERROR, False)
        ) as run:
            with mock_retry_sleep() as sleep:
                self.assertEqual(self.run_main(["--attempts=1"]), 2)
        result = self.result()
        self.assert_no_target(result)
        self.assertEqual(len(result["attempts"]), 1)
        self.assertTrue(result["attempts"][0]["retryable"])
        self.assertEqual(result["attempts"][0]["retry_delay_seconds"], 0)
        run.assert_called_once()
        sleep.assert_not_called()

    def test_saved_evidence_redacts_url_credentials_and_tokens(self) -> None:
        url = (
            "https://query-test-user:query-test-password@example.invalid/repo.git"
            "?token=query-test-token#query-test-fragment"
        )
        stdout = f"The test transport echoed {url}\n".encode()
        stderr = f"fatal: unable to access '{url}': GnuTLS recv error (-110)\n".encode()
        with mock.patch.object(
            query, "run_query", return_value=(128, stdout, stderr, False)
        ) as run:
            self.assertEqual(self.run_main(["--url", url, "--attempts=1"]), 2)
        result = self.result()
        self.assert_no_target(result)
        for path in self.output.iterdir():
            saved = path.read_text(encoding="utf-8")
            for secret in (
                "query-test-user",
                "query-test-password",
                "query-test-token",
                "query-test-fragment",
            ):
                with self.subTest(path=path.name, secret=secret):
                    self.assertNotIn(secret, saved)
        self.assertIn("[redacted]", result["source_url"])
        for stream in ("stdout", "stderr"):
            saved_log = self.output / result["attempts"][0][stream]
            self.assertIn("[redacted]", saved_log.read_text())
        self.assertIn(url, run.call_args.args[0])

    def test_permanent_error_takes_precedence_over_transient_text(self) -> None:
        error = TLS_ERROR + b"fatal: Authentication failed for 'https://github.com/'\n"
        with mock.patch.object(
            query, "run_query", return_value=(128, b"", error, False)
        ) as run:
            with mock_retry_sleep() as sleep:
                self.assertEqual(self.run_main(), 2)
        self.assert_no_target(self.result())
        run.assert_called_once()
        sleep.assert_not_called()

    def test_invalid_reference_output_does_not_retry(self) -> None:
        outputs = [
            b"",
            b"garbage\n",
            f"{COMMIT}\tHEAD\n".encode(),
            b"ref: refs/heads/master\tHEAD\nnot-a-sha\tHEAD\n",
            f"ref: refs/heads/master\tHEAD\n{'a' * 39}\tHEAD\n".encode(),
            f"ref: refs/heads/master\tHEAD\n{'a' * 64}\tHEAD\n".encode(),
            f"ref: refs/heads/master\tHEAD\n{COMMIT}\trefs/heads/other\n".encode(),
            HEAD_OUTPUT + f"{OTHER_COMMIT}\trefs/heads/master\n".encode(),
            HEAD_OUTPUT + f"{COMMIT}\tHEAD\n".encode(),
            HEAD_OUTPUT + f"{OTHER_COMMIT}\tHEAD\n".encode(),
            HEAD_OUTPUT + b"ref: refs/heads/other\tHEAD\n",
        ]
        for index, stdout in enumerate(outputs):
            with self.subTest(stdout=stdout):
                self.output = self.workspace / f"invalid-{index}"
                with mock.patch.object(
                    query, "run_query", return_value=(0, stdout, b"", False)
                ) as run:
                    with mock_retry_sleep() as sleep:
                        self.assertEqual(self.run_main(), 2)
                self.assert_no_target(self.result())
                run.assert_called_once()
                sleep.assert_not_called()

    def test_query_launch_failure_does_not_retry(self) -> None:
        with mock.patch.object(
            query, "run_query", side_effect=FileNotFoundError("git is unavailable")
        ) as run:
            with mock_retry_sleep() as sleep:
                self.assertEqual(self.run_main(), 2)
        self.assert_no_target(self.result())
        run.assert_called_once()
        sleep.assert_not_called()

    def test_failed_evidence_save_does_not_publish_a_target(self) -> None:
        original_save = query.save
        saves = 0

        def fail_first_save(output, result):
            nonlocal saves
            saves += 1
            if saves == 1:
                raise OSError("simulated evidence write failure")
            original_save(output, result)

        with mock.patch.object(
            query, "run_query", return_value=(0, HEAD_OUTPUT, b"", False)
        ):
            with mock.patch.object(query, "save", side_effect=fail_first_save):
                self.assertEqual(self.run_main(), 2)
        self.assertEqual(saves, 2)
        result = self.result()
        self.assertEqual(result["status"], "error")
        self.assert_no_target(result)

    def test_output_directory_is_never_overwritten(self) -> None:
        self.output.mkdir()
        existing = self.output / "result.json"
        existing.write_text("existing evidence\n", encoding="utf-8")
        with mock.patch.object(query, "run_query") as run:
            self.assertEqual(self.run_main(), 2)
        self.assertEqual(existing.read_text(), "existing evidence\n")
        self.assertEqual(list(self.output.iterdir()), [existing])
        run.assert_not_called()

    def test_invalid_ref_is_rejected_before_running_git(self) -> None:
        for ref in ("master", "v1", "--upload-pack=anything", "refs/heads/a*"):
            with self.subTest(ref=ref):
                with mock.patch.object(query, "run_query") as run:
                    try:
                        exit_code = self.run_main(["--ref", ref])
                    except SystemExit as error:
                        exit_code = error.code
                    self.assertEqual(exit_code, 2)
                    run.assert_not_called()

    def test_invalid_timeout_is_rejected_before_running_git(self) -> None:
        for value in ("0", "-1", "nan", "inf", "-inf"):
            with self.subTest(timeout=value):
                with mock.patch.object(query, "run_query") as run:
                    with self.assertRaises(SystemExit) as raised:
                        self.run_main([f"--timeout-seconds={value}"])
                self.assertEqual(raised.exception.code, 2)
                self.assertFalse(self.output.exists())
                run.assert_not_called()


@unittest.skipUnless(shutil.which("git"), "git is required for local integration tests")
class LocalGitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temporary.name)
        self.repository = self.workspace / "repository"
        self.repository.mkdir()
        self.git("init", "--initial-branch=main")
        identity = ("-c", "user.name=Query Test", "-c", "user.email=query@example.invalid")
        self.git(*identity, "commit", "--allow-empty", "-m", "initial")
        self.commit = self.git("rev-parse", "HEAD").strip()
        self.git("branch", "feature/check")
        self.git(*identity, "tag", "-a", "v1", "-m", "annotated tag")
        self.git("tag", "lightweight")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def git(self, *arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(self.repository), *arguments],
            check=True,
            capture_output=True,
            text=True,
            env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull},
        ).stdout

    def test_cli_resolves_head_branch_and_annotated_tag_offline(self) -> None:
        references = (
            ("HEAD", "refs/heads/main"),
            ("refs/heads/feature/check", "refs/heads/feature/check"),
            ("refs/tags/v1", "refs/tags/v1"),
            ("refs/tags/lightweight", "refs/tags/lightweight"),
        )
        for index, (ref, target_ref) in enumerate(references):
            with self.subTest(ref=ref):
                output = self.workspace / f"output-{index}"
                result = subprocess.run(
                    [
                        sys.executable,
                        str(Path(query.__file__)),
                        "--url",
                        self.repository.as_uri(),
                        "--ref",
                        ref,
                        "--output-dir",
                        str(output),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                evidence = json.loads((output / "result.json").read_text())
                self.assertEqual(evidence["target_ref"], target_ref)
                self.assertEqual(evidence["target_commit"], self.commit)
                self.assertEqual(evidence["successful_attempt"], 1)
                self.assertEqual(evidence["attempts"][0]["exit_code"], 0)
                if ref == "refs/tags/v1":
                    tag_object = self.git("rev-parse", ref).strip()
                    self.assertNotEqual(evidence["target_commit"], tag_object)

    def test_implicit_git_url_rewrite_cannot_change_the_official_source(self) -> None:
        output = self.workspace / "rewritten-source"
        local_url = self.repository.as_uri()
        environment = {
            **os.environ,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": f"url.{local_url}.insteadOf",
            "GIT_CONFIG_VALUE_0": OFFICIAL_URL,
        }
        result = subprocess.run(
            [sys.executable, str(Path(query.__file__)), "--output-dir", str(output)],
            env=environment,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        evidence = json.loads((output / "result.json").read_text())
        self.assertEqual(evidence["status"], "error")
        self.assertEqual(evidence["source_url"], OFFICIAL_URL)
        self.assertEqual(evidence["effective_source_url"], local_url)
        self.assertIsNone(evidence["target_ref"])
        self.assertIsNone(evidence["target_commit"])
        self.assertIsNone(evidence["successful_attempt"])


@unittest.skipUnless(
    sys.platform.startswith("linux"), "descendant state check requires Linux /proc"
)
class TimeoutTests(unittest.TestCase):
    def test_query_process_is_noninteractive_and_uses_stable_messages(self) -> None:
        program = (
            "import json, os; "
            "print(json.dumps({name: os.environ.get(name) for name in "
            "('LC_ALL', 'GIT_TERMINAL_PROMPT', 'GCM_INTERACTIVE')}))"
        )
        exit_code, stdout, stderr, timed_out = query.run_query(
            [sys.executable, "-c", program], timeout=5
        )
        self.assertEqual(exit_code, 0)
        self.assertFalse(timed_out)
        self.assertEqual(stderr, b"")
        self.assertEqual(
            json.loads(stdout),
            {"LC_ALL": "C", "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "Never"},
        )

    def test_timeout_terminates_descendants_and_preserves_partial_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            pid_file = Path(temporary) / "child.pid"
            program = (
                "import pathlib, subprocess, sys, time; "
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid)); "
                "print('partial stdout', flush=True); "
                "print('partial stderr', file=sys.stderr, flush=True); "
                "time.sleep(60)"
            )
            before = time.monotonic()
            child_pid = None
            try:
                _, stdout, stderr, timed_out = query.run_query(
                    [sys.executable, "-c", program], timeout=0.5
                )
                self.assertTrue(timed_out)
                self.assertLess(time.monotonic() - before, 5)
                self.assertIn(b"partial stdout", stdout)
                self.assertIn(b"partial stderr", stderr)
                self.assertTrue(pid_file.is_file())
                child_pid = int(pid_file.read_text())
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    state_file = Path(f"/proc/{child_pid}/stat")
                    try:
                        state = state_file.read_text().split()[2]
                    except (FileNotFoundError, ProcessLookupError):
                        break
                    if state == "Z":
                        break
                    time.sleep(0.02)
                else:
                    self.fail("the timed-out query left a running child process")
            finally:
                if child_pid is None and pid_file.exists():
                    child_pid = int(pid_file.read_text())
                if child_pid is not None:
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(child_pid, signal.SIGKILL)


if __name__ == "__main__":
    unittest.main()
