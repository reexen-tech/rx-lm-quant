"""Execution directories stay readable and never collide across processes."""
from concurrent.futures import ProcessPoolExecutor
import datetime
import errno
import multiprocessing
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import quant_pipeline.artifacts as artifacts


TIMESTAMP = '20261014T073308456105Z'
_FIXED_TIME = datetime.datetime(2026, 10, 14, 7, 33, 8, 456105, tzinfo=datetime.timezone.utc)


class FixedDateTime(datetime.datetime):
    @classmethod
    def now(cls, tz=None):
        if tz != datetime.timezone.utc:
            raise AssertionError('execution IDs must use UTC')
        return _FIXED_TIME


def _create_in_process(root):
    with patch.object(artifacts.datetime, 'datetime', FixedDateTime):
        execution = artifacts.OutputLayout(Path(root)).create_execution()
        (execution.logs / 'owner.txt').write_text(execution.execution_id)
        return execution.execution_id


class ExecutionLayoutTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='rx-execution-layout-')
        self.addCleanup(temporary.cleanup)
        self.layout = artifacts.OutputLayout(Path(temporary.name) / 'task')
        clock = patch.object(artifacts.datetime, 'datetime', FixedDateTime)
        clock.start()
        self.addCleanup(clock.stop)

    def test_timestamp_has_no_random_suffix(self):
        execution = self.layout.create_execution()
        self.assertEqual(execution.execution_id, TIMESTAMP)
        self.assertEqual(execution.root, self.layout.executions / TIMESTAMP)
        self.assertTrue(execution.logs.is_dir())
        self.assertTrue(execution.reports.is_dir())

    def test_collisions_add_numbers_and_preserve_existing_records(self):
        first = self.layout.create_execution()
        (first.reports / 'keep.txt').write_text('existing report')
        second = self.layout.create_execution()
        third = self.layout.create_execution()
        self.assertEqual([first.execution_id, second.execution_id, third.execution_id],
                         [TIMESTAMP, TIMESTAMP + '-1', TIMESTAMP + '-2'])
        self.assertEqual((first.reports / 'keep.txt').read_text(), 'existing report')
        for execution in (second, third):
            self.assertTrue(execution.logs.is_dir())
            self.assertTrue(execution.reports.is_dir())

    def test_existing_file_is_not_overwritten(self):
        self.layout.executions.mkdir(parents=True)
        occupied = self.layout.executions / TIMESTAMP
        occupied.write_text('existing file')
        execution = self.layout.create_execution()
        self.assertEqual(execution.execution_id, TIMESTAMP + '-1')
        self.assertEqual(occupied.read_text(), 'existing file')

    def test_processes_share_the_same_timestamp_without_overwriting(self):
        context = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers=4, mp_context=context) as pool:
            names = list(pool.map(_create_in_process, [str(self.layout.root)] * 16))
        self.assertEqual(len(set(names)), 16)
        self.assertEqual(set(names), {TIMESTAMP, *(f'{TIMESTAMP}-{i}' for i in range(1, 16))})
        for name in names:
            execution = self.layout.executions / name
            self.assertEqual((execution / 'logs/owner.txt').read_text(), name)
            self.assertTrue((execution / 'reports').is_dir())

    def test_invalid_executions_parent_fails_instead_of_retrying(self):
        self.layout.root.mkdir()
        self.layout.executions.write_text('not a directory')
        with self.assertRaises(OSError):
            self.layout.create_execution()
        self.assertEqual(self.layout.executions.read_text(), 'not a directory')

    def test_permission_error_is_not_treated_as_a_collision(self):
        original_mkdir = Path.mkdir

        def deny_candidate(path, *args, **kwargs):
            if path.name == TIMESTAMP:
                raise PermissionError(errno.EACCES, 'permission denied', str(path))
            return original_mkdir(path, *args, **kwargs)

        with patch.object(Path, 'mkdir', deny_candidate), self.assertRaises(PermissionError):
            self.layout.create_execution()
        self.assertFalse((self.layout.executions / (TIMESTAMP + '-1')).exists())

    def test_child_directory_error_does_not_retry_another_execution(self):
        original_mkdir = Path.mkdir

        def fail_logs(path, *args, **kwargs):
            if path.name == 'logs':
                raise FileExistsError(errno.EEXIST, 'logs conflict', str(path))
            return original_mkdir(path, *args, **kwargs)

        with patch.object(Path, 'mkdir', fail_logs), self.assertRaises(FileExistsError):
            self.layout.create_execution()
        self.assertTrue((self.layout.executions / TIMESTAMP).is_dir())
        self.assertFalse((self.layout.executions / (TIMESTAMP + '-1')).exists())


if __name__ == '__main__':
    unittest.main()
