#!/usr/bin/env python3
"""Integration tests using real commits and detached candidate worktrees."""
import contextlib
import fcntl
import io
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import sync_official as sync


class SyncTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.upstream = self.root / 'upstream'
        self.internal = self.root / 'internal'
        for repo in (self.upstream, self.internal):
            repo.mkdir()
            sync.git(repo, 'init', '-q')
            sync.git(repo, 'config', 'user.name', 'Sync Test')
            sync.git(repo, 'config', 'user.email', 'sync@example.invalid')
            sync.git(repo, 'config', 'commit.gpgsign', 'false')
            sync.git(repo, 'config', 'core.autocrlf', 'false')
        self.contents = {'same': 'same', 'replace': 'old', 'delete': 'old',
                         'conflict': 'base', 'local': 'base', 'tool': 'script',
                         'shape': 'file', 'binary': '\x00old'}
        for path, content in self.contents.items():
            self.write(self.upstream / path, content)
            self.write(self.internal / 'llama.cpp' / path, content)
        self.write(self.internal / 'outside', 'preserved')
        self.base = self.commit(self.upstream)
        self.write(self.internal / 'llama.cpp/conflict', 'internal')
        self.write(self.internal / 'llama.cpp/local', 'custom')
        self.write(self.internal / 'llama.cpp/private', 'private')
        self.current = self.commit(self.internal)
        self.write(self.upstream / 'replace', 'new')
        self.write(self.upstream / 'new', 'added')
        self.write(self.upstream / 'conflict', 'official')
        self.write(self.upstream / 'binary', '\x00new')
        (self.upstream / 'tool').chmod(0o755)
        (self.upstream / 'delete').unlink()
        (self.upstream / 'link').symlink_to('missing-target')
        (self.upstream / 'shape').unlink()
        self.write(self.upstream / 'shape/child', 'child')
        self.target = self.commit(self.upstream)
        self.run = self.root / 'run'

    def tearDown(self):
        self.temp.cleanup()

    def write(self, path, content):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def commit(self, repo):
        sync.git(repo, 'add', '-A')
        sync.git(repo, '-c', 'core.hooksPath=/dev/null', 'commit', '-qm', 'fixture')
        return sync.resolve(repo, 'HEAD')

    def invoke(self, *args):
        output, error = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(error):
            result = sync.main(list(args))
        return result, output.getvalue() + error.getvalue()

    def plan(self, run=None, *extra):
        return self.invoke('plan', '--upstream-repo', str(self.upstream),
                           '--internal-repo', str(self.internal), '--base', self.base,
                           '--target', self.target, '--internal-ref', self.current,
                           '--run-dir', str(run or self.run), *extra)

    def apply(self):
        return self.invoke('apply', '--run-dir', str(self.run))

    def read(self, name):
        return json.loads((self.run / name).read_text())

    def test_plan_uses_commits_and_is_reproducible(self):
        self.write(self.upstream / 'replace', 'dirty upstream')
        self.write(self.internal / 'llama.cpp/private', 'dirty internal')
        self.write(self.internal / 'llama.cpp/untracked', 'untracked')
        self.assertEqual(self.plan()[0], 0)
        second = self.root / 'second'
        self.assertEqual(self.plan(second)[0], 0)
        self.assertEqual((self.run / 'plan.json').read_bytes(), (second / 'plan.json').read_bytes())
        self.assertNotIn('untracked', {e['path'] for e in self.read('plan.json')['entries']})
        self.assertEqual(self.apply()[0], 0)
        self.assertEqual((self.run / 'candidate/llama.cpp/replace').read_text(), 'new')
        self.assertEqual((self.internal / 'llama.cpp/private').read_text(), 'dirty internal')

    def test_apply_handles_modes_links_binary_and_explicit_deletion(self):
        self.assertEqual(self.plan()[0], 0)
        result, output = self.apply()
        self.assertEqual(result, 0, output)
        candidate = self.run / 'candidate'
        self.assertFalse((candidate / 'llama.cpp/delete').exists())
        self.assertEqual(os.readlink(candidate / 'llama.cpp/link'), 'missing-target')
        self.assertTrue((candidate / 'llama.cpp/tool').stat().st_mode & 0o111)
        self.assertEqual((candidate / 'llama.cpp/binary').read_bytes(), b'\x00new')
        self.assertEqual((candidate / 'llama.cpp/conflict').read_text(), 'internal')
        self.assertEqual((candidate / 'llama.cpp/shape').read_text(), 'file')
        self.assertEqual((candidate / 'outside').read_text(), 'preserved')
        self.assertEqual(self.read('state.json')['status'], 'mechanical_complete')
        patch_before = (self.run / 'candidate.patch').read_bytes()
        self.assertIn(b'llama.cpp/new', patch_before)
        self.assertIn(b'GIT binary patch', patch_before)
        replay = self.root / 'replay'
        sync.git(self.internal, 'worktree', 'add', '--detach', str(replay), self.current)
        sync.git(replay, 'apply', '--binary', str(self.run / 'candidate.patch'))
        self.assertEqual(sync.disk_tree(replay), sync.disk_tree(candidate))
        self.assertEqual(self.apply()[0], 0)
        self.assertEqual(patch_before, (self.run / 'candidate.patch').read_bytes())
        self.assertEqual(sync.git(self.internal, 'status', '--porcelain'), b'')

    def test_resume_after_write_before_journal(self):
        self.assertEqual(self.plan()[0], 0)
        real_copy = sync.files.atomic_copy
        calls = []
        def interrupt(source, destination):
            real_copy(source, destination)
            calls.append(destination)
            raise OSError('injected interruption after file write')
        with patch.object(sync.files, 'atomic_copy', side_effect=interrupt):
            result, output = self.apply()
        self.assertEqual(result, 2, output)
        self.assertTrue(calls)
        self.assertEqual(self.read('state.json')['status'], 'failed')
        result, output = self.apply()
        self.assertEqual(result, 0, output)
        self.assertEqual(self.read('state.json')['status'], 'mechanical_complete')

    def test_candidate_drift_rejected_before_other_operations(self):
        self.assertEqual(self.plan()[0], 0)
        sync.git(self.internal, 'worktree', 'add', '--detach', str(self.run / 'candidate'), self.current)
        self.write(self.run / 'candidate/llama.cpp/replace', 'unplanned edit')
        result, output = self.apply()
        self.assertEqual(result, 2)
        self.assertIn('content drift', output)
        self.assertFalse((self.run / 'candidate/llama.cpp/new').exists())
        self.assertTrue((self.run / 'candidate/llama.cpp/delete').exists())

    def test_outside_subtree_drift_and_untracked_files_rejected(self):
        self.assertEqual(self.plan()[0], 0)
        self.assertEqual(self.apply()[0], 0)
        for relative in ('outside', 'llama.cpp/untracked'):
            with self.subTest(relative=relative):
                destination = self.run / 'candidate' / relative
                original = destination.read_bytes() if destination.exists() else None
                destination.write_text('unexpected')
                result, output = self.apply()
                self.assertEqual(result, 2)
                self.assertIn('content drift', output)
                if original is None:
                    destination.unlink()
                else:
                    destination.write_bytes(original)

    def test_deletion_list_and_plan_tampering_rejected(self):
        self.assertEqual(self.plan()[0], 0)
        original = (self.run / 'delete.json').read_bytes()
        sync.write_json(self.run / 'delete.json', {'plan_digest': sync.digest(self.read('plan.json')), 'paths': []})
        self.assertIn('deletion list', self.apply()[1])
        self.assertFalse((self.run / 'candidate').exists())
        (self.run / 'delete.json').write_bytes(original)
        plan = self.read('plan.json')
        plan['entries'][0]['action'] = 'delete'
        sync.write_json(self.run / 'plan.json', plan)
        self.assertIn('digest', self.apply()[1])
        self.assertFalse((self.run / 'candidate').exists())

    def test_run_lock_blocks_concurrent_apply(self):
        self.assertEqual(self.plan()[0], 0)
        with (self.run / 'run.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertIn('Another process', self.apply()[1])
        self.assertFalse((self.run / 'candidate').exists())
        self.assertEqual(self.apply()[0], 0)

    def test_ref_and_run_directory_validation(self):
        self.assertEqual(self.plan(self.internal / 'bad-run')[0], 2)
        self.assertFalse((self.internal / 'bad-run').exists())
        self.assertEqual(self.plan(None, '--base', self.target, '--target', self.base)[0], 2)
        self.assertEqual(self.plan(None, '--base', 'missing-ref')[0], 2)
        self.assertFalse(self.run.exists())

    def test_manifest_input_and_no_baseline_advancement(self):
        manifest = self.root / 'baseline.json'
        sync.write_json(manifest, {'schema_version': 1, 'subdir': 'llama.cpp', 'accepted_upstream': self.base})
        original = manifest.read_bytes()
        result, output = self.invoke('plan', '--upstream-repo', str(self.upstream),
                                     '--internal-repo', str(self.internal), '--manifest', str(manifest),
                                     '--target', self.target, '--run-dir', str(self.run))
        self.assertEqual(result, 0, output)
        self.assertEqual(self.apply()[0], 0)
        self.assertEqual(manifest.read_bytes(), original)

    def test_tracked_ignored_files_included_in_review_patch(self):
        self.write(self.upstream / '.gitignore', '*.generated\n')
        self.write(self.upstream / 'kept.generated', 'tracked upstream')
        sync.git(self.upstream, 'add', '-f', 'kept.generated')
        self.target = self.commit(self.upstream)
        self.assertEqual(self.plan()[0], 0)
        result, output = self.apply()
        self.assertEqual(result, 0, output)
        self.assertIn(b'kept.generated', (self.run / 'candidate.patch').read_bytes())

    def test_classification_of_deletions_collisions_and_structure(self):
        a, b, c = ({'mode': '100644', 'oid': char * 40} for char in 'abc')
        plan = sync.build_plan({'removed': a, 'local-delete': a, 'file': a},
                               {'added': b, 'local-delete': b, 'file/child': b},
                               {'added': c, 'removed': c, 'file': a}, {})
        reasons = {e['path']: e['reason'] for e in plan['entries']}
        self.assertEqual(reasons, {'added': 'add_add', 'removed': 'modify_delete',
                                   'local-delete': 'delete_modify', 'file': 'path_structure',
                                   'file/child': 'path_structure'})

    def test_gitlink_rejected_before_run_creation(self):
        sync.git(self.upstream, 'update-index', '--add', '--cacheinfo', f'160000,{self.base},module')
        sync.git(self.upstream, 'commit', '-qm', 'gitlink fixture')
        self.target = sync.resolve(self.upstream, 'HEAD')
        result, output = self.plan()
        self.assertEqual(result, 2)
        self.assertIn('Unsupported Git entry', output)
        self.assertFalse(self.run.exists())

    def test_candidate_branch_or_symlink_drift_rejected(self):
        self.assertEqual(self.plan()[0], 0)
        self.assertEqual(self.apply()[0], 0)
        candidate = self.run / 'candidate'
        sync.git(candidate, 'switch', '-c', 'unexpected-branch')
        self.assertIn('detached HEAD', self.apply()[1])
        sync.git(candidate, 'checkout', '--detach', self.current)
        victim = candidate / 'llama.cpp/private'
        victim.unlink()
        victim.symlink_to(self.internal / 'outside')
        self.assertIn('content drift', self.apply()[1])
        self.assertEqual((self.internal / 'outside').read_text(), 'preserved')

    def test_forged_plan_with_updated_digest_still_rejected(self):
        self.assertEqual(self.plan()[0], 0)
        plan = self.read('plan.json')
        for entry in plan['entries']:
            if entry['path'] == 'conflict':
                entry['action'] = 'replace'
        sync.write_json(self.run / 'plan.json', plan)
        context = self.read('run.json')
        context['plan_digest'] = sync.digest(plan)
        sync.write_json(self.run / 'run.json', context)
        deletion = self.read('delete.json')
        deletion['plan_digest'] = sync.digest(plan)
        sync.write_json(self.run / 'delete.json', deletion)
        self.assertIn('frozen Git objects', self.apply()[1])
        self.assertEqual(self.read('state.json')['status'], 'failed')
        self.assertFalse((self.run / 'candidate').exists())

    def test_upstream_head_movement_does_not_change_frozen_plan(self):
        self.assertEqual(self.plan()[0], 0)
        self.write(self.upstream / 'replace', 'later official commit')
        self.commit(self.upstream)
        result, output = self.apply()
        self.assertEqual(result, 0, output)
        self.assertEqual((self.run / 'candidate/llama.cpp/replace').read_text(), 'new')

    def test_malformed_json_is_reported_without_creating_candidate(self):
        self.assertEqual(self.plan()[0], 0)
        (self.run / 'plan.json').write_text('[]')
        result, output = self.apply()
        self.assertEqual(result, 2)
        self.assertIn('Expected a JSON object', output)
        self.assertFalse((self.run / 'candidate').exists())

    def test_official_file_to_symlink_change(self):
        (self.upstream / 'replace').unlink()
        (self.upstream / 'replace').symlink_to('same')
        self.target = self.commit(self.upstream)
        self.assertEqual(self.plan()[0], 0)
        entry = next(e for e in self.read('plan.json')['entries'] if e['path'] == 'replace')
        self.assertEqual(entry['official_change'], 'type_changed')
        result, output = self.apply()
        self.assertEqual(result, 0, output)
        self.assertEqual(os.readlink(self.run / 'candidate/llama.cpp/replace'), 'same')

    def configure_trial(self, base, local, official):
        sync.git(self.upstream, 'checkout', '--detach', self.base)
        self.write(self.upstream / 'merge.txt', base)
        self.base = self.commit(self.upstream)
        self.write(self.internal / 'llama.cpp/merge.txt', local)
        self.current = self.commit(self.internal)
        self.write(self.upstream / 'merge.txt', official)
        self.target = self.commit(self.upstream)
        self.assertEqual(self.plan()[0], 0)

    def trial(self, *extra):
        return self.invoke('trial', '--run-dir', str(self.run), *extra)

    def trial_result(self):
        report = self.read('trial/result.json')
        return next(item for item in report['results'] if item['path'] == 'merge.txt')

    def test_trial_merges_separated_edits_without_mutating_plan_or_candidate(self):
        base = 'one\ntwo\nthree\nfour\nfive\nsix\nseven\n'
        self.configure_trial(base, base.replace('one', 'local'), base.replace('seven', 'official'))
        self.assertEqual(self.apply()[0], 0)
        candidate = sync.disk_tree(self.run / 'candidate')
        artifacts = {name: (self.run / name).read_bytes()
                     for name in ('plan.json', 'delete.json', 'state.json', 'candidate.patch')}
        result, output = self.trial()
        self.assertEqual(result, 0, output)
        item = self.trial_result()
        self.assertEqual(item['status'], 'text_clean')
        merged = self.run / 'trial' / item['directory'] / 'merged'
        self.assertEqual(merged.read_text(), base.replace('one', 'local').replace('seven', 'official'))
        self.assertTrue(item['review_required'])
        self.assertEqual(candidate, sync.disk_tree(self.run / 'candidate'))
        for name, value in artifacts.items():
            self.assertEqual((self.run / name).read_bytes(), value)
        self.assertEqual(self.trial()[0], 2)
        self.assertEqual(self.trial('--output-name', 'trial-again')[0], 0)

    def test_trial_conflict_has_diff3_ranges_and_upstream_history(self):
        self.configure_trial('base\n', 'local\n', 'official\n')
        result, output = self.trial()
        self.assertEqual(result, 0, output)
        item = self.trial_result()
        self.assertEqual(item['status'], 'text_conflict')
        directory = self.run / 'trial' / item['directory']
        lines = (directory / 'conflicted').read_text().splitlines()
        block = item['conflicts'][0]
        self.assertTrue(lines[block['start'] - 1].endswith('INTERNAL'))
        self.assertTrue(lines[block['base'] - 1].endswith('BASE'))
        self.assertTrue(lines[block['end'] - 1].endswith('OFFICIAL'))
        self.assertIn(self.target, (directory / 'upstream-commits.txt').read_text())
        self.assertFalse((self.run / 'candidate').exists())

    def test_trial_binary_and_existing_markers_are_not_merged(self):
        for index, (base, local, official, status) in enumerate((
            ('\0base', '\0local', '\0official', 'non_text'),
            ('base\n', '<<<<<<< stale\nlocal\n', 'official\n', 'existing_markers'),
        )):
            with self.subTest(status=status):
                self.run = self.root / f'case-{index}'
                self.configure_trial(base, local, official)
                self.assertEqual(self.trial()[0], 0)
                self.assertEqual(self.trial_result()['status'], status)

    def test_trial_structural_conflicts_remain_explicit(self):
        self.assertEqual(self.plan()[0], 0)
        self.assertEqual(self.trial()[0], 0)
        results = {item['path']: item for item in self.read('trial/result.json')['results']}
        self.assertEqual(results['shape']['status'], 'structural_conflict')
        self.assertEqual(results['shape/child']['status'], 'structural_conflict')

    def test_trial_tool_failure_is_not_a_merge_conflict(self):
        self.configure_trial('base\n', 'local\n', 'official\n')
        original = subprocess.run
        def fail_merge(command, *args, **kwargs):
            if 'merge-file' in command:
                return subprocess.CompletedProcess(command, 255, b'', b'injected failure')
            return original(command, *args, **kwargs)
        with patch.object(subprocess, 'run', side_effect=fail_merge):
            result, output = self.trial()
        self.assertEqual(result, 2, output)
        self.assertEqual(self.trial_result()['status'], 'tool_error')
        self.assertEqual(self.read('trial/result.json')['status'], 'failed')
        self.assertEqual(self.read('state.json')['status'], 'planned')

    def test_trial_rejects_tampering_and_output_path_escape(self):
        self.assertEqual(self.plan()[0], 0)
        self.assertEqual(self.trial('--output-name', '../outside')[0], 2)
        plan = self.read('plan.json')
        plan['policy'] = 'edited'
        sync.write_json(self.run / 'plan.json', plan)
        self.assertEqual(self.trial()[0], 2)
        self.assertFalse((self.run / 'trial').exists())

    def test_trial_timeout_and_inconsistent_exit_are_errors(self):
        self.configure_trial('base\n', 'local\n', 'official\n')
        original = subprocess.run
        for index, timeout in enumerate((False, True)):
            def broken_merge(command, *args, **kwargs):
                if 'merge-file' in command:
                    if timeout:
                        raise subprocess.TimeoutExpired(command, 60)
                    return subprocess.CompletedProcess(command, 1, b'no conflict markers', b'')
                return original(command, *args, **kwargs)
            name = f'failure-{index}'
            with patch.object(subprocess, 'run', side_effect=broken_merge):
                result, output = self.trial('--output-name', name)
            self.assertEqual(result, 2, output)
            report = self.read(f'{name}/result.json')
            self.assertEqual(report['counts'], {'tool_error': 1})

    def test_trial_crlf_markers_and_non_utf8_are_not_clean_results(self):
        import sync_official_trial as trial
        self.assertIsNone(trial.text_content(b'\xff\xfe'))
        self.configure_trial('base\r\n', '<<<<<<<\r\nlocal\r\n', 'official\r\n')
        result, output = self.trial()
        self.assertEqual(result, 0, output)
        self.assertEqual(self.trial_result()['status'], 'existing_markers')

    def resolutions(self):
        return self.invoke('resolutions', '--run-dir', str(self.run))

    def resolve_path(self, path, action, *extra):
        return self.invoke('resolve', '--run-dir', str(self.run), '--path', path,
                           '--action', action, '--reason', 'Reviewed fixture intent', *extra)

    def assemble(self):
        return self.invoke('assemble', '--run-dir', str(self.run))

    def keep_pending(self):
        decisions = self.read('resolutions/decisions.json')
        for entry in decisions['entries']:
            if entry['action'] == 'pending':
                result, output = self.resolve_path(entry['path'], 'keep')
                self.assertEqual(result, 0, output)

    def test_assemble_clean_merge_and_patch_replay(self):
        base = 'one\ntwo\nthree\nfour\nfive\nsix\nseven\n'
        self.configure_trial(base, base.replace('one', 'local'), base.replace('seven', 'official'))
        self.assertEqual(self.trial()[0], 0)
        self.assertEqual(self.resolutions()[0], 0)
        self.keep_pending()
        result, output = self.assemble()
        self.assertEqual(result, 0, output)
        bundle = self.run / 'resolutions'
        expected = base.replace('one', 'local').replace('seven', 'official')
        self.assertEqual((bundle / 'candidate/llama.cpp/merge.txt').read_text(), expected)
        self.assertEqual(self.read('resolutions/state.json')['status'], 'candidate_complete_unvalidated')
        replay = self.root / 'assembled-replay'
        sync.git(self.internal, 'worktree', 'add', '--detach', str(replay), self.current)
        sync.git(replay, 'apply', '--binary', str(bundle / 'candidate.patch'))
        self.assertEqual(sync.disk_tree(replay), sync.disk_tree(bundle / 'candidate'))
        self.assertEqual(self.assemble()[0], 0)
        self.assertEqual(self.read('state.json')['status'], 'planned')

    def test_record_manual_resolution_and_freeze(self):
        self.configure_trial('base\n', 'local\n', 'official\n')
        self.assertEqual(self.trial()[0], 0)
        self.assertEqual(self.resolutions()[0], 0)
        self.assertEqual(self.assemble()[0], 2)
        self.assertFalse((self.run / 'resolutions/candidate').exists())
        source = self.root / 'resolved'
        source.write_text('combined intent\n')
        self.assertEqual(self.resolve_path('merge.txt', 'file', '--source', str(source))[0], 0)
        self.keep_pending()
        self.assertEqual(self.assemble()[0], 0)
        self.assertEqual((self.run / 'resolutions/candidate/llama.cpp/merge.txt').read_text(), 'combined intent\n')
        self.assertIn('frozen', self.resolve_path('merge.txt', 'keep')[1])

    def test_resolution_delete_is_explicit_and_in_patch(self):
        self.configure_trial('base\n', 'local\n', 'official\n')
        self.assertEqual(self.trial()[0], 0)
        self.assertEqual(self.resolutions()[0], 0)
        self.assertEqual(self.resolve_path('merge.txt', 'delete')[0], 0)
        self.keep_pending()
        self.assertEqual(self.assemble()[0], 0)
        self.assertFalse((self.run / 'resolutions/candidate/llama.cpp/merge.txt').exists())
        self.assertIn('llama.cpp/merge.txt', self.read('resolutions/execution.json')['delete_paths'])

    def test_resolution_hash_and_markers_prevent_candidate_creation(self):
        self.configure_trial('base\n', 'local\n', 'official\n')
        self.assertEqual(self.trial()[0], 0)
        self.assertEqual(self.resolutions()[0], 0)
        source = self.root / 'resolved'
        source.write_text('<<<<<<< unresolved\n')
        self.assertIn('conflict markers', self.resolve_path('merge.txt', 'file', '--source', str(source))[1])
        source.write_text('valid resolution\n')
        self.assertEqual(self.resolve_path('merge.txt', 'file', '--source', str(source))[0], 0)
        self.keep_pending()
        entry = next(e for e in self.read('resolutions/decisions.json')['entries'] if e['path'] == 'merge.txt')
        (self.run / 'resolutions' / entry['source']).write_text('tampered')
        self.assertIn('hash mismatch', self.assemble()[1])
        self.assertFalse((self.run / 'resolutions/candidate').exists())

    def test_assembly_recovers_after_copy_and_rejects_decision_drift(self):
        self.configure_trial('base\n', 'local\n', 'official\n')
        self.assertEqual(self.trial()[0], 0)
        self.assertEqual(self.resolutions()[0], 0)
        source = self.root / 'resolved'
        source.write_text('resolved\n')
        self.assertEqual(self.resolve_path('merge.txt', 'file', '--source', str(source))[0], 0)
        self.keep_pending()
        real_copy = sync.files.atomic_copy
        def fail(source, destination):
            real_copy(source, destination)
            raise OSError('interrupted assembly')
        with patch.object(sync.files, 'atomic_copy', side_effect=fail):
            self.assertEqual(self.assemble()[0], 2)
        self.assertEqual(self.assemble()[0], 0)
        decisions = self.read('resolutions/decisions.json')
        decisions['entries'][0]['reason'] = 'changed after freeze'
        sync.write_json(self.run / 'resolutions/decisions.json', decisions)
        self.assertIn('Frozen execution', self.assemble()[1])

    def test_trial_artifact_tamper_rejected_on_import(self):
        base = 'one\ntwo\nthree\nfour\nfive\nsix\nseven\n'
        self.configure_trial(base, base.replace('one', 'local'), base.replace('seven', 'official'))
        self.assertEqual(self.trial()[0], 0)
        item = self.trial_result()
        (self.run / 'trial' / item['directory'] / 'merged').write_text('tampered')
        self.assertIn('hash mismatch', self.resolutions()[1])

    def test_resolution_rejects_unplanned_paths_and_missing_rationale(self):
        self.assertEqual(self.plan()[0], 0)
        self.assertEqual(self.trial()[0], 0)
        self.assertEqual(self.resolutions()[0], 0)
        self.assertEqual(self.resolve_path('private', 'delete')[0], 2)
        result, output = self.invoke('resolve', '--run-dir', str(self.run), '--path', 'conflict',
                                     '--action', 'keep', '--reason', ' ')
        self.assertEqual(result, 2)
        self.assertIn('rationale', output)

    def test_resolution_restores_internally_deleted_upstream_file(self):
        (self.internal / 'llama.cpp/conflict').unlink()
        self.current = self.commit(self.internal)
        self.assertEqual(self.plan()[0], 0)
        self.assertEqual(self.trial()[0], 0)
        self.assertEqual(self.resolutions()[0], 0)
        self.assertEqual(self.resolve_path('conflict', 'file', '--source', str(self.upstream / 'conflict'))[0], 0)
        self.keep_pending()
        result, output = self.assemble()
        self.assertEqual(result, 0, output)
        self.assertEqual((self.run / 'resolutions/candidate/llama.cpp/conflict').read_text(), 'official')

    def test_resolution_structure_collision_rejected_before_assembly(self):
        self.assertEqual(self.plan()[0], 0)
        self.assertEqual(self.trial()[0], 0)
        self.assertEqual(self.resolutions()[0], 0)
        self.assertEqual(self.resolve_path('shape/child', 'file', '--source', str(self.upstream / 'shape/child'))[0], 0)
        self.keep_pending()
        self.assertIn('collision', self.assemble()[1])
        self.assertFalse((self.run / 'resolutions/candidate').exists())

    def ready_decisions(self):
        self.assertEqual(self.plan()[0], 0)
        self.assertEqual(self.trial()[0], 0)
        self.assertEqual(self.resolutions()[0], 0)
        self.keep_pending()

    def adapt_path(self, path, action, *extra):
        return self.invoke('adapt', '--run-dir', str(self.run), '--path', path,
                           '--action', action, '--reason', 'Explicit dependent adaptation', *extra)

    def validate(self, checks, *, inputs=None, name='validation', bundle='resolutions'):
        config = self.root / 'checks.json'
        sync.write_json(config, {'schema_version': 1, 'checks': checks, 'inputs': inputs or []})
        return self.invoke('validate', '--run-dir', str(self.run), '--bundle', bundle,
                           '--config', str(config), '--output-name', name)

    def test_adapt_new_modified_deleted_files_and_restore_internal_version(self):
        self.ready_decisions()
        source = self.root / 'adapted'
        source.write_text('dependent helper\n')
        self.assertEqual(self.adapt_path('reex/helper.cpp', 'file', '--source', str(source))[0], 0)
        self.assertEqual(self.adapt_path('same', 'file', '--source', str(source))[0], 0)
        self.assertEqual(self.adapt_path('private', 'delete')[0], 0)
        source.write_text('old')
        self.assertEqual(self.adapt_path('replace', 'file', '--source', str(source))[0], 0)
        decisions = self.read('resolutions/decisions.json')
        entry = next(e for e in decisions['adaptations'] if e['path'] == 'replace')
        planned = next(e for e in self.read('plan.json')['entries'] if e['path'] == 'replace')
        self.assertEqual(entry['before'], planned['official'])
        result, output = self.assemble()
        self.assertEqual(result, 0, output)
        candidate = self.run / 'resolutions/candidate/llama.cpp'
        self.assertEqual((candidate / 'replace').read_text(), 'old')
        self.assertEqual((candidate / 'reex/helper.cpp').read_text(), 'dependent helper\n')
        self.assertFalse((candidate / 'private').exists())
        self.assertEqual(self.adapt_path('same', 'delete')[0], 2)

    def test_adapt_drop_restores_plan_and_rejects_scope_or_preimage_changes(self):
        self.ready_decisions()
        self.assertEqual(self.adapt_path('../outside', 'delete')[0], 2)
        self.assertEqual(self.adapt_path('conflict', 'delete')[0], 2)
        self.assertEqual(self.adapt_path('private', 'delete')[0], 0)
        self.assertEqual(self.adapt_path('private', 'drop')[0], 0)
        self.assertEqual(self.read('resolutions/decisions.json')['adaptations'], [])
        self.assertEqual(self.adapt_path('private', 'delete')[0], 0)
        decisions = self.read('resolutions/decisions.json')
        decisions['adaptations'][0]['before'] = None
        sync.write_json(self.run / 'resolutions/decisions.json', decisions)
        self.assertIn('preimage', self.assemble()[1])
        self.assertFalse((self.run / 'resolutions/candidate').exists())

    def test_revise_copies_sources_without_execution_or_validation(self):
        self.ready_decisions()
        source = self.root / 'adapted'
        source.write_text('revision helper')
        self.assertEqual(self.adapt_path('same', 'file', '--source', str(source))[0], 0)
        self.assertEqual(self.assemble()[0], 0)
        self.assertEqual(self.validate([{'id': 'ok', 'argv': [sys.executable, '-c', 'print("ok")']}])[0], 0)
        old = (self.run / 'resolutions/decisions.json').read_bytes()
        result, output = self.invoke('revise', '--run-dir', str(self.run), '--new-bundle', 'v2', '--reason', 'Repair regression')
        self.assertEqual(result, 0, output)
        revision = self.read('v2/decisions.json')
        self.assertEqual(revision['parent']['decisions_digest'], sync.digest(self.read('resolutions/decisions.json')))
        for name in ('execution.json', 'candidate', 'validation'):
            self.assertFalse((self.run / 'v2' / name).exists())
        source.write_text('revised helper')
        self.assertEqual(self.adapt_path('same', 'file', '--source', str(source), '--bundle', 'v2')[0], 0)
        result, output = self.invoke('assemble', '--run-dir', str(self.run), '--bundle', 'v2')
        self.assertEqual(result, 0, output)
        self.assertEqual((self.run / 'v2/candidate/llama.cpp/same').read_text(), 'revised helper')
        self.assertEqual((self.run / 'resolutions/candidate/llama.cpp/same').read_text(), 'revision helper')
        self.assertEqual((self.run / 'resolutions/decisions.json').read_bytes(), old)

    def test_validation_pass_logs_and_binding(self):
        self.ready_decisions()
        self.assertEqual(self.assemble()[0], 0)
        code = 'from pathlib import Path; import sys; print({"ok": True}); assert Path(sys.argv[1]).read_text() == "new"'
        result, output = self.validate([{'id': 'content', 'argv': [sys.executable, '-c', code, '{subtree}/replace']}])
        self.assertEqual(result, 0, output)
        report = self.read('resolutions/validation/result.json')
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(report['candidate_tree_digest'], self.read('resolutions/execution.json')['expected_tree_digest'])
        self.assertIn('True', (self.run / 'resolutions/validation/content.stdout.log').read_text())
        self.assertEqual(self.read('resolutions/state.json')['status'], 'candidate_complete_unvalidated')

    def test_validation_fail_skip_timeout_and_missing_executable(self):
        self.ready_decisions()
        self.assertEqual(self.assemble()[0], 0)
        checks = [
            {'id': 'fail', 'argv': [sys.executable, '-c', 'raise SystemExit(7)']},
            {'id': 'missing', 'argv': [sys.executable, '-c', 'raise SystemExit(99)'], 'requires': ['not-here']},
            {'id': 'skip', 'skip_reason': 'No GPU fixture'},
            {'id': 'timeout', 'argv': [sys.executable, '-c', 'import time; time.sleep(10)'], 'timeout_seconds': 0.1},
            {'id': 'unavailable', 'argv': ['/no/such/executable']},
        ]
        self.assertEqual(self.validate(checks)[0], 2)
        report = self.read('resolutions/validation/result.json')
        self.assertEqual([r['status'] for r in report['results']], ['failed', 'skipped', 'skipped', 'timeout', 'error'])
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(self.validate([{'id': 'gpu', 'skip_reason': 'GPU unavailable'}], name='skip-only')[0], 2)
        self.assertEqual(self.read('resolutions/skip-only/result.json')['status'], 'incomplete')

    def test_validation_detects_source_mutation_and_stops_later_checks(self):
        self.ready_decisions()
        self.assertEqual(self.assemble()[0], 0)
        checks = [
            {'id': 'mutate', 'argv': [sys.executable, '-c', 'from pathlib import Path; import sys; Path(sys.argv[1]).write_text("changed")', '{subtree}/same']},
            {'id': 'later', 'argv': [sys.executable, '-c', 'print("should not run")']},
        ]
        self.assertIn('content drift', self.validate(checks)[1])
        report = self.read('resolutions/validation/result.json')
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(len(report['results']), 1)
        self.assertEqual(self.validate([checks[1]], name='retry')[0], 2)
        self.assertFalse((self.run / 'resolutions/retry').exists())

    def test_validation_pinned_input_change_fails(self):
        self.ready_decisions()
        self.assertEqual(self.assemble()[0], 0)
        resource = self.root / 'dataset'
        resource.write_text('original')
        checksum = sync.files.sha256(resource)
        checks = [{'id': 'mutate-input', 'argv': [sys.executable, '-c', 'from pathlib import Path; import sys; Path(sys.argv[1]).write_text("changed")', str(resource)]}]
        self.assertEqual(self.validate(checks, inputs=[{'path': str(resource), 'sha256': checksum}])[0], 2)
        self.assertIn('Pinned validation input changed', self.read('resolutions/validation/result.json')['error'])

    def test_validation_rejects_empty_or_optional_only_profiles(self):
        self.ready_decisions()
        self.assertEqual(self.assemble()[0], 0)
        self.assertEqual(self.validate([])[0], 2)
        self.assertEqual(self.validate([{'id': 'optional', 'required': False, 'skip_reason': 'not run'}])[0], 2)
        self.assertFalse((self.run / 'resolutions/validation').exists())


if __name__ == '__main__':
    unittest.main()
