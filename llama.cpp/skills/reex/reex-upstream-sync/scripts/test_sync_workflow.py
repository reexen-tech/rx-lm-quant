"""Lifecycle integration with real Git and a small deterministic fake model toolchain."""
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import sync_official as sync
import sync_official_lifecycle as lifecycle
import sync_official_regression as regression
import sync_official_validation as validation
import test_sync_official as fixtures


class WorkflowTests(unittest.TestCase):
    # Reuse the real Git fixture without rerunning the other module's test cases.
    setUp = fixtures.SyncTests.setUp
    tearDown = fixtures.SyncTests.tearDown
    write = fixtures.SyncTests.write
    commit = fixtures.SyncTests.commit
    invoke = fixtures.SyncTests.invoke
    plan = fixtures.SyncTests.plan
    trial = fixtures.SyncTests.trial
    resolutions = fixtures.SyncTests.resolutions
    resolve_path = fixtures.SyncTests.resolve_path
    read = fixtures.SyncTests.read
    keep_pending = fixtures.SyncTests.keep_pending
    ready_decisions = fixtures.SyncTests.ready_decisions
    assemble = fixtures.SyncTests.assemble
    validate = fixtures.SyncTests.validate

    def ready(self):
        sync.git(self.internal, 'switch', '-c', 'auto-upstream-sync')
        docs = self.internal / 'llama.cpp/docs/reex'
        self.write(docs / 'OUR_CHANGES.md', 'Current custom behavior\n')
        self.write(docs / 'official-merge-log/README.md', 'Log index\n')
        sync.write_json(docs / 'official-merge-log/official-baseline.json',
                        {'schema_version': 1, 'accepted_upstream': self.base, 'subdir': 'llama.cpp'})
        self.current = self.commit(self.internal)
        self.ready_decisions()
        self.assertEqual(self.assemble()[0], 0)

    def call(self, name, *extra):
        return self.invoke(name, '--run-dir', str(self.run), *extra)

    def passed(self):
        self.ready()
        self.assertEqual(self.validate([{'id': 'ok', 'argv': [sys.executable, '-c', 'print("ok")']}])[0], 0)
        self.assertEqual(self.call('accept', '--reason', 'Fixture checks reviewed')[0], 0)

    def test_dependencies_block_stale_outputs_and_continue_independent(self):
        self.ready()
        checks = [
            {'id': 'build', 'argv': [sys.executable, '-c', 'from pathlib import Path; Path("old-bin").touch(); raise SystemExit(1)']},
            {'id': 'infer', 'argv': [sys.executable, '-c', 'raise RuntimeError("must not run")'],
             'requires': ['{output}/old-bin'], 'depends_on': ['build']},
            {'id': 'independent', 'argv': [sys.executable, '-c', 'print("done")']}]
        self.assertEqual(self.validate(checks)[0], 2)
        results = self.read('resolutions/validation/result.json')['results']
        self.assertEqual([x['status'] for x in results], ['failed', 'blocked', 'passed'])
        self.assertNotIn('argv', results[1])
        checks[0]['depends_on'] = ['infer']
        self.assertEqual(self.validate(checks, name='cycle')[0], 2)
        self.assertFalse((self.run / 'resolutions/cycle').exists())

    def test_delivery_exact_idempotent_and_stale_log_rejected(self):
        self.passed()
        result, output = self.call('deliver')
        self.assertEqual(result, 0, output)
        expected = sync.disk_tree(self.run / 'resolutions/candidate')
        self.assertEqual(lifecycle.index_tree(self.internal), expected)
        self.assertEqual(self.call('deliver')[0], 0)
        self.commit(self.internal)
        self.assertEqual(self.call('deliver')[0], 0)
        log = self.run / 'resolutions/validation/ok.stdout.log'
        log.write_text('changed')
        self.assertEqual(self.call('deliver')[0], 2)

    def test_dirty_repo_and_forged_patch_never_applied(self):
        self.passed()
        self.write(self.internal / 'outside', 'valuable work')
        self.assertEqual(self.call('deliver')[0], 2)
        self.assertEqual((self.internal / 'outside').read_text(), 'valuable work')
        self.write(self.internal / 'outside', 'preserved')
        patch_file = self.run / 'resolutions/candidate.patch'
        patch_file.write_text('')
        self.assertEqual(self.call('deliver')[0], 2)
        self.assertEqual(sync.git(self.internal, 'status', '--porcelain'), b'')

    def test_prepared_receipt_recovers_without_reapplying(self):
        self.passed()
        with patch.object(lifecycle, 'check_working', side_effect=ValueError('simulated interruption')):
            self.assertEqual(self.call('deliver')[0], 2)
        self.assertEqual(self.read('resolutions/validation/delivery.json')['status'], 'prepared')
        self.assertEqual(self.call('deliver')[0], 0)
        self.assertEqual(self.read('resolutions/validation/delivery.json')['status'], 'delivered')

    def failing_metrics(self, fail_build=False):
        self.ready()
        for name, text in [('before', 'Final estimate: PPL = 10 +/- 0.1'),
                           ('after', 'Final estimate: PPL = 10.01 +/- 0.1'), ('kl', 'Mean KLD: 0.003 +/- 0.001')]:
            self.write(self.root / name, text)
        argv = [sys.executable, str(Path(regression.__file__).with_name('compare_sync_metrics.py')),
                '--before-ppl', str(self.root / 'before'), '--after-ppl', str(self.root / 'after'),
                '--after-kl', str(self.root / 'kl'), '--output-dir', '{output}/metrics-original']
        checks = [{'id': 'metrics-original', 'argv': argv, 'artifacts': ['{output}/metrics-original/result.json']}]
        if fail_build:
            checks.append({'id': 'build', 'argv': [sys.executable, '-c', 'raise SystemExit(1)']})
        self.assertEqual(self.validate(checks)[0], 2)
        state = self.read('resolutions/validation/result.json')
        binding = {key: state[key] for key in ('candidate_tree_digest', 'config_digest', 'plan_digest',
                                             'decisions_digest', 'execution_digest')}
        binding['result_sha256'] = sync.files.sha256(self.run / 'resolutions/validation/result.json')
        evidence = self.root / 'analysis.md'
        evidence.write_text('Fixture oracle establishes intended correction')
        exception = {'schema_version': 1, 'binding': binding,
                     'authorization': 'User explicitly approved fixture KL on this exact candidate',
                     'rationale': 'An intended correctness fix changes results',
                     'evidence': [regression.pinned(evidence)],
                     'waive': [{'check': 'metrics-original', 'metric': 'kl'}]}
        path = self.root / 'exception.json'
        sync.write_json(path, exception)
        return path

    def test_exception_preserves_failure_and_invalidates_on_evidence_drift(self):
        exception = self.failing_metrics()
        self.assertEqual(self.call('accept', '--reason', 'reviewed')[0], 2)
        code, text = self.call('accept', '--reason', 'reviewed', '--exception', str(exception))
        self.assertEqual(code, 0, text)
        self.assertEqual(self.read('resolutions/validation/result.json')['status'], 'failed')
        self.assertEqual(self.read('resolutions/validation/acceptance.json')['status'], 'accepted_with_exception')
        (self.root / 'analysis.md').write_text('changed')
        self.assertEqual(self.call('deliver')[0], 2)

    def test_exception_cannot_waive_build_failure(self):
        exception = self.failing_metrics(fail_build=True)
        self.assertEqual(self.call('accept', '--reason', 'reviewed', '--exception', str(exception))[0], 2)
        self.assertFalse((self.run / 'resolutions/validation/acceptance.json').exists())

    def docs(self):
        prefix = 'llama.cpp/docs/reex/'
        log = prefix + 'official-merge-log/sync.md'
        self.write(self.internal / log, 'Completed sync and metric table\n')
        review = {'review': 'All behavior, logs, metrics and index reviewed; source unchanged',
                  'documents': {'our_changes': prefix + 'OUR_CHANGES.md', 'merge_log': log, 'metrics': log,
                                'index': prefix + 'official-merge-log/README.md'}, 'reviewed_changes': [log]}
        path = self.root / 'documents.json'
        sync.write_json(path, review)
        return path

    def test_finalization_updates_baseline_and_live_commit_status(self):
        self.passed()
        self.assertEqual(self.call('deliver')[0], 0)
        docs = self.docs()
        code, text = self.call('finalize', '--documents', str(docs))
        self.assertEqual(code, 0, text)
        manifest = sync.read_json(self.internal / 'llama.cpp/docs/reex/official-merge-log/official-baseline.json')
        self.assertEqual(manifest['accepted_upstream'], self.target)
        final = self.read('resolutions/validation/finalization.json')
        self.assertTrue(final['runtime_source_unchanged'])
        self.assertEqual(self.call('finalize', '--documents', str(docs))[0], 0)
        self.write(self.internal / 'llama.cpp/docs/reex/official-merge-log/sync.md', 'Completed sync with reviewed details\n')
        self.assertEqual(self.call('finalize', '--documents', str(docs))[0], 0)
        self.assertTrue((self.run / 'resolutions/validation' / ('finalization-' + final['git_tree'] + '.json')).exists())
        self.assertNotEqual(self.read('resolutions/validation/finalization.json')['git_tree'], final['git_tree'])
        code, text = self.call('status')
        self.assertEqual(code, 0)
        self.assertFalse(json.loads(text)['final_tree_committed'])
        head = self.commit(self.internal)
        info = json.loads(self.call('status')[1])
        self.assertEqual(info['observed_head'], head)
        self.assertEqual(info['frozen_internal'], self.current)
        self.assertTrue(info['final_tree_committed'])
        self.assertEqual(info['git_status'], '')
        self.assertEqual(self.call('deliver')[0], 0)

    def test_finalization_rejects_source_change_before_mutation(self):
        self.passed()
        self.assertEqual(self.call('deliver')[0], 0)
        docs = self.docs()
        self.write(self.internal / 'llama.cpp/replace', 'new untested code')
        self.assertEqual(self.call('finalize', '--documents', str(docs))[0], 2)
        manifest = sync.read_json(self.internal / 'llama.cpp/docs/reex/official-merge-log/official-baseline.json')
        self.assertEqual(manifest['accepted_upstream'], self.base)

    def test_finalization_accepts_reviewed_skill_docs_at_new_and_legacy_locations(self):
        self.passed()
        self.assertEqual(self.call('deliver')[0], 0)
        docs = self.docs()
        review = sync.read_json(docs)
        paths = ['llama.cpp/skills/reex/reex-upstream-sync/SKILL.md',
                 'llama.cpp/scripts/reex/skills/reex-upstream-sync/references/workflow.md']
        for path in paths:
            self.write(self.internal / path, 'Reviewed synchronization workflow\n')
        review['reviewed_changes'].extend(paths)
        sync.write_json(docs, review)
        code, text = self.call('finalize', '--documents', str(docs))
        self.assertEqual(code, 0, text)
        final = self.read('resolutions/validation/finalization.json')
        self.assertTrue(final['runtime_source_unchanged'])
        for path in paths:
            self.assertIn(path, final['documentation_diff'])
            self.assertEqual(lifecycle.index_tree(self.internal)[path], sync.fingerprint(self.internal / path))
        manifest = sync.read_json(self.internal / 'llama.cpp/docs/reex/official-merge-log/official-baseline.json')
        self.assertEqual(manifest['accepted_upstream'], self.target)

    def test_finalization_rejects_skill_code_and_config_without_advancing_baseline(self):
        self.passed()
        self.assertEqual(self.call('deliver')[0], 0)
        docs = self.docs()
        review = sync.read_json(docs)
        manifest_path = self.internal / 'llama.cpp/docs/reex/official-merge-log/official-baseline.json'
        manifest_before = manifest_path.read_bytes()
        index_before = lifecycle.index_tree(self.internal)
        for name in ('scripts/sync_official.py', 'agents/openai.yaml', 'config.json'):
            with self.subTest(name=name):
                path = 'llama.cpp/skills/reex/reex-upstream-sync/' + name
                self.write(self.internal / path, 'Changed runtime or configuration\n')
                sync.write_json(docs, dict(review, reviewed_changes=review['reviewed_changes'] + [path]))
                code, text = self.call('finalize', '--documents', str(docs))
                self.assertEqual(code, 2, text)
                self.assertEqual(manifest_path.read_bytes(), manifest_before)
                self.assertEqual(lifecycle.index_tree(self.internal), index_before)
                self.assertFalse((self.run / 'resolutions/validation/finalization.json').exists())
                (self.internal / path).unlink()

    def fake_toolchain(self):
        # Minimal deterministic llama-shaped programs exercise orchestration, not model quality.
        binary = self.root / 'fake-bin'
        binary.mkdir()
        program = '''#!/usr/bin/env python3
from pathlib import Path
import struct,sys
args=sys.argv[1:]
name=Path(sys.argv[0]).name
if name=='llama-quantize':
    Path(args[2]).write_text('quantized')
elif name=='llama-cli':
    print('Paris')
else:
    def get(flag): return args[args.index(flag)+1]
    ctx,chunks=int(get('-c')),int(get('--chunks'))
    if '--kl-divergence' in args:
        reference=Path(get('--kl-divergence-base'))
        tag='q8' if 'Q8_0_64' in get('-m') else 'original'
        assert reference.name=='reference-'+tag+'.bin'
        print('Mean KLD: 0.0002 +/- 0.00001',file=sys.stderr)
    else:
        print('perplexity: calculating perplexity over %d chunks'%chunks,file=sys.stderr)
        print('Final estimate: PPL = 10 +/- 0.1',file=sys.stderr)
        if '--save-all-logits' in args:
            vocab=32
            size=chunks*ctx*4+chunks*(ctx//2-1)*(vocab+4)*2
            Path(get('--save-all-logits')).write_bytes(b'_logits_'+struct.pack('<iii',ctx,vocab,chunks)+bytes(size))
'''
        fake = '''#!/usr/bin/env python3
from pathlib import Path
import sys
args=sys.argv[1:]
if '--build' in args:
    directory=Path(args[1])/'bin'; directory.mkdir()
    for name in ('llama-cli','llama-perplexity','llama-quantize'):
        path=directory/name; path.write_text(PROGRAM); path.chmod(0o755)
else:
    directory=Path(args[args.index('-B')+1]); directory.mkdir()
    (directory/'CMakeCache.txt').write_text('GGML_USE_REEX_Q64:BOOL=ON\\n')
'''.replace('PROGRAM', repr(program))
        self.write(binary / 'cmake', fake)
        (binary / 'cmake').chmod(0o755)
        self.write(self.internal / 'llama.cpp/gguf-py/gguf/__init__.py', '''
from types import SimpleNamespace
class GGUFReader:
    def __init__(self, path):
        self.fields={'general.architecture':SimpleNamespace(contents=lambda:'fixture'), 'tokenizer.ggml.tokens':SimpleNamespace(contents=lambda:['token']*32)}
        self.tensors=[SimpleNamespace(tensor_type=SimpleNamespace(name='Q8_0_64' if 'Q8_0_64' in path else 'BF16'))]
''')
        self.current = self.commit(self.internal)
        self.write(self.root / 'model.gguf', 'fake original')
        self.write(self.root / 'data.txt', 'fake data')
        config = {'schema_version': 1, 'model': regression.pinned(self.root / 'model.gguf'),
                  'dataset': regression.pinned(self.root / 'data.txt'), 'context': 8, 'chunks': 2,
                  'vocab_size': 32, 'batch': 8, 'ubatch': 8, 'threads': 1, 'ngl': 0, 'seed': 42, 'parallel': 1,
                  'cmake_flags': ['-DGGML_USE_REEX_Q64=ON'], 'executor': {'kind': 'host'},
                  'environment_probe': [sys.executable, '-c', 'print("fixture CPU/toolchain v1")'],
                  'env': {'PATH': str(binary) + ':' + os.environ['PATH']}}
        path = self.root / 'regression.json'
        sync.write_json(path, config)
        return path

    def test_shared_baseline_candidate_end_to_end_and_input_drift(self):
        config = self.fake_toolchain()
        baseline = self.root / 'baseline'
        code, text = self.invoke('baseline', '--internal-repo', str(self.internal), '--worktree', str(self.root / 'baseline-source'),
                                 '--config', str(config), '--output', str(baseline))
        self.assertEqual(code, 0, text + (baseline / 'report.md').read_text())
        state = sync.read_json(baseline / 'result.json')
        self.assertFalse(any(x['id'].startswith('kl-') for x in state['results']))
        self.assertTrue((baseline / 'reference-original.bin').exists())
        self.assertTrue((baseline / 'reference-q8.bin').exists())
        profile = self.root / 'candidate-profile.json'
        self.assertEqual(self.invoke('regression-config', '--baseline', str(baseline), '--output', str(profile))[0], 0)
        generated = sync.read_json(profile)
        changed = json.loads(json.dumps(generated))
        changed['checks'][0]['argv'].append('-DGGML_CUDA=OFF')
        changed_path = self.root / 'changed-profile.json'
        sync.write_json(changed_path, changed)
        self.ready_decisions()
        self.assertEqual(self.assemble()[0], 0)
        self.assertEqual(self.call('validate', '--config', str(changed_path), '--output-name', 'changed')[0], 2)
        self.assertFalse((self.run / 'resolutions/changed').exists())
        code, text = self.call('validate', '--config', str(profile))
        self.assertEqual(code, 0, text + (self.run / 'resolutions/validation/report.md').read_text())
        self.assertEqual(self.call('accept', '--reason', 'Paired checks reviewed')[0], 0)
        accepted = self.read('resolutions/validation/acceptance.json')
        self.assertEqual(accepted['coverage'], 'paired_model_regression')
        self.assertEqual(set(accepted['metrics']), {'metrics-original', 'metrics-q8'})
        (baseline / 'reference-q8.bin').write_bytes(b'corrupt')
        self.assertEqual(self.call('validate', '--config', str(profile), '--output-name', 'retry')[0], 2)
        self.assertEqual(self.call('accept', '--reason', 'Paired checks reviewed')[0], 2)


    def test_exception_bound_to_result_and_scope_not_reusable(self):
        path = self.failing_metrics()
        exception = sync.read_json(path)
        exception['binding']['candidate_tree_digest'] = '0' * 64
        sync.write_json(path, exception)
        self.assertEqual(self.call('accept', '--reason', 'reviewed', '--exception', str(path))[0], 2)
        exception['binding']['candidate_tree_digest'] = self.read('resolutions/validation/result.json')['candidate_tree_digest']
        exception['waive'].append({'check': 'metrics-original', 'metric': 'ppl'})
        sync.write_json(path, exception)
        self.assertEqual(self.call('accept', '--reason', 'reviewed', '--exception', str(path))[0], 2)

    def test_failed_baseline_stops_dependent_checks_and_cannot_generate_profile(self):
        config = self.fake_toolchain()
        cmake = self.root / 'fake-bin/cmake'
        cmake.write_text('#!/usr/bin/env python3\nraise SystemExit(1)\n')
        baseline = self.root / 'baseline'
        code, text = self.invoke('baseline', '--internal-repo', str(self.internal),
            '--worktree', str(self.root / 'baseline-source'), '--config', str(config), '--output', str(baseline))
        self.assertEqual(code, 2, text)
        state = sync.read_json(baseline / 'result.json')
        self.assertEqual(state['results'][0]['status'], 'failed')
        self.assertTrue(all(item['status'] == 'blocked' for item in state['results'][1:]))
        self.assertEqual(self.invoke('regression-config', '--baseline', str(baseline),
            '--output', str(self.root / 'profile.json'))[0], 2)
        self.assertFalse((self.root / 'profile.json').exists())

    def test_truncated_or_wrong_model_cache_rejected(self):
        import struct
        output = self.root / 'cache-test'
        output.mkdir()
        (output / 'ppl-original.stderr.log').write_text(
            'perplexity: calculating perplexity over 2 chunks\nFinal estimate: PPL = 10 +/- 0.1\n')
        path = output / 'reference-original.bin'
        path.write_bytes(b'_logits_' + struct.pack('<iii', 8, 32, 2))
        values = ['8', '32', '2', 'prefill', 'baseline']
        with self.assertRaisesRegex(ValueError, 'length'):
            regression.inspect('ppl-original', self.internal / 'llama.cpp', output, values)
        path.write_bytes(b'_logits_' + struct.pack('<iii', 8, 31, 2) + bytes(2*8*4 + 2*3*36*2))
        with self.assertRaisesRegex(ValueError, 'shape'):
            regression.inspect('ppl-original', self.internal / 'llama.cpp', output, values)

    def test_required_skip_cannot_be_accepted(self):
        self.ready()
        self.assertEqual(self.validate([{'id': 'missing-model', 'skip_reason': 'No model'}])[0], 2)
        self.assertEqual(self.call('accept', '--reason', 'Attempt incomplete acceptance')[0], 2)

    def test_docker_profile_pins_image_and_readonly_resources(self):
        config = sync.read_json(self.fake_toolchain())
        config['executor'] = {'kind': 'docker', 'image_id': 'sha256:' + 'a' * 64, 'gpus': 'device=GPU-test'}
        argv = regression.profile(config)['checks'][0]['argv']
        self.assertIn('--pull=never', argv)
        self.assertIn('--network=none', argv)
        self.assertIn('type=bind,src={candidate},dst={candidate},readonly', argv)
        self.assertIn('sha256:' + 'a' * 64, argv)
        self.assertIn('timeout', argv)


if __name__ == '__main__':
    unittest.main()
