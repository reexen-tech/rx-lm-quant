"""Shared frozen-L and candidate regression profiles; explicit local resources only."""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

sys.dont_write_bytecode = True
import compare_sync_metrics as metrics
import sync_official as sync
import sync_official_validation as validation

HERE = Path(__file__).resolve().parent


def pinned(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sync.files.sha256(path)}


def settings(config):
    if config.get('schema_version') != 1:
        raise ValueError('Regression config requires schema_version=1')
    for key in ('model', 'dataset'):
        item = config[key]
        if not Path(item['path']).is_absolute():
            raise ValueError(f'{key} must have an absolute path and SHA256')
        validation.verify_file(item)
    for key in ('context', 'chunks', 'batch', 'ubatch', 'threads', 'parallel', 'vocab_size'):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if config['context'] % 2 or config['context'] < 4 or type(config['seed']) is not int or type(config['ngl']) is not int:
        raise ValueError('Invalid context, seed or GPU layer count')
    if config.get('mode', 'prefill') not in ('prefill', 'prefill-decode'):
        raise ValueError('mode must be prefill or prefill-decode')
    flags = config['cmake_flags']
    if not isinstance(flags, list) or not all(isinstance(x, str) for x in flags):
        raise ValueError('cmake_flags must be an argv array')
    if '-DGGML_USE_REEX_Q64=ON' not in flags:
        raise ValueError('Q8_0_64 must be explicitly enabled')
    if config['executor']['kind'] not in ('host', 'docker'):
        raise ValueError('executor.kind must be host or docker')
    if config['executor']['kind'] == 'docker':
        if not re.fullmatch(r'sha256:[0-9a-f]{64}', config['executor']['image_id']):
            raise ValueError('Docker execution requires an immutable local image ID')
    probe = config.get('environment_probe')
    if not isinstance(probe, list) or not probe or not all(isinstance(x, str) and x for x in probe):
        raise ValueError('environment_probe must report stable hardware/driver/toolchain identity')
    validation.check_config({'schema_version': 1, 'checks': [
        {'id': 'probe', 'argv': probe, 'env': config.get('env', {}), 'timeout_seconds': config.get('timeout_seconds', 3600)}]})


def environment(config):
    # Deliberately use a stable identity probe, not utilization/free memory.
    result = subprocess.run(config['environment_probe'], check=True, capture_output=True,
                            env=dict(os.environ, **config.get('env', {})), timeout=60)
    executor = config['executor']
    if executor['kind'] == 'docker':
        image = subprocess.run(['docker', 'image', 'inspect', '--format', '{{.Id}}', executor['image_id']],
                               check=True, capture_output=True, text=True, timeout=60).stdout.strip()
        if image != executor['image_id']:
            raise ValueError('Docker image identity mismatch')
    return {'probe_stdout': result.stdout.decode(), 'probe_stderr': result.stderr.decode(),
            'executor': executor, 'uid': os.getuid(), 'gid': os.getgid(), 'groups': os.getgroups(),
            'host_env': {k: os.environ.get(k) for k in
                         ('PATH', 'LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES', 'CC', 'CXX', 'CFLAGS', 'CXXFLAGS')}}


def wrap(argv, config, baseline=None):
    if config['executor']['kind'] == 'host':
        return argv
    executor = config['executor']
    command = ['docker', 'run', '--rm', '--pull=never', '--network=none',
               '--user', f'{os.getuid()}:{os.getgid()}']
    for group in os.getgroups():
        command += ['--group-add', str(group)]
    if executor.get('gpus'):
        command += ['--gpus', executor['gpus']]
    for path in ('{candidate}', str(HERE), config['model']['path'], config['dataset']['path']):
        command += ['--mount', f'type=bind,src={path},dst={path},readonly']
    if baseline:
        command += ['--mount', f'type=bind,src={baseline},dst={baseline},readonly']
    command += ['--mount', 'type=bind,src={output},dst={output}', '--workdir', '{output}']
    for key, value in dict(config.get('env', {}), PYTHONDONTWRITEBYTECODE='1',
                           CUDA_CACHE_PATH='{output}/cuda-cache').items():
        command += ['--env', f'{key}={value}']
    # An in-container timeout also terminates work if the Docker client is killed.
    return command + ['--entrypoint', 'timeout', executor['image_id'], '--signal=TERM',
                      '--kill-after=10s', str(config.get('timeout_seconds', 3600)) + 's', *argv]


def profile(config, baseline=None):
    checks = []
    python = config.get('python', 'python3')
    helper = str(HERE / 'sync_official_regression.py')
    model = config['model']['path']
    q8 = '{output}/model-Q8_0_64.gguf'
    binary = '{output}/build/bin/'
    common = ['-f', config['dataset']['path'], '-c', str(config['context']), '--chunks', str(config['chunks']),
              '-b', str(config['batch']), '-ub', str(config['ubatch']), '-t', str(config['threads']),
              '-ngl', str(config['ngl']), '--seed', str(config['seed'])]
    if config.get('mode') == 'prefill-decode':
        common += ['--reex-ppl-prefill-decode']

    def add(name, argv, deps=(), artifacts=(), host=False):
        checks.append({'id': name, 'argv': argv if host else wrap(argv, config, baseline),
                       'depends_on': list(deps), 'required': True, 'artifacts': list(artifacts),
                       'env': config.get('env', {}), 'timeout_seconds': config.get('timeout_seconds', 3600) + 30})

    add('configure', ['cmake', '-S', '{subtree}', '-B', '{output}/build', *config['cmake_flags']])
    add('build', ['cmake', '--build', '{output}/build', '--target', 'llama-cli', 'llama-perplexity',
                  'llama-quantize', '--parallel', str(config['parallel'])], ['configure'])
    add('inspect-build', [python, helper, 'inspect', 'build', '{subtree}', '{output}'], ['build'])
    add('inspect-original', [python, helper, 'inspect', 'original', '{subtree}', '{output}', model, str(config['vocab_size'])]
        + ([str(baseline / 'original-types.json')] if baseline else []),
        ['inspect-build'], ['{output}/original-types.json'])
    add('quantize', [binary + 'llama-quantize', '--pure', model, q8, 'Q8_0_64', str(config['threads'])],
        ['inspect-original'])
    add('inspect-q8', [python, helper, 'inspect', 'q8', '{subtree}', '{output}', q8, str(config['vocab_size']), '{output}/original-types.json'],
        ['quantize'], ['{output}/q8-types.json'])
    for tag, path in (('original', model), ('q8', q8)):
        smoke = 'smoke-' + tag
        add(smoke, [binary + 'llama-cli', '-m', path, '-p', config.get('prompt', 'The capital of France is'),
                    '-n', '32', '--seed', str(config['seed']), '--temp', '0', '-st', '--simple-io',
                    '--no-jinja', '-ngl', str(config['ngl']), '-t', str(config['threads']),
                    '-c', str(config['context'])], ['inspect-' + tag])
        add('inspect-' + smoke, [python, helper, 'inspect', smoke, '{subtree}', '{output}'], [smoke])
        reference = 'reference-' + tag + '.bin'
        argv = [binary + 'llama-perplexity', '-m', path, *common]
        add('ppl-' + tag, argv + ([] if baseline else ['--save-all-logits', '{output}/' + reference]),
            ['inspect-' + smoke], [] if baseline else ['{output}/' + reference])
        add('inspect-ppl-' + tag, [python, helper, 'inspect', 'ppl-' + tag, '{subtree}', '{output}',
            str(config['context']), str(config['vocab_size']), str(config['chunks']),
            config.get('mode', 'prefill'), 'candidate' if baseline else 'baseline'], ['ppl-' + tag])
        if baseline:
            add('kl-' + tag, argv + ['--kl-divergence', '--kl-divergence-base', str(baseline / reference)],
                ['inspect-ppl-' + tag])
            add('metrics-' + tag, [sys.executable, str(HERE / 'compare_sync_metrics.py'),
                '--before-ppl', str(baseline / ('ppl-' + tag + '.stderr.log')),
                '--after-ppl', '{output}/ppl-' + tag + '.stderr.log',
                '--after-kl', '{output}/kl-' + tag + '.stderr.log',
                '--output-dir', '{output}/metrics-' + tag], ['kl-' + tag],
                ['{output}/metrics-' + tag + '/result.json'], host=True)
    inputs = [config['model'], config['dataset'], *[pinned(p) for p in sorted(HERE.glob('*.py')) if not p.name.startswith('test_')]]
    if baseline:
        state, _ = validation.verify_evidence(baseline)
        inputs += [pinned(baseline / name) for name in ('result.json', 'config.json', 'regression.json')]
        for result in state['results']:
            for stream in ('stdout', 'stderr'):
                inputs.append(pinned(baseline / result[stream]))
            inputs.extend(result.get('artifacts', []))
    return {'schema_version': 1, 'checks': checks, 'inputs': inputs}


def baseline_run(args):
    config = sync.read_json(args.config)
    settings(config)
    repo = sync.repo_root(args.internal_repo)
    commit = sync.resolve(repo, args.internal_ref)
    source, output = args.worktree.resolve(), args.output.resolve()
    sync.outside(output, [repo, source])
    sync.outside(source, [repo])
    sync.safe_path(args.subdir)
    if source.exists() or output.exists():
        raise ValueError('Use new baseline worktree and output paths')
    identity = environment(config)
    expected = sync.tree(repo, commit)
    sync.git(repo, '-c', 'core.hooksPath=/dev/null', 'worktree', 'add', '--detach', str(source), commit)
    def guard():
        sync.check_candidate_identity(source, repo, commit)
        if sync.disk_tree(source) != expected:
            raise ValueError('Baseline source drift')
    state = {'internal_commit': commit, 'subdir': args.subdir, 'source_tree_digest': sync.digest(expected),
             'regression_digest': sync.digest(config), 'environment_identity': identity}
    paths = {'candidate': source, 'subtree': source / args.subdir, 'output': output, 'bundle': output}
    def final_guard():
        if environment(config) != identity:
            raise ValueError('Baseline environment changed')
    try:
        code = validation.suite(profile(config), output, paths, state, guard, final_guard)
    finally:
        if output.is_dir():
            sync.write_json(output / 'regression.json', config)
    print(f'Baseline {state["status"]}: {output / "report.md"}')
    return code


def candidate_config(args):
    baseline = args.baseline.resolve()
    state, _ = validation.verify_evidence(baseline)
    config = sync.read_json(baseline / 'regression.json')
    settings(config)
    if state['status'] != 'passed' or state['regression_digest'] != sync.digest(config):
        raise ValueError('A successful matching baseline is required')
    if environment(config) != state['environment_identity']:
        raise ValueError('Environment differs from baseline; rerun baseline')
    result = profile(config, baseline)
    result['regression'] = {'baseline': str(baseline), 'baseline_sha256': pinned(baseline / 'result.json')['sha256']}
    if args.extra_checks:
        extras = sync.read_json(args.extra_checks)
        if extras.get('schema_version') != 1:
            raise ValueError('Additional checks require schema_version=1')
        result['regression']['extra_checks'] = extras
        result['checks'].extend(extras['checks'])
        result['inputs'].extend(extras.get('inputs', []))
    validation.check_config(result)
    if args.output.exists():
        raise ValueError('Candidate profile already exists')
    sync.write_json(args.output, result)
    print(args.output)
    return 0


def verify_profile(config, commit, subdir):
    baseline = Path(config['regression']['baseline'])
    validation.verify_file({'path': str(baseline / 'result.json'), 'sha256': config['regression']['baseline_sha256']})
    state, _ = validation.verify_evidence(baseline)
    regression = sync.read_json(baseline / 'regression.json')
    if (state['status'] != 'passed' or state['internal_commit'] != commit
            or state['subdir'] != subdir or state['regression_digest'] != sync.digest(regression)):
        raise ValueError('Baseline does not match frozen L/config')
    expected = profile(regression, baseline)
    expected['regression'] = config['regression']
    extras = config['regression'].get('extra_checks', {})
    expected['checks'].extend(extras.get('checks', []))
    expected['inputs'].extend(extras.get('inputs', []))
    if config != expected:
        raise ValueError('Candidate profile changed; regenerate with the pinned driver')
    verify_environment(config)


def verify_environment(config):
    baseline = Path(config['regression']['baseline'])
    state = sync.read_json(baseline / 'result.json')
    if environment(sync.read_json(baseline / 'regression.json')) != state['environment_identity']:
        raise ValueError('Environment differs from baseline')


def inspect(kind, subtree, output, values):
    if kind == 'build':
        if not re.search(r'^GGML_USE_REEX_Q64:BOOL=ON$', (output / 'build/CMakeCache.txt').read_text(), re.M):
            raise ValueError('REEX Q64 build flag did not take effect')
    elif kind in ('original', 'q8'):
        sys.path.insert(0, str(subtree / 'gguf-py'))
        import gguf
        path = Path(values[0])
        reader = gguf.GGUFReader(str(path))
        counts = collections.Counter(t.tensor_type.name for t in reader.tensors)
        allowed = {'F16', 'BF16', 'F32'} | ({'Q8_0_64'} if kind == 'q8' else set())
        if not counts or set(counts) - allowed or (kind == 'q8' and not counts['Q8_0_64']):
            raise ValueError(f'Unexpected tensor types for {kind}: {dict(counts)}')
        if kind == 'original' and not (counts['BF16'] or counts['F16']):
            raise ValueError('Original model must contain BF16/F16 weights')
        tokenizer = {name: field.contents() for name, field in reader.fields.items() if name.startswith('tokenizer.')}
        tokens = tokenizer.get('tokenizer.ggml.tokens')
        architecture = reader.fields['general.architecture'].contents()
        if not isinstance(tokens, list) or len(tokens) != int(values[1]) or not architecture:
            raise ValueError('Original model architecture/vocabulary does not match config')
        identity = {'architecture': architecture, 'vocab_size': len(tokens), 'tokenizer_digest': sync.digest(tokenizer)}
        if len(values) > 2:
            prior = sync.read_json(Path(values[2]))
            if prior['model_identity'] != identity:
                raise ValueError('Model/tokenizer semantics differ from reference')
        sync.write_json(output / (kind + '-types.json'),
                        dict(pinned(path), tensor_types=dict(counts), model_identity=identity))
    elif kind.startswith('smoke-'):
        if not (output / (kind + '.stdout.log')).read_text().strip():
            raise ValueError('Smoke produced no output')
    elif kind.startswith('ppl-'):
        text = (output / (kind + '.stderr.log')).read_text()
        metrics.metric(text, 'ppl')
        context, vocab, chunks = map(int, values[:3])
        if not re.search(r'(?:over|for)\s+' + str(chunks) + r'\s+chunks\b', text):
            raise ValueError('PPL did not evaluate the configured chunk count')
        if values[4] == 'baseline':
            path = output / ('reference-' + kind[4:] + '.bin')
            with path.open('rb') as stream:
                magic = stream.read(8)
                actual = struct.unpack('<iii', stream.read(12))
                scored = context - context // 2 - 1
                header = 20
                if values[3] == 'prefill-decode':
                    if magic != b'RPDLOG01' or struct.unpack('<i', stream.read(4))[0] != scored:
                        raise ValueError('Invalid serving logits header')
                    header += 4
                elif magic != b'_logits_':
                    raise ValueError('Invalid logits magic')
            size = header + chunks * context * 4 + chunks * scored * (2 * ((vocab + 1) // 2) + 4) * 2
            if actual != (context, vocab, chunks) or path.stat().st_size != size:
                raise ValueError('Logits shape or length mismatch')
    else:
        raise ValueError('Unknown inspection')


def add_commands(commands):
    parser = commands.add_parser('baseline', help='Build and run frozen L using a shared regression config')
    parser.add_argument('--internal-repo', type=Path, required=True)
    parser.add_argument('--internal-ref', default='HEAD')
    parser.add_argument('--worktree', type=Path, required=True)
    parser.add_argument('--subdir', default='llama.cpp')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser = commands.add_parser('regression-config', help='Generate matched candidate checks from a passed baseline')
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--extra-checks', type=Path, help='Additional independent checks and pinned inputs (schema 1)')
    parser.add_argument('--output', type=Path, required=True)


def run(args):
    return baseline_run(args) if args.command == 'baseline' else candidate_config(args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['inspect'])
    parser.add_argument('kind')
    parser.add_argument('subtree', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('values', nargs='*')
    args = parser.parse_args()
    try:
        inspect(args.kind, args.subtree, args.output, args.values)
    except (OSError, ValueError) as error:
        parser.exit(2, str(error) + '\n')
