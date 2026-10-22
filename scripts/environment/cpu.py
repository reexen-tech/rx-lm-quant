#!/usr/bin/env python3
"""Independent, versioned CPU environment for rx-lm-quant application bundles."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from environment import common

NAME = 'rx-lm-quant-env'
LABEL = 'com.reexen.rx-lm-quant.'


def config():
    matrix = json.loads((ROOT / 'docker/variants.json').read_text())
    return {'schema_version': matrix['schema_version'], 'environment_name': NAME,
            'environment_version': matrix['cpu_environment_version'],
            'build_packages': matrix['cpu_build_packages'], 'common_packages': matrix['cpu_common_packages'],
            'variants': {'cpu': matrix['cpu_variant']}}


def config_digest():
    digest = hashlib.sha256(json.dumps(config(), sort_keys=True, separators=(',', ':')).encode())
    for name in ('docker/Dockerfile.environment.cpu', 'scripts/internal/verify_dependency_wheelhouse.py'):
        digest.update(name.encode() + b'\0' + bytes.fromhex(common.sha256(ROOT / name)))
    return digest.hexdigest()


def image_ref(role, variant='cpu'):
    if variant != 'cpu':
        raise ValueError('CPU environment only supports cpu')
    return f"rx-lm-quant-{role}-env:{config()['environment_version']}-cpu"


def inspect(reference, role, variant='cpu'):
    if variant != 'cpu':
        raise ValueError('CPU environment only supports cpu')
    info = json.loads(subprocess.check_output(['docker', 'image', 'inspect', reference]))[0]
    labels = info['Config'].get('Labels') or {}
    expected = {'environment.name': NAME, 'environment.version': config()['environment_version'],
                'environment.role': role, 'platform.variant': 'cpu'}
    for key, value in expected.items():
        if labels.get(LABEL + key) != value:
            raise RuntimeError(f'{reference}: {key} does not match the CPU environment definition')
    if (info['Os'], info['Architecture']) != ('linux', 'amd64'):
        raise RuntimeError(f'{reference}: expected linux/amd64')
    return info


def runtime_packages():
    matrix = config()
    return {**matrix['common_packages'], **matrix['variants']['cpu']['torch']['packages']}


def verify(variant='cpu', gpu=False):
    if gpu:
        raise RuntimeError('CPU 环境不支持 --gpu')
    for role in ('build', 'runtime'):
        info = inspect(image_ref(role), role, variant)
        expected = runtime_packages()
        if role == 'build':
            expected.update(config()['build_packages'])
        code = f'''import importlib.metadata as m,subprocess,sys,torch,transformers,datasets,gguf
expected={expected!r}
for name,version in expected.items(): assert m.version(name)==version,(name,m.version(name),version)
assert f"{{sys.version_info.major}}.{{sys.version_info.minor}}"=={config()['variants']['cpu']['python_version']!r}
assert torch.version.cuda is None and not torch.cuda.is_available()
assert (torch.tensor([2.])*3).item()==6
subprocess.run([sys.executable,'-m','pip','check'],check=True)
print('CPU {role} environment verified')
'''
        common.run('docker', 'run', '--rm', '-i', '--network', 'none', '--read-only', '--tmpfs', '/tmp:rw,exec,size=1g',
                   '-e', 'HOME=/tmp', '-e', 'PYTHONDONTWRITEBYTECODE=1', '--entrypoint', 'python3', info['Id'], '-B', '-', input=code, text=True)


def download(directory):
    directory.mkdir(parents=True, exist_ok=True)
    verifier_path = ROOT / 'scripts/internal/verify_dependency_wheelhouse.py'
    spec = importlib.util.spec_from_file_location('cpu_wheelhouse', verifier_path)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    matrix = config()
    expected = {**runtime_packages(), **matrix['build_packages']}
    found = {}
    for path in directory.glob('*.whl'):
        name, version = verifier.wheel_metadata(path)
        if expected.get(name) != version or name in found:
            raise RuntimeError(f'Unexpected CPU wheel: {path}')
        found[name] = version
    groups = [(matrix['build_packages'], None), (matrix['common_packages'], None),
              (matrix['variants']['cpu']['torch']['packages'], matrix['variants']['cpu']['torch']['index_url'])]
    with tempfile.TemporaryDirectory() as temporary:
        for index, (packages, url) in enumerate(groups):
            missing = {name: version for name, version in packages.items() if name not in found}
            if not missing:
                continue
            requirements = Path(temporary) / f'{index}.txt'
            requirements.write_text(''.join(f'{name}=={version}\n' for name, version in sorted(missing.items())))
            command = [sys.executable, '-m', 'pip', 'download', '--only-binary=:all:', '--no-deps', '--retries', '3',
                       '--timeout', '30', '--dest', str(directory), '-r', str(requirements)]
            if url:
                command += ['--index-url', url]
            common.run(*command)
    verifier.verify(directory, [ROOT / 'requirements/build.lock', ROOT / 'requirements/runtime.lock'])
    (directory / 'SHA256SUMS').write_text(''.join(f'{common.sha256(path)}  {path.name}\n' for path in sorted(directory.glob('*.whl'))))


def build(wheelhouse=None, builder=None):
    missing = []
    for role in ('build', 'runtime'):
        reference = image_ref(role)
        if subprocess.run(['docker', 'image', 'inspect', reference], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            inspect(reference, role)
        else:
            missing.append(role)
    if not missing:
        print('Reuse CPU environment tags', flush=True)
        return
    matrix = config()
    context = ROOT / '.release/environment-context' / matrix['environment_version'] / 'cpu'
    context.mkdir(parents=True, exist_ok=True)
    for name in ('docker/Dockerfile.environment.cpu', 'scripts/environment/cpu.py', 'scripts/environment/common.py',
                 'scripts/internal/verify_dependency_wheelhouse.py'):
        target = context / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    original = json.loads((ROOT / 'docker/variants.json').read_text())
    common.write_json(context / 'docker/variants.json', {key: original[key] for key in (
        'schema_version', 'cpu_environment_version', 'cpu_variant', 'cpu_common_packages', 'cpu_build_packages')})
    requirements = context / 'requirements'
    requirements.mkdir(exist_ok=True)
    for name, packages in [('build', matrix['build_packages']), ('runtime', runtime_packages())]:
        (requirements / (name + '.lock')).write_text(''.join(f'{key}=={value}\n' for key, value in sorted(packages.items())))
    cache = context / 'wheelhouse'
    cache.mkdir(exist_ok=True)
    if wheelhouse:
        for source in Path(wheelhouse).glob('*.whl'):
            target = cache / source.name
            if not target.exists():
                shutil.copy2(source, target)
    for role in missing:
        reference = image_ref(role)
        args = {'CPU_BUILD_IMAGE': matrix['variants']['cpu']['build_image'], 'CPU_BASE_IMAGE': matrix['variants']['cpu']['base_image'],
                'ENV_VERSION': matrix['environment_version'], 'ENV_CONFIG_SHA256': config_digest()}
        command = ['docker', 'buildx', 'build', '--load', '--progress=plain', '--network=host', '--target', role + '-env',
                   '-t', reference, '-f', str(context / 'docker/Dockerfile.environment.cpu')]
        if builder:
            command += ['--builder', builder]
        for key, value in args.items():
            command += ['--build-arg', f'{key}={value}']
        for key in ('http_proxy', 'https_proxy', 'all_proxy', 'no_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY'):
            if os.environ.get(key):
                command += ['--build-arg', key]
        common.run(*command, context)
        inspect(reference, role)


def export_build(directory):
    from release import environment_archives
    archive, record = environment_archives.image_archive(
        'build', 'cpu', directory, export=True, contract=sys.modules[__name__])
    environment_archives.write_checksum(archive, record)
    files = sorted(path for path in directory.iterdir() if path.is_file() and not path.name.startswith('.') and path.name != 'SHA256SUMS')
    (directory / 'SHA256SUMS').write_text(''.join(f'{common.sha256(path)}  {path.name}\n' for path in files))
    print('CPU build archive:', archive, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['build', 'verify', 'export', 'load', 'digest', 'download'])
    parser.add_argument('variants', nargs='*', metavar='cpu')
    parser.add_argument('--output-dir', '--export-dir', dest='output_dir', type=Path)
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--wheelhouse-dir', type=Path)
    parser.add_argument('--builder')
    parser.add_argument('--with-build', action='store_true', help='export 时同时单独导出 build 镜像，供内部复用')
    parser.add_argument('--no-export', action='store_true', help='build never exports implicitly')
    args = parser.parse_intermixed_args()
    if any(variant != 'cpu' for variant in args.variants) or len(args.variants) > 1:
        parser.error('CPU 环境仅接受一个 cpu 目标')
    if args.with_build and args.action != 'export':
        parser.error('--with-build 仅用于 export')
    if args.action == 'digest':
        print(config_digest())
    elif args.action == 'download':
        download(args.output_dir or ROOT / 'wheelhouse')
    elif args.action == 'build':
        build(args.wheelhouse_dir, args.builder)
        verify()
    elif args.action == 'verify':
        verify()
    else:
        from environment import runtime_archives
        contract = sys.modules[__name__]
        directory = args.output_dir or ROOT / '.release/runtime-images' / config()['environment_version']
        if args.action == 'export':
            runtime_archives.export_runtime('cpu', directory.resolve(), contract=contract)
            if args.with_build:
                export_build(directory.resolve())
        else:
            if args.directory is None:
                parser.error('load requires --directory')
            runtime_archives.load_runtime('cpu', args.directory.resolve(), contract=contract)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f'CPU environment failed: {error}') from None
