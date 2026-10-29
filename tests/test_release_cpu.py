"""CPU release bundles share the GPU delivery contract without CUDA requirements."""
from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('cpu_release_tests', ROOT / 'scripts/release/artifacts.py')
artifacts = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(artifacts)
cpu = artifacts.common


class CpuEnvironmentTest(unittest.TestCase):
    def test_cpu_uses_the_same_environment_contract_as_cuda(self):
        matrix = artifacts.dependencies.load_matrix()
        self.assertEqual(cpu.NAME, 'rx-quant-env')
        self.assertEqual(cpu.config()['environment_version'], matrix['environment_version'])
        self.assertEqual(cpu.packages(cpu.config(), 'cpu'), artifacts.dependencies.runtime_packages(matrix, 'cpu'))
        self.assertIn('onnxruntime', cpu.packages(cpu.config(), 'cpu'))
        self.assertFalse(any(name.startswith('cpu_') for name in matrix))

    def test_release_shell_entrypoints_forward_cpu_and_mixed_variants(self):
        with tempfile.TemporaryDirectory(prefix='cpu-release-wrapper-') as temporary:
            python = Path(temporary) / 'python3'
            python.write_text('#!/usr/bin/env bash\nprintf "%s\\0" "$@"\n')
            python.chmod(0o755)
            env = dict(os.environ, PATH=temporary + os.pathsep + os.environ['PATH'])
            entrypoints = {
                'build.sh': [str(ROOT / 'scripts/release/artifacts.py'), 'build'],
                'verify_bundle.sh': [str(ROOT / 'scripts/release/verify_bundle.py')],
            }
            for entrypoint, command in entrypoints.items():
                for variants in (['cpu'], ['cpu', 'cu126']):
                    with self.subTest(entrypoint=entrypoint, variants=variants):
                        options = [*variants, '--install-prefix', '/tmp/release installation']
                        result = subprocess.run([str(ROOT / 'scripts/release' / entrypoint), *options],
                                                env=env, capture_output=True)
                        self.assertEqual(result.returncode, 0, result.stderr.decode())
                        arguments = [value.decode() for value in result.stdout.rstrip(b'\0').split(b'\0')]
                        self.assertEqual(arguments, [*command, *options])

    def test_cpu_tag_accepts_different_build_provenance(self):
        labels = {cpu.LABEL + key: value for key, value in {
            'environment.name': cpu.NAME, 'environment.version': cpu.config()['environment_version'],
            'environment.role': 'runtime', 'platform.variant': 'cpu',
            'environment.config-sha256': 'old-build-provenance'}.items()}
        image = {'Id': 'rebuilt-cpu', 'Os': 'linux', 'Architecture': 'amd64', 'Config': {'Labels': labels}}
        with patch.object(cpu.subprocess, 'check_output', return_value=json.dumps([image]).encode()), \
                patch.object(cpu, 'config_digest', side_effect=AssertionError('not a reuse requirement')):
            self.assertEqual(cpu.inspect(cpu.image_ref('runtime', 'cpu'), 'runtime', 'cpu')['Id'], 'rebuilt-cpu')

    def test_cpu_archive_import_uses_public_identity_and_tag(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            image_id = 'sha256:' + 'a' * 64
            record = artifacts.environment_archives.requirement('build', 'cpu')
            archive = directory / record['filename']
            archive.write_bytes(b'cpu-build-fixture')
            record.update(image_id=image_id, size_bytes=archive.stat().st_size, sha256=artifacts.sha256(archive))
            archive.with_name(archive.name + '.json').write_text(json.dumps(record))
            with patch.object(artifacts.environment_archives, '_local_image', return_value=None), \
                    patch.object(cpu, 'inspect', return_value={'Id': image_id}), \
                    patch.object(artifacts.environment_archives.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, 'Loaded image ID: ' + image_id)) as run:
                actual = artifacts.environment_archives.ensure_image('build', 'cpu', directory)
            self.assertEqual(actual['Id'], image_id)
            commands = [call.args[0] for call in run.call_args_list]
            self.assertIn(['docker', 'load', '--input', str(archive)], commands)
            self.assertIn(['docker', 'tag', image_id, cpu.image_ref('build', 'cpu')], commands)
            self.assertTrue(archive.name.endswith('.docker.tar.gz'))

    def test_cpu_bake_outputs_files_using_public_build_environment(self):
        matrix = artifacts.dependencies.load_matrix()
        bake = artifacts.dependencies.render_bake(matrix)
        target = bake.split('target "cpu" {', 1)[1].split('\n}', 1)[0]
        self.assertIn('type=local,dest=.release/artifacts/${VERSION}/${ENV_VERSION}/cpu', target)
        self.assertIn('BUILD_ENV_REPOSITORY', target)
        self.assertNotIn('tags =', target)
        self.assertNotIn('CPU_ENV_VERSION', bake)
        dockerfile = (ROOT / 'docker/Dockerfile.cpu').read_text()
        self.assertIn('/opt/rx-quant-env/environment.env', dockerfile)
        self.assertNotIn('rx-lm-quant-env', dockerfile)


class CpuBundleTest(unittest.TestCase):
    def test_cpu_bundle_contains_project_artifacts_and_cpu_readme(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            version = '1.0.0'
            for name in ('packaging/release-bundle/install.sh.in', 'packaging/release-bundle/README.cpu.md.in',
                         'scripts/release/verify_install.py', 'scripts/release/verify_runtime_archive.py'):
                destination = root / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes((ROOT / name).read_bytes())
            (root / 'examples').mkdir()
            (root / 'examples/README.md').write_text('CPU example')
            wheels = root / 'artifacts/wheels'
            wheels.mkdir(parents=True)
            wheel = wheels / 'rx_lm_quant-1.0.0-py3-none-any.whl'
            with zipfile.ZipFile(wheel, 'w') as output:
                output.writestr('rx_lm_quant-1.0.0.dist-info/METADATA', 'Name: rx-lm-quant\nVersion: 1.0.0\n')
            native = root / 'artifacts/native'
            native.mkdir()
            with tarfile.open(native / 'rx-lm-quant-native-1.0.0-cpu-linux_x86_64.tar.gz', 'w:gz') as output:
                member = tarfile.TarInfo('bin/llama-quantize')
                member.size = 7
                output.addfile(member, io.BytesIO(b'fixture'))
            directory = root / 'delivery'
            directory.mkdir()
            args = SimpleNamespace(output_dir=directory, replace=False, runtime_base_url='', install_prefix=root / 'installed')
            compatibility = {'python_version': '3.10', 'python_abi': 'cpython-310-x86_64-linux-gnu',
                             'cuda_version': None, 'packages': {}}
            runtime = {'Id': 'sha256:' + 'a' * 64}
            record = artifacts.environment_archives.requirement('runtime', 'cpu')
            record.update(config_sha256=cpu.config_digest(), image_id=runtime['Id'], sha256='b' * 64, size_bytes=123)
            calls = []
            real_run = subprocess.run
            def run(*command, **kwargs):
                calls.append(command)
                if command[0] == 'bash':
                    return real_run(command, check=True)
                return subprocess.CompletedProcess(command, 0)
            with patch.object(artifacts, 'ROOT', root), patch.object(artifacts, 'source_digest', return_value='source'), \
                    patch.object(artifacts.subprocess, 'check_output', side_effect=[b'revision\n', b'']), \
                    patch.object(artifacts, 'run', side_effect=run):
                artifacts.assemble(args, artifacts.dependencies.load_matrix(), 'cpu', runtime, {'Id': 'cpu-build'}, record,
                                   root / record['filename'], wheels, compatibility, version=version,
                                   changelog='# Changelog\n\n## [1.0.0]\n\n- CPU release.\n')
            name = 'rx-lm-quant-v1.0.0-cpu-linux-amd64'
            with tarfile.open(directory / (name + '.tar.gz')) as packed:
                files = {item: packed.extractfile(name + '/' + item).read().decode()
                         for item in ('manifest.json', 'README.md', 'install.sh', 'CHANGELOG.md')}
            manifest = json.loads(files['manifest.json'])
            self.assertEqual(manifest['environment_name'], cpu.NAME)
            self.assertEqual(manifest['environment_version'], '202610')
            self.assertEqual(manifest['runtime_defaults'], {})
            self.assertIsNone(manifest['compatibility']['cuda_version'])
            self.assertNotIn('sha256', manifest['runtime'])
            self.assertIn('-cpu-linux_x86_64.tar.gz', manifest['native']['filename'])
            self.assertNotIn('--gpus', files['README.md'])
            self.assertIn('rx-quant-env-202610/', files['README.md'])
            self.assertIn(record['filename'], files['README.md'])
            self.assertNotIn('@RUNTIME_ARCHIVE@', files['README.md'])
            self.assertIn('readonly RUNTIME_VARIANT=cpu', files['install.sh'])
            self.assertIn('readonly RUNTIME_ENV_DIR=rx-quant-env-202610', files['install.sh'])
            self.assertIn('readonly RUNTIME_LABEL_PREFIX=com.reexen.rx-quant.', files['install.sh'])
            self.assertIn('## [1.0.0]', files['CHANGELOG.md'])
            self.assertEqual(list(directory.iterdir()), [directory / (name + '.tar.gz')])
            self.assertTrue((directory / (name + '.tar.gz')).is_file())
            self.assertTrue(any('--offline' in command for command in calls))


if __name__ == '__main__':
    unittest.main()
