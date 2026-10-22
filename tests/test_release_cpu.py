"""CPU release bundles share the GPU delivery contract without CUDA requirements."""
from __future__ import annotations

import importlib.util
import io
import json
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
cpu = artifacts.cpu


class CpuEnvironmentTest(unittest.TestCase):
    def test_cpu_environment_identity_excludes_product_and_gpu_versions(self):
        matrix = json.loads((ROOT / 'docker/variants.json').read_text())
        original = cpu.config_digest()
        changed = json.loads(json.dumps(matrix))
        changed['environment_version'] = 'different-gpu-environment'
        changed['common_packages']['example-gpu-only'] = '1.0.0'
        changed['product_version'] = '99.99.99'
        with patch.object(Path, 'read_text', return_value=json.dumps(changed)):
            self.assertEqual(cpu.config_digest(), original)
        changed['cpu_variant']['torch']['packages']['torch'] = '0.0.0+cpu'
        with patch.object(Path, 'read_text', return_value=json.dumps(changed)):
            self.assertNotEqual(cpu.config_digest(), original)

    def test_cpu_cli_accepts_omitted_cpu_target(self):
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/environment/cpu.py'), 'digest'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), cpu.config_digest())

    def test_cpu_tag_accepts_different_build_provenance(self):
        labels = {cpu.LABEL + key: value for key, value in {
            'environment.name': cpu.NAME, 'environment.version': cpu.config()['environment_version'],
            'environment.role': 'runtime', 'platform.variant': 'cpu',
            'environment.config-sha256': 'old-build-provenance'}.items()}
        image = {'Id': 'rebuilt-cpu', 'Os': 'linux', 'Architecture': 'amd64', 'Config': {'Labels': labels}}
        with patch.object(cpu.subprocess, 'check_output', return_value=json.dumps([image]).encode()), \
                patch.object(cpu, 'config_digest', side_effect=AssertionError('not a reuse requirement')):
            self.assertEqual(cpu.inspect(cpu.image_ref('runtime'), 'runtime')['Id'], 'rebuilt-cpu')


    def test_cpu_archive_import_uses_cpu_identity_and_tag(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            image_id = 'sha256:' + 'a' * 64
            published = {'build_image_id': image_id}
            name = f"{cpu.NAME}-build-{cpu.config()['environment_version']}-cpu-linux-amd64.tar.gz"
            archive = directory / name
            archive.write_bytes(b'cpu-build-fixture')
            record = {'schema_version': 1, 'environment_name': cpu.NAME, 'environment_version': cpu.config()['environment_version'],
                      'variant': 'cpu', 'role': 'build', 'config_sha256': cpu.config_digest(), 'image_id': image_id,
                      'filename': name, 'size_bytes': archive.stat().st_size, 'sha256': artifacts.sha256(archive)}
            archive.with_name(name + '.json').write_text(json.dumps(record))
            with patch.object(artifacts.environment_archives, '_local_image', return_value=None), \
                    patch.object(cpu, 'inspect', return_value={'Id': image_id}), \
                    patch.object(artifacts.environment_archives.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, 'Loaded image ID: ' + image_id)) as run:
                actual = artifacts.environment_archives.ensure_image('build', 'cpu', directory, contract=cpu)
            self.assertEqual(actual['Id'], image_id)
            commands = [call.args[0] for call in run.call_args_list]
            self.assertIn(['docker', 'load', '--input', str(archive)], commands)
            self.assertIn(['docker', 'tag', image_id, cpu.image_ref('build')], commands)

    def test_cpu_bake_outputs_files_instead_of_a_product_image(self):
        matrix = artifacts.dependencies.load_matrix()
        bake = artifacts.dependencies.render_bake(matrix)
        target = bake.split('target "cpu" {', 1)[1].split('\n}', 1)[0]
        self.assertIn('target = "artifacts"', target)
        self.assertIn('type=local,dest=.release/artifacts/${VERSION}/${CPU_ENV_VERSION}/cpu', target)
        self.assertNotIn('tags =', target)
        self.assertNotIn('target "environment-build-cpu"', bake)
        dockerfile = (ROOT / 'docker/Dockerfile.environment.cpu').read_text()
        self.assertNotIn('COPY VERSION', dockerfile)
        self.assertNotIn('pyproject.toml', dockerfile)

    def test_cpu_build_export_has_independent_and_directory_checksums(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            archive = directory / 'cpu-build.tar.gz'
            archive.write_bytes(b'build archive fixture')
            record = {'sha256': artifacts.sha256(archive)}
            with patch.object(artifacts.environment_archives, 'image_archive', return_value=(archive, record)):
                cpu.export_build(directory)
            self.assertTrue(archive.with_name(archive.name + '.sha256').is_file())
            result = subprocess.run(['sha256sum', '--check', '--strict', 'SHA256SUMS'],
                                    cwd=directory, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(archive.name, result.stdout)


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
            record = {'schema_version': 1, 'environment_name': cpu.NAME, 'environment_version': 'deps-v2',
                      'variant': 'cpu', 'config_sha256': cpu.config_digest(), 'image_id': runtime['Id'],
                      'filename': 'cpu-runtime.tar.gz', 'sha256': 'b' * 64, 'size_bytes': 123}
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
            self.assertEqual(manifest['environment_version'], 'deps-v2')
            self.assertEqual(manifest['runtime_defaults'], {})
            self.assertIsNone(manifest['compatibility']['cuda_version'])
            self.assertNotIn('sha256', manifest['runtime'])
            self.assertIn('-cpu-linux_x86_64.tar.gz', manifest['native']['filename'])
            self.assertNotIn('--gpus', files['README.md'])
            self.assertIn('rx-lm-quant-env-deps-v2/', files['README.md'])
            self.assertIn('readonly RUNTIME_VARIANT=cpu', files['install.sh'])
            self.assertIn('readonly RUNTIME_ENV_DIR=rx-lm-quant-env-deps-v2', files['install.sh'])
            self.assertIn('## [1.0.0]', files['CHANGELOG.md'])
            self.assertEqual(list(directory.iterdir()), [directory / (name + '.tar.gz')])
            self.assertTrue((directory / (name + '.tar.gz')).is_file())
            self.assertTrue(any('--offline' in command for command in calls))


if __name__ == '__main__':
    unittest.main()
