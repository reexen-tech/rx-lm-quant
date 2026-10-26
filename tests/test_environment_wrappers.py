"""Exercise environment shell entrypoints without starting Docker or Python builds."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINTS = {
    'build.sh': 'build',
    'verify.sh': 'verify',
    'export.sh': 'export',
    'export_runtime.sh': 'export',
    'load.sh': 'load',
}


class EnvironmentWrapperTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='environment-wrapper-')
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        python = directory / 'python3'
        python.write_text('#!/usr/bin/env bash\nprintf "%s\\0" "$@"\n')
        python.chmod(0o755)
        self.env = dict(os.environ, PATH=str(directory) + os.pathsep + os.environ['PATH'])

    def invoke(self, entrypoint, *arguments):
        result = subprocess.run([str(ROOT / 'scripts/environment' / entrypoint), *arguments],
                                env=self.env, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        return [value.decode() for value in result.stdout.rstrip(b'\0').split(b'\0')]

    def test_generic_entrypoints_forward_cpu_once(self):
        for entrypoint, action in ENTRYPOINTS.items():
            with self.subTest(entrypoint=entrypoint):
                arguments = self.invoke(entrypoint, 'cpu')
                self.assertEqual(arguments, [str(ROOT / 'scripts/environment/common.py'), action, 'cpu'])

    def test_generic_entrypoints_preserve_mixed_variants_and_option_values(self):
        options = ['cu126', '--output-dir', '/tmp/public environment', 'cpu']
        for entrypoint, action in ENTRYPOINTS.items():
            with self.subTest(entrypoint=entrypoint):
                arguments = self.invoke(entrypoint, *options)
                self.assertEqual(arguments, [str(ROOT / 'scripts/environment/common.py'), action, *options])

    def test_archive_entrypoints_preserve_all_roles_and_mixed_variants(self):
        for entrypoint in ('export.sh', 'export_runtime.sh', 'load.sh'):
            with self.subTest(entrypoint=entrypoint):
                options = ['--role', 'all', 'cu126', 'cpu', '--directory', '/tmp/shared environments']
                arguments = self.invoke(entrypoint, *options)
                self.assertEqual(arguments,
                                 [str(ROOT / 'scripts/environment/common.py'), ENTRYPOINTS[entrypoint], *options])

if __name__ == '__main__':
    unittest.main()
