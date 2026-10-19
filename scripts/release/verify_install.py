"""Embedded installation verification for a mounted LM application bundle."""
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig

root = Path('/opt/rx-lm-quant')
manifest = json.loads((root / 'manifest.json').read_text())
expected = manifest['compatibility']
assert platform.machine() == 'x86_64'
assert sysconfig.get_config_var('SOABI') == expected['python_abi']
environment = dict(line.split('=', 1) for line in (Path('/opt') / manifest['environment_name'] / 'environment.env').read_text().splitlines())
for key in ('environment_name', 'environment_version'):
    assert environment[key] == manifest[key]
assert environment['environment_role'] == 'runtime'
assert environment['config_sha256'] == manifest['runtime']['config_sha256']
assert environment.get('platform_variant', environment.get('cuda_variant')) == manifest['variant']
for name, version in expected['packages'].items():
    assert metadata.version(name) == version, (name, metadata.version(name), version)
assert metadata.version('rx-lm-quant') == manifest['version']
import quant_pipeline
import torch
import transformers
import datasets
import gguf
assert Path(quant_pipeline.__file__).resolve().is_relative_to(root / 'python')
assert quant_pipeline.__version__ == manifest['version']
assert torch.version.cuda == expected['cuda_version']
from quant_pipeline.paths import resolve_binaries
from quant_pipeline.cache import sage_runtime_settings
binaries = resolve_binaries()
if manifest['variant'] == 'cpu':
    assert not torch.cuda.is_available()
    assert not manifest['runtime_defaults']
    assert all(value is None for value in sage_runtime_settings().values())
else:
    assert sage_runtime_settings()['LLAMA_REEX_SAGE_A8W8'] == os.environ.get('LLAMA_REEX_SAGE_A8W8', '1')
    assert sage_runtime_settings()['LLAMA_REEX_SAGE_GROUP'] == os.environ.get('LLAMA_REEX_SAGE_GROUP', '64')
assert shutil.which('rx-lm-quant') == str(root / 'python/bin/rx-lm-quant')
subprocess.run(['rx-lm-quant', '--help'], check=True, stdout=subprocess.DEVNULL)
for name in ('convert_hf_to_gguf.py', 'export_awq_hf.py', 'export_gptq_hf.py', 'export_smoothquant_hf.py', 'export_spinquant_hf.py', 'validate_gptq_gguf.py'):
    subprocess.run([sys.executable, str(root / 'bin' / name), '--help'], check=True, stdout=subprocess.DEVNULL)
env = {**os.environ, 'LD_LIBRARY_PATH': binaries['ld_library_path'] + ':' + os.environ.get('LD_LIBRARY_PATH', '')}
for library in [*(root / 'lib').glob('*.so*'), *[root / 'bin' / name for name in ('llama-quantize', 'llama-imatrix', 'llama-perplexity', 'llama-completion', 'llama-bench', 'reex-hw-convert')]]:
    output = subprocess.check_output(['ldd', str(library)], text=True, env=env)
    missing = [line for line in output.splitlines() if 'not found' in line
               and (manifest['variant'] == 'cpu' or 'libcuda.so.1' not in line)]
    if manifest['variant'] == 'cpu':
        assert not any(name in output for name in ('libcuda', 'libcudart', 'libcublas', 'libggml-cuda')), (library, output)
    assert not missing, (library, missing)
subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)
print('Installation verified:', manifest['bundle_name'], 'from', root / 'python')
