#!/usr/bin/env python3
"""Verify the installed application in the public runtime with readonly mounts."""
import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('variants', nargs='*', choices=['cu118', 'cu126', 'cu130', 'cpu'])
parser.add_argument('--install-prefix', type=Path, default=ROOT / '.release/installed')
parser.add_argument('--gpu', action='store_true')
parser.add_argument('--gpu-device', default='0')
args = parser.parse_intermixed_args()
version = (ROOT / 'VERSION').read_text().strip()
matrix = json.loads((ROOT / 'docker/variants.json').read_text())
if args.gpu and 'cpu' in args.variants:
    parser.error('CPU 验收不支持 --gpu')
for variant in args.variants or ['cu118', 'cu126', 'cu130']:
    env_version = matrix['cpu_environment_version'] if variant == 'cpu' else matrix['environment_version']
    installation = (args.install_prefix / f'rx-lm-quant-v{version}-{env_version}-{variant}-linux-amd64').resolve(strict=True)
    manifest = json.loads((installation / 'manifest.json').read_text())
    command = ['docker', 'run', '--rm', '-i', '--network', 'none', '--read-only', '--tmpfs', '/tmp:rw,exec,size=2g',
               '--user', f'{os.getuid()}:{os.getgid()}', '-e', 'HOME=/tmp', '-e', 'USER=rx-quant-validator', '-e', 'LOGNAME=rx-quant-validator', '-e', 'PYTHONDONTWRITEBYTECODE=1',
               '--env-file', str(installation / 'docker.env'), '--mount', f'type=bind,src={installation},dst=/opt/rx-lm-quant,readonly']
    if args.gpu: command += ['--gpus', 'device=' + args.gpu_device]
    command += ['--entrypoint', 'python3', manifest['runtime']['image_id'], '-B', '-']
    code = (ROOT / 'scripts/release/verify_install.py').read_text()
    if variant == 'cpu':
        code += '''
assert (torch.tensor([2.]) * 3).item() == 6
for name in ('llama-quantize', 'llama-imatrix', 'llama-perplexity', 'llama-completion', 'llama-bench', 'reex-hw-convert'):
    result = subprocess.run([str(root / 'bin' / name), '--help'], env=env, capture_output=True, text=True)
    assert result.returncode in (0, 1), (name, result.returncode, result.stderr)
print('CPU and native tool smoke checks passed')
'''
    if args.gpu:
        code += '''
assert torch.cuda.is_available()
assert (torch.tensor([2.], device='cuda') * 3).item() == 6
for name in ('llama-quantize', 'llama-imatrix', 'llama-perplexity', 'llama-completion', 'llama-bench', 'reex-hw-convert'):
    result = subprocess.run([str(root / 'bin' / name), '--help'], env=env, capture_output=True, text=True)
    assert result.returncode in (0, 1), (name, result.returncode, result.stderr)
print('GPU and native tool smoke checks passed')
'''
    subprocess.run(command, input=code, text=True, check=True)
