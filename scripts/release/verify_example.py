#!/usr/bin/env python3
"""Run real-model quantization and PPL through an installed application bundle."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('variants', nargs='*', choices=['cu118', 'cu126', 'cu130', 'cpu'])
parser.add_argument('--install-prefix', type=Path, default=ROOT / '.release/installed')
parser.add_argument('--model', required=True, type=Path)
parser.add_argument('--calibration', required=True, type=Path)
parser.add_argument('--eval', dest='evaluation', required=True, type=Path)
parser.add_argument('--output-dir', required=True, type=Path)
parser.add_argument('--methods', nargs='+', choices=['basic-quantization', 'gptq', 'awq', 'smoothquant', 'spinquant'], default=['basic-quantization', 'gptq', 'awq', 'smoothquant', 'spinquant'])
parser.add_argument('--gpu-device', default='0')
parser.add_argument('--samples', type=int, default=8)
parser.add_argument('--sequence-length', type=int, default=128)
parser.add_argument('--context', type=int, default=128)
parser.add_argument('--chunks', type=int, default=1)
parser.add_argument('--max-ppl-ratio', type=float, default=10.0, help='拒绝超过基线此倍数的灾难性 PPL 退化；非正式精度门槛')
args = parser.parse_intermixed_args()
version = (ROOT / 'VERSION').read_text().strip()
matrix = json.loads((ROOT / 'docker/variants.json').read_text())
model = args.model.resolve(strict=True)
calibration = args.calibration.resolve(strict=True)
evaluation = args.evaluation.resolve(strict=True)
for variant in args.variants or ['cu118', 'cu126', 'cu130']:
    env_version = matrix['cpu_environment_version'] if variant == 'cpu' else matrix['environment_version']
    if variant == 'cpu' and any(method != 'basic-quantization' for method in args.methods):
        parser.error('CPU 示例验收请指定 --methods basic-quantization')
    install = (args.install_prefix / f'rx-lm-quant-v{version}-{env_version}-{variant}-linux-amd64').resolve(strict=True)
    manifest = json.loads((install / 'manifest.json').read_text())
    for method in args.methods:
        output = (args.output_dir / variant / method).resolve()
        output.mkdir(parents=True, exist_ok=True)
        config = {'model': '/model', 'quant': {'method': method, 'format': 'Q4_0_64',
                  'calibration': '/data/eval.txt' if method == 'basic-quantization' else '/data/calibration.jsonl'},
                  'eval': {'dataset': '/data/eval.txt', 'context': args.context, 'chunks': args.chunks}, 'output': '/output/run',
                  'advanced': {'imatrix_chunks': 1} if method == 'basic-quantization' else {'calibration_samples': args.samples, 'calibration_sequence_length': args.sequence_length}}
        (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        command = ['docker', 'run', '--rm', '--network', 'none', '--read-only', '--tmpfs', '/tmp:rw,exec,size=4g',
                   '--shm-size=2g', '--user', f'{os.getuid()}:{os.getgid()}',
                   '-e', 'HOME=/tmp', '-e', 'USER=rx-quant-validator', '-e', 'LOGNAME=rx-quant-validator', '-e', 'PYTHONDONTWRITEBYTECODE=1', '-e', 'OMP_NUM_THREADS=8', '-e', 'MKL_NUM_THREADS=8',
                   '-e', 'HF_HUB_OFFLINE=1', '-e', 'TRANSFORMERS_OFFLINE=1', '--env-file', str(install / 'docker.env')]
        if variant != 'cpu': command += ['--gpus', 'device=' + args.gpu_device]
        for group in sorted({model.stat().st_gid, calibration.stat().st_gid, evaluation.stat().st_gid}): command += ['--group-add', str(group)]
        for source, target, readonly in [(install, '/opt/rx-lm-quant', True), (model, '/model', True),
                                         (calibration, '/data/calibration.jsonl', True), (evaluation, '/data/eval.txt', True), (output, '/output', False)]:
            command += ['--mount', f'type=bind,src={source},dst={target}' + (',readonly' if readonly else '')]
        command += ['--entrypoint', 'rx-lm-quant', manifest['runtime']['image_id'], '/output/config.json']
        print(f'Running {variant} {method}: {output}', flush=True)
        with (output / 'verify.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        reports = sorted((output / 'run/executions').glob('*/reports/manifest.json'))
        if not reports: raise RuntimeError('Missing execution manifest')
        document = json.loads(reports[-1].read_text())
        failed = [stage for stage in document['stages'] if stage['exit_code'] not in (0, None)]
        if failed: raise RuntimeError(f'Failed stages: {failed}')
        evaluations = {stage['name']: stage['extra']['perplexity']['ppl'] for stage in document['stages']
                       if stage['name'] in ('perplexity_baseline', 'perplexity_quantized')}
        if len(evaluations) != 2 or not all(math.isfinite(value) and value > 0 for value in evaluations.values()):
            raise RuntimeError(f'Invalid PPL results: {evaluations}')
        ratio = evaluations['perplexity_quantized'] / evaluations['perplexity_baseline']
        if ratio > args.max_ppl_ratio:
            raise RuntimeError(f'PPL sanity check failed: ratio={ratio:.2f}, limit={args.max_ppl_ratio}')
        artifact = document['outputs']['quantized_gguf']
        host_artifact = output / Path(artifact['path']).relative_to('/output')
        if host_artifact.stat().st_size != artifact['size_bytes']:
            raise RuntimeError('Quantized GGUF does not match the output manifest')
        (output / 'verification.json').write_text(json.dumps({'variant': variant, 'method': method,
             'runtime_image_id': manifest['runtime']['image_id'], 'application_source_sha256': manifest['wheel_source_sha256'],
             'samples': args.samples if method != 'basic-quantization' else None, 'sequence_length': args.sequence_length,
             'ppl': evaluations, 'quantized_gguf': artifact, 'status': 'passed'}, indent=2) + '\n')
        print(f'Passed {variant} {method}: {reports[-1]}', flush=True)
