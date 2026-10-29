"""Run explicit validation commands against a frozen, assembled candidate."""
from __future__ import annotations

from datetime import datetime, timezone
import math
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import time

import sync_official as sync
import sync_official_resolutions as resolutions


NAME = re.compile(r'^[A-Za-z0-9_-]+$')


def check_config(config: dict) -> None:
    checks = config.get('checks')
    if config.get('schema_version') != 1 or not isinstance(checks, list) or not checks:
        raise ValueError('Validation config requires schema_version=1 and nonempty checks')
    seen = set()
    for check in checks:
        if not isinstance(check, dict) or not isinstance(check.get('id'), str) or not NAME.fullmatch(check['id']):
            raise ValueError('Each check needs a simple unique id')
        if check['id'] in seen:
            raise ValueError('Duplicate validation check id')
        dependencies = check.get('depends_on', [])
        if (not isinstance(dependencies, list) or not all(isinstance(x, str) and x in seen for x in dependencies)
                or len(set(dependencies)) != len(dependencies)):
            raise ValueError('depends_on must name distinct earlier checks (no forward references or cycles)')
        seen.add(check['id'])
        artifacts = check.get('artifacts', [])
        if not isinstance(artifacts, list) or not all(isinstance(x, str) and x for x in artifacts):
            raise ValueError('artifacts must contain output paths')
        if not isinstance(check.get('required', True), bool):
            raise ValueError('required must be boolean')
        skip = check.get('skip_reason')
        if skip is not None and (not isinstance(skip, str) or not skip.strip()):
            raise ValueError('skip_reason must be a nonempty string')
        argv = check.get('argv')
        if skip is None and (not isinstance(argv, list) or not argv
                             or not all(isinstance(s, str) and s and '\0' not in s for s in argv)):
            raise ValueError('Each runnable check needs a nonempty argv array')
        timeout = check.get('timeout_seconds', 300)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('timeout_seconds must be finite and positive')
        if check.get('cwd', 'output') not in ('output', 'candidate', 'subtree'):
            raise ValueError('cwd must be output, candidate, or subtree')
        env = check.get('env', {})
        if not isinstance(env, dict) or not all(isinstance(k, str) and k and '=' not in k and '\0' not in k
                                              and isinstance(v, str) and '\0' not in v for k, v in env.items()):
            raise ValueError('env must map valid names to strings')
        requires = check.get('requires', [])
        if not isinstance(requires, list) or not all(isinstance(s, str) and s for s in requires):
            raise ValueError('requires must contain resource paths')
    if not any(check.get('required', True) for check in checks):
        raise ValueError('At least one required check is needed')
    inputs = config.get('inputs', [])
    if not isinstance(inputs, list):
        raise ValueError('inputs must be a list')
    for item in inputs:
        if (not isinstance(item, dict) or not isinstance(item.get('path'), str)
                or not isinstance(item.get('sha256'), str)
                or not re.fullmatch('[0-9a-f]{64}', item['sha256'])):
            raise ValueError('Pinned inputs need path and SHA256')


def expand(value: str, paths: dict[str, Path]) -> str:
    # Literal replacement preserves braces in Python code and other command arguments.
    for name, path in paths.items():
        value = value.replace('{' + name + '}', str(path))
    return value


def resource_path(value: str, paths: dict[str, Path]) -> Path:
    path = Path(expand(value, paths))
    return path if path.is_absolute() else paths['output'] / path


def check_binding(bundle: Path, plan: dict, internal: Path, binding: dict) -> None:
    decisions = resolutions.load(bundle, plan)
    execution = sync.read_json(bundle / 'execution.json')
    state = sync.read_json(bundle / 'state.json')
    if (sync.digest(decisions) != binding['decisions_digest']
            or sync.digest(execution) != binding['execution_digest']
            or execution.get('decisions_digest') != binding['decisions_digest']
            or execution.get('plan_digest') != sync.digest(plan)
            or state.get('status') != 'candidate_complete_unvalidated'
            or state.get('candidate_tree_digest') != binding['candidate_tree_digest']):
        raise ValueError('Candidate execution or decisions binding changed')
    candidate = resolutions.child(bundle, 'candidate')
    sync.check_candidate_identity(candidate, internal, plan['versions']['internal'])
    if sync.digest(sync.disk_tree(candidate)) != binding['candidate_tree_digest']:
        raise ValueError('Candidate content drift during validation')


def stop_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def execute_check(check: dict, output: Path, paths: dict, previous=None) -> dict:
    result = {'id': check['id'], 'required': check.get('required', True), 'status': 'running'}
    statuses = {item['id']: item['status'] for item in (previous or [])}
    blocked = [name for name in check.get('depends_on', []) if statuses.get(name) != 'passed']
    if blocked:
        return dict(result, status='blocked', reason='Prerequisite did not pass', dependencies=blocked)
    if check.get('skip_reason'):
        return dict(result, status='skipped', reason=check['skip_reason'])
    missing = [str(resource_path(p, paths)) for p in check.get('requires', [])
               if not resource_path(p, paths).exists()]
    if missing:
        return dict(result, status='skipped', reason='Missing required resources', missing=missing)
    argv = [expand(value, paths) for value in check['argv']]
    cwd = paths[check.get('cwd', 'output')]
    env_values = {key: expand(value, paths) for key, value in check.get('env', {}).items()}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env.update(env_values)
    result.update(argv=argv, cwd=str(cwd), env=env_values,
                  timeout_seconds=check.get('timeout_seconds', 300),
                  stdout=check['id'] + '.stdout.log', stderr=check['id'] + '.stderr.log')
    start = time.monotonic()
    with (output / result['stdout']).open('wb') as stdout, (output / result['stderr']).open('wb') as stderr:
        try:
            process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
        except OSError as error:
            return dict(result, status='error', reason=str(error), duration_seconds=time.monotonic() - start)
        try:
            code = process.wait(timeout=result['timeout_seconds'])
            result.update(returncode=code, status='passed' if code == 0 else 'failed')
        except subprocess.TimeoutExpired:
            stop_group(process)
            result.update(status='timeout', reason='Command exceeded timeout')
        except BaseException:
            stop_group(process)
            raise
    result['duration_seconds'] = time.monotonic() - start
    result['stdout_sha256'] = sync.files.sha256(output / result['stdout'])
    result['stderr_sha256'] = sync.files.sha256(output / result['stderr'])
    result['artifacts'] = []
    for value in check.get('artifacts', []):
        path = resource_path(value, paths).resolve()
        if not path.is_relative_to(output.resolve()):
            raise ValueError('Check artifacts must be inside its validation output')
        if path.is_file():
            result['artifacts'].append({'path': str(path), 'sha256': sync.files.sha256(path)})
        elif result['status'] == 'passed':
            result.update(status='failed', reason=f'Missing output artifact: {path}')
    return result


def verify_evidence(output: Path) -> tuple[dict, dict]:
    state = sync.read_json(output / 'result.json')
    config = sync.read_json(output / 'config.json')
    check_config(config)
    if state['config_digest'] != sync.digest(config) or state.get('error'):
        raise ValueError('Validation config changed or validation infrastructure failed')
    if [r['id'] for r in state['results']] != [c['id'] for c in config['checks']]:
        raise ValueError('Validation checks are incomplete')
    for result in state['results']:
        for stream in ('stdout', 'stderr'):
            if stream + '_sha256' in result:
                path = output / result[stream]
                if not path.is_file() or sync.files.sha256(path) != result[stream + '_sha256']:
                    raise ValueError(f'Validation log changed: {path}')
        for item in result.get('artifacts', []):
            verify_file(item)
    for item in state.get('inputs', []):
        verify_file(item)
    return state, config


def verify_file(item):
    path = Path(item['path'])
    if not path.is_file() or sync.files.sha256(path) != item['sha256']:
        raise ValueError(f'Evidence missing or changed: {path}')


def suite(config, output, paths, state, guard, final_guard=lambda: None):
    check_config(config)
    output.mkdir(exist_ok=False)
    state.update(schema_version=1, status='running', config_digest=sync.digest(config),
                 started_at=datetime.now(timezone.utc).isoformat(), results=[],
                 tool_sha256=sync.files.sha256(Path(__file__)),
                 environment={'platform': platform.platform(), 'python': platform.python_version()})
    sync.write_json(output / 'config.json', config)
    sync.write_json(output / 'result.json', state)
    try:
        state['inputs'] = [{'path': str(resource_path(item['path'], paths)), 'sha256': item['sha256']}
                           for item in config.get('inputs', [])]
        for item in state['inputs']:
            verify_file(item)
        for check in config['checks']:
            guard()
            state['active_check'] = check['id']
            sync.write_json(output / 'result.json', state)
            state['results'].append(execute_check(check, output, paths, state['results']))
            sync.write_json(output / 'result.json', state)
            guard()
        for item in state['inputs']:
            # Keep the established diagnostic for callers of schema 1.
            try:
                verify_file(item)
            except ValueError as error:
                raise ValueError(f'Pinned validation input changed: {item["path"]}') from error
        final_guard()
        statuses = {result['status'] for result in state['results']}
        if statuses & {'failed', 'error', 'timeout'}:
            state['status'] = 'failed'
        elif any(r['required'] and r['status'] != 'passed' for r in state['results']):
            state['status'] = 'incomplete'
        else:
            state['status'] = 'passed'
    except BaseException as error:
        state.update(status='failed', error=str(error))
        raise
    finally:
        state.pop('active_check', None)
        state['finished_at'] = datetime.now(timezone.utc).isoformat()
        sync.write_json(output / 'result.json', state)
        lines = ['# Validation', '', f'Status: **{state["status"]}**', '',
                 f'Config: `{state["config_digest"]}`', '',
                 'This result covers only the configured checks. It does not authorize acceptance.', '',
                 '| Check | Required | Status | Logs |', '| --- | --- | --- | --- |']
        for result in state['results']:
            logs = (f'[stdout]({result["stdout"]}) / [stderr]({result["stderr"]})'
                    if 'stdout' in result else result.get('reason', ''))
            lines.append(f'| {result["id"]} | {result["required"]} | {result["status"]} | {logs} |')
        if state.get('error'):
            lines += ['', str(state['error'])]
        sync.files.atomic_write_text(output / 'report.md', '\n'.join(lines) + '\n')
    return 0 if state['status'] == 'passed' else 2


def run(args) -> int:
    root = args.run_dir.resolve()
    with sync.locked(root):
        plan, _, internal, _ = sync.checked_plan(root)
        bundle = resolutions.child(root, args.bundle)
        decisions = resolutions.load(bundle, plan)
        execution = sync.read_json(bundle / 'execution.json')
        binding = {'plan_digest': sync.digest(plan), 'decisions_digest': sync.digest(decisions),
                   'execution_digest': sync.digest(execution),
                   'candidate_tree_digest': execution['expected_tree_digest']}
        check_binding(bundle, plan, internal, binding)
        config = sync.read_json(args.config)
        check_config(config)
        output = resolutions.child(bundle, args.output_name)
        paths = {'candidate': bundle / 'candidate',
                 'subtree': bundle / 'candidate' / plan['versions']['subdir'],
                 'output': output, 'bundle': bundle}
        state = dict(binding)
        if 'regression' in config:
            import sync_official_regression as regression
            regression.verify_profile(config, plan['versions']['internal'], plan['versions']['subdir'])
        code = suite(config, output, paths, state,
                     lambda: check_binding(bundle, plan, internal, binding),
                     lambda: regression.verify_environment(config) if 'regression' in config else None)
    print(f'Validation {state["status"]}: {output / "report.md"}')
    return code
