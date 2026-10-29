"""Read-only three-way text merge trials for a frozen synchronization plan."""
from __future__ import annotations

import difflib
import fnmatch
import hashlib
from pathlib import Path
import re
import subprocess

import sync_official as sync

MARKER_SIZE = 32
MARKERS = re.compile(rb'^(?:<{7,}|\|{7,}|={7,}|>{7,})(?:[ \t][^\r\n]*)?\r?$', re.MULTILINE)
RISK_PATHS = {
    'cuda_dispatch_or_kernel': ('ggml/src/ggml-cuda/*',),
    'types_or_abi': ('ggml/include/*', 'include/llama.h', 'gguf-py/gguf/constants.py'),
    'kv_or_memory': ('src/llama-kv-*', 'src/llama-memory*'),
    'graph_or_model': ('src/llama-graph*', 'src/models/*', 'src/llama-model*'),
    'conversion_or_vision': ('conversion/*', 'convert_hf_to_gguf.py', 'tools/mtmd/*'),
    'build': ('CMakeLists.txt', '*/CMakeLists.txt', '*.cmake'),
}


def text_content(data: bytes) -> str | None:
    if b'\0' in data:
        return None
    try:
        return data.decode('utf-8')
    except UnicodeDecodeError:
        return None


def conflict_ranges(data: bytes) -> list[dict]:
    ranges = []
    current = None
    for number, line in enumerate(data.splitlines(), 1):
        if line.startswith(b'<' * MARKER_SIZE + b' '):
            current = {'start': number}
        elif current is not None and line.startswith(b'|' * MARKER_SIZE + b' '):
            current['base'] = number
        elif current is not None and line == b'=' * MARKER_SIZE:
            current['separator'] = number
        elif current is not None and line.startswith(b'>' * MARKER_SIZE + b' '):
            current['end'] = number
            ranges.append(current)
            current = None
    return ranges


def trial_entry(entry: dict, directory: Path, upstream: Path, internal: Path, versions: dict) -> dict:
    directory.mkdir()
    result = {
        'path': entry['path'], 'reason': entry['reason'], 'status': 'not_attempted',
        'review_required': True,
        'risk_domains': [domain for domain, patterns in RISK_PATHS.items()
                         if any(fnmatch.fnmatchcase(entry['path'], p) for p in patterns)],
        'inputs': {side: entry[side] for side in ('base', 'internal', 'official')},
        'artifacts': {},
    }
    contents = {}
    decoded = {}
    for side in ('base', 'internal', 'official'):
        value = entry[side]
        if value is None:
            continue
        repo = internal if side == 'internal' else upstream
        data = sync.git(repo, 'cat-file', 'blob', value['oid'])
        oid = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        if oid != value['oid']:
            raise ValueError(f'Source object mismatch: {entry["path"]} ({side})')
        # Even symlink inputs are stored as ordinary files; never follow them.
        (directory / side).write_bytes(data)
        result['artifacts'][side] = side
        contents[side] = data
        decoded[side] = text_content(data)
    for side in ('internal', 'official'):
        before, after = decoded.get('base', ''), decoded.get(side, '')
        if before is not None and after is not None:
            patch_name = f'base-to-{side}.diff'
            diff = difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                        fromfile='base', tofile=side)
            rendered = ''.join(line if line.endswith('\n') else line + '\n\\ No newline at end of file\n'
                               for line in diff)
            (directory / patch_name).write_text(rendered, encoding='utf-8')
            result['artifacts'][f'{side}_diff'] = patch_name
    history = sync.git(upstream, '--literal-pathspecs', 'log', '--format=%H %s',
                       f'{versions["base"]}..{versions["official"]}', '--', entry['path'])
    (directory / 'upstream-commits.txt').write_bytes(history)
    result['artifacts']['upstream_commits'] = 'upstream-commits.txt'

    if entry['reason'] != 'modify_modify':
        result['status'] = 'structural_conflict'
        return result
    if any(entry[side]['mode'] not in ('100644', '100755') for side in contents):
        result['status'] = 'unsupported_type'
        return result
    if any(text is None for text in decoded.values()):
        result['status'] = 'non_text'
        return result
    if any(MARKERS.search(data) for data in contents.values()):
        result['status'] = 'existing_markers'
        return result
    base_mode, local_mode, official_mode = (entry[side]['mode'] for side in ('base', 'internal', 'official'))
    result['result_mode'] = official_mode if local_mode == base_mode else local_mode
    try:
        process = subprocess.run(
            ['git', '-c', 'merge.conflictStyle=diff3', 'merge-file', '--stdout', '--diff3',
             f'--marker-size={MARKER_SIZE}', '-L', 'INTERNAL', '-L', 'BASE', '-L', 'OFFICIAL',
             'internal', 'base', 'official'],
            cwd=directory, capture_output=True, timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        result.update(status='tool_error', error=str(error))
        return result
    result['returncode'] = process.returncode
    (directory / 'merge.stderr').write_bytes(process.stderr)
    result['artifacts']['stderr'] = 'merge.stderr'
    # Git caps conflict counts at 127; negative errors become 255 on POSIX.
    if not 0 <= process.returncode <= 127:
        result.update(status='tool_error', error=process.stderr.decode(errors='replace'))
        return result
    ranges = conflict_ranges(process.stdout)
    if (process.returncode != min(len(ranges), 127)
            or any(set(block) != {'start', 'base', 'separator', 'end'} for block in ranges)):
        result.update(status='tool_error', error='Merge exit status disagrees with conflict markers')
        return result
    output = 'merged' if process.returncode == 0 else 'conflicted'
    (directory / output).write_bytes(process.stdout)
    result['artifacts']['output'] = output
    result['output_sha256'] = hashlib.sha256(process.stdout).hexdigest()
    result['conflicts'] = ranges
    result['status'] = 'text_clean' if process.returncode == 0 else 'text_conflict'
    return result


def run(args) -> int:
    run_dir = args.run_dir.resolve()
    name = sync.safe_path(args.output_name)
    if '/' in name:
        raise ValueError('Trial output name must be a single directory name')
    with sync.locked(run_dir):
        plan, upstream, internal, _ = sync.checked_plan(run_dir)
        output = run_dir / name
        output.mkdir(exist_ok=False)
        state = {'schema_version': 1, 'plan_digest': sync.digest(plan), 'status': 'running',
                 'git_version': sync.git(upstream, '--version').decode().strip(),
                 'tool_sha256': sync.files.sha256(Path(__file__)),
                 'versions': plan['versions'], 'results': []}
        sync.write_json(output / 'result.json', state)
        try:
            for entry in plan['entries']:
                if entry['action'] != 'unresolved':
                    continue
                item_name = f'{len(state["results"]) + 1:04d}'
                result = trial_entry(entry, output / item_name, upstream, internal, plan['versions'])
                result['directory'] = item_name
                state['results'].append(result)
                sync.write_json(output / 'result.json', state)
            counts = {}
            for result in state['results']:
                counts[result['status']] = counts.get(result['status'], 0) + 1
            state['counts'] = counts
            state['status'] = 'failed' if counts.get('tool_error') else 'complete'
            sync.write_json(output / 'result.json', state)
            lines = ['# Text merge trial', '', f'Plan: `{sync.digest(plan)}`', '',
                     'Text-clean results still require semantic review and validation.',
                     'This trial does not modify the plan, candidate, or accepted baseline.', '']
            lines += [f'- {key}: {value}' for key, value in sorted(counts.items())]
            lines += ['', '| Path | Result | Conflicts | Risk domains | Evidence |',
                      '| --- | --- | ---: | --- | --- |']
            for result in state['results']:
                path = result['path'].replace('|', '&#124;').replace('`', '&#96;')
                risks = ', '.join(result['risk_domains']) or 'general review'
                evidence = result['directory'] + '/' + result['artifacts'].get('output', 'upstream-commits.txt')
                lines.append(f'| `{path}` | {result["status"]} | {len(result.get("conflicts", []))} | {risks} | [open]({evidence}) |')
            sync.files.atomic_write_text(output / 'report.md', '\n'.join(lines) + '\n')
        except Exception as error:
            state.update(status='failed', error=str(error))
            sync.write_json(output / 'result.json', state)
            raise
    print(f'Trial report: {output / "report.md"}; counts: {counts}')
    return 2 if state['status'] == 'failed' else 0
