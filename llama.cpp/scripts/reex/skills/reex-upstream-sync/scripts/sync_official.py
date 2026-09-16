#!/usr/bin/env python3
"""Plan committed vendor updates and apply them to an isolated worktree."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import sync_official_snapshot as files

SCHEMA = 1


def git(repo: Path, *args: str, data: bytes | None = None) -> bytes:
    result = subprocess.run(['git', '-C', str(repo), *args], input=data, capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors='replace').strip())
    return result.stdout


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                     separators=(',', ':')).encode()).hexdigest()


def write_json(path: Path, value: object) -> None:
    files.atomic_write_text(path, json.dumps(value, indent=2, ensure_ascii=True) + '\n')


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'Expected a JSON object: {path}')
    return value


def repo_root(path: Path) -> Path:
    root = Path(git(path, 'rev-parse', '--show-toplevel').decode().strip()).resolve()
    if git(root, 'rev-parse', '--show-object-format').strip() != b'sha1':
        raise ValueError('Only SHA-1 Git repositories are supported')
    return root


def resolve(repo: Path, ref: str) -> str:
    return git(repo, 'rev-parse', '--verify', '--end-of-options', ref + '^{commit}').decode().strip()


def safe_path(path: str) -> str:
    files.validate_relative_path(path)
    if path != path.strip() or any(p.lower() == '.git' for p in Path(path).parts):
        raise ValueError(f'Unsupported Git path: {path!r}')
    return path


def tree(repo: Path, ref: str) -> dict:
    result = {}
    for record in git(repo, 'ls-tree', '-rz', ref).split(b'\0'):
        if not record:
            continue
        metadata, raw_path = record.split(b'\t', 1)
        mode, kind, oid = metadata.decode().split()
        path = safe_path(raw_path.decode('utf-8'))
        if kind != 'blob' or mode not in ('100644', '100755', '120000'):
            raise ValueError(f'Unsupported Git entry: {path} ({mode} {kind})')
        result[path] = {'mode': mode, 'oid': oid}
    return result


def fingerprint(path: Path) -> dict:
    if path.is_symlink():
        data = os.fsencode(os.readlink(path))
        mode = '120000'
    elif path.is_file():
        details = path.stat()
        mode = '100755' if details.st_mode & 0o111 else '100644'
        hasher = hashlib.sha1(b'blob ' + str(details.st_size).encode() + b'\0')
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                hasher.update(chunk)
        return {'mode': mode, 'oid': hasher.hexdigest()}
    else:
        raise ValueError(f'Unsupported candidate entry: {path}')
    oid = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
    return {'mode': mode, 'oid': oid}


def disk_tree(root: Path) -> dict:
    result = {}

    def visit(directory: Path) -> None:
        for child in directory.iterdir():
            if directory == root and child.name == '.git':
                continue
            if child.is_symlink() or not child.is_dir():
                result[child.relative_to(root).as_posix()] = fingerprint(child)
            else:
                visit(child)
    visit(root)
    return result


@contextmanager
def locked(run: Path):
    with (run / 'run.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Another process owns this run') from None
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def outside(run: Path, repositories: list[Path]) -> None:
    for repo in repositories:
        if run == repo or repo in run.parents or run in repo.parents:
            raise ValueError('Run directory must be outside source repositories')


def build_plan(base: dict, official: dict, internal: dict, versions: dict) -> dict:
    paths = sorted(base.keys() | official.keys() | internal.keys())
    path_set = set(paths)
    structural = set()
    for path in paths:
        for parent in Path(path).parents:
            if parent.as_posix() in path_set:
                structural.update((path, parent.as_posix()))
    entries = []
    for path in paths:
        b, u, l = base.get(path), official.get(path), internal.get(path)
        if path in structural:
            category, reason = 'unresolved', 'path_structure'
        elif b == u == l:
            category, reason = 'keep', 'unchanged'
        elif u == l:
            category, reason = 'keep', 'both_same'
        elif b == l:
            category, reason = ('delete' if u is None else 'copy' if l is None else 'replace'), 'official_only'
        elif b == u:
            category, reason = 'keep', 'internal_only'
        else:
            category = 'unresolved'
            reason = ('add_add' if b is None else 'modify_delete' if u is None
                      else 'delete_modify' if l is None else 'modify_modify')
        entries.append({'path': path, 'action': category, 'reason': reason,
                        'base': b, 'official': u, 'internal': l,
                        'official_change': change_kind(b, u),
                        'internal_change': change_kind(b, l),
                        'expected': u if category in ('copy', 'replace', 'delete') else l})
    return {'schema_version': SCHEMA, 'versions': versions,
            'policy': 'all-committed-blobs-v1', 'entries': entries}


def change_kind(before: dict | None, after: dict | None) -> str:
    if before == after:
        return 'unchanged'
    if before is None:
        return 'added'
    if after is None:
        return 'deleted'
    if (before['mode'] == '120000') != (after['mode'] == '120000'):
        return 'type_changed'
    if before['oid'] == after['oid']:
        return 'mode_changed'
    return 'content_and_mode_changed' if before['mode'] != after['mode'] else 'content_changed'


def report(run: Path, plan: dict) -> None:
    counts = {}
    for entry in plan['entries']:
        counts[entry['action']] = counts.get(entry['action'], 0) + 1
    unresolved = [e for e in plan['entries'] if e['action'] == 'unresolved']
    write_json(run / 'unresolved.json', unresolved)
    text = '# Official synchronization candidate\n\n'
    text += f"Plan: `{digest(plan)}`\n\n"
    text += '\n'.join(f'- {key}: `{value}`' for key, value in plan['versions'].items()) + '\n\n'
    text += '\n'.join(f'- {key}: {value}' for key, value in sorted(counts.items()))
    text += '\n\nUnresolved paths retain the internal version. Mechanical completion is not validation or acceptance.\n'
    files.atomic_write_text(run / 'report.md', text)


def prepare(args) -> None:
    upstream, internal = repo_root(args.upstream_repo), repo_root(args.internal_repo)
    run = args.run_dir.resolve()
    outside(run, [upstream, internal])
    subdir = safe_path(args.subdir)
    base_ref = args.base
    if args.manifest:
        manifest = read_json(args.manifest)
        if manifest.get('schema_version') != SCHEMA or manifest.get('subdir') != subdir:
            raise ValueError('Unsupported or mismatched baseline manifest')
        base_ref = manifest['accepted_upstream']
        if not isinstance(base_ref, str) or not files.COMMIT_RE.fullmatch(base_ref):
            raise ValueError('Baseline manifest requires a full upstream commit SHA')
    base = resolve(upstream, base_ref)
    target = resolve(upstream, args.target)
    current = resolve(internal, args.internal_ref)
    ancestor = subprocess.run(['git', '-C', str(upstream), 'merge-base', '--is-ancestor', base, target])
    if ancestor.returncode:
        raise ValueError('Target is not a descendant of the accepted upstream base')
    versions = {'base': base, 'official': target, 'internal': current, 'subdir': subdir}
    full_internal = tree(internal, current)
    prefix = subdir + '/'
    internal_tree = {p[len(prefix):]: v for p, v in full_internal.items() if p.startswith(prefix)}
    if not internal_tree:
        raise ValueError('Internal subtree is empty or missing')
    plan = build_plan(tree(upstream, base), tree(upstream, target), internal_tree, versions)
    run.mkdir(parents=True, exist_ok=False)
    with locked(run):
        write_json(run / 'plan.json', plan)
        plan_id = digest(plan)
        write_json(run / 'delete.json', {
            'plan_digest': plan_id,
            'paths': [e['path'] for e in plan['entries'] if e['action'] == 'delete'],
        })
        write_json(run / 'run.json', {
            'plan_digest': plan_id,
            'upstream_repo': str(upstream),
            'internal_repo': str(internal),
            'tool_sha256': files.sha256(Path(__file__)),
            'file_operations_sha256': files.sha256(Path(files.__file__)),
        })
        write_json(run / 'state.json', {'plan_digest': plan_id, 'status': 'planned', 'applied': []})
        report(run, plan)
    print(f'Plan ready: {run / "report.md"}')


def load_run(run: Path) -> tuple[dict, dict]:
    plan = read_json(run / 'plan.json')
    context = read_json(run / 'run.json')
    if plan.get('schema_version') != SCHEMA or digest(plan) != context['plan_digest']:
        raise ValueError('Plan digest or schema mismatch')
    versions = plan.get('versions')
    entries = plan.get('entries')
    if not isinstance(versions, dict) or not isinstance(entries, list):
        raise ValueError('Invalid plan versions or entries')
    for label in ('base', 'official', 'internal'):
        ref = versions.get(label)
        if not isinstance(ref, str) or not files.COMMIT_RE.fullmatch(ref):
            raise ValueError(f'Plan requires a frozen {label} SHA')
    if not all(isinstance(entry, dict) for entry in entries):
        raise ValueError('Invalid plan entry')
    deletion = read_json(run / 'delete.json')
    expected = [e['path'] for e in plan['entries'] if e['action'] == 'delete']
    if deletion != {'plan_digest': digest(plan), 'paths': expected}:
        raise ValueError('Explicit deletion list does not match plan')
    return plan, context


def apply(args) -> None:
    run = args.run_dir.resolve()
    with locked(run):
        try:
            execute(run)
        except Exception as error:
            try:
                state = read_json(run / 'state.json')
            except (OSError, ValueError):
                state = {}
            state.update(status='failed', error=str(error))
            write_json(run / 'state.json', state)
            raise


def checked_plan(run: Path) -> tuple[dict, Path, Path, dict]:
    plan, context = load_run(run)
    upstream = repo_root(Path(context['upstream_repo']))
    internal = repo_root(Path(context['internal_repo']))
    outside(run, [upstream, internal])
    versions = plan['versions']
    prefix = safe_path(versions['subdir']) + '/'
    before = tree(internal, versions['internal'])
    local = {p[len(prefix):]: v for p, v in before.items() if p.startswith(prefix)}
    rebuilt = build_plan(tree(upstream, versions['base']), tree(upstream, versions['official']), local, versions)
    if rebuilt != plan:
        raise ValueError('Plan does not match frozen Git objects')
    return plan, upstream, internal, before


def execute(run: Path) -> None:
    plan, upstream, internal, before = checked_plan(run)
    operations = {plan['versions']['subdir'] + '/' + e['path']: e for e in plan['entries']
                  if e['action'] in ('copy', 'replace', 'delete')}
    execute_operations(run, plan, upstream, internal, before, operations)


def execute_operations(run: Path, plan: dict, upstream: Path, internal: Path,
                       before: dict, operations: dict, *, complete_status='mechanical_complete',
                       unresolved: int | None = None) -> None:
    versions = plan['versions']
    prefix = safe_path(versions['subdir']) + '/'
    candidate = run / 'candidate'
    state = {'plan_digest': digest(plan), 'status': 'applying', 'applied': []}
    if not candidate.exists():
        git(internal, '-c', 'core.hooksPath=/dev/null', 'worktree', 'add', '--detach', str(candidate), versions['internal'])
    check_candidate_identity(candidate, internal, versions['internal'])
    actual = disk_tree(candidate)
    for path in before.keys() | actual.keys() | operations.keys():
        current = actual.get(path)
        entry = operations.get(path)
        allowed = [entry['internal'], entry['official']] if entry else [before.get(path)]
        if current not in allowed:
            raise ValueError(f'Candidate content drift: {path}')
    write_json(run / 'state.json', state)
    apply_operations(run, candidate, upstream, internal, operations, state)
    expected = dict(before)
    for path, entry in operations.items():
        if entry['official'] is None:
            expected.pop(path, None)
        else:
            expected[path] = entry['official']
    if disk_tree(candidate) != expected:
        raise ValueError('Final candidate differs from expected tree')
    write_patch(run, candidate, internal, upstream, versions['internal'], operations)
    if disk_tree(candidate) != expected:
        raise ValueError('Candidate changed while generating the review patch')
    state['status'] = complete_status
    state['unresolved'] = (sum(e['action'] == 'unresolved' for e in plan['entries'])
                           if unresolved is None else unresolved)
    state['candidate_tree_digest'] = digest(expected)
    write_json(run / 'state.json', state)
    print(f'{complete_status}: {candidate}; unresolved: {state["unresolved"]}')


def check_candidate_identity(candidate: Path, internal: Path, commit: str) -> None:
    if candidate.is_symlink() or repo_root(candidate) != candidate:
        raise ValueError('Invalid candidate worktree')

    def common(path):
        return git(path, 'rev-parse', '--path-format=absolute', '--git-common-dir').strip()

    if common(candidate) != common(internal) or resolve(candidate, 'HEAD') != commit:
        raise ValueError('Candidate repository or HEAD drifted')
    branch = subprocess.run(['git', '-C', str(candidate), 'symbolic-ref', '-q', 'HEAD'], capture_output=True)
    if branch.returncode != 1:
        raise ValueError('Candidate must have a detached HEAD')


def apply_operations(run: Path, candidate: Path, upstream: Path, internal: Path,
                     operations: dict, state: dict) -> None:
    for path, entry in operations.items():
        destination = candidate / path
        files.ensure_safe_ancestors(candidate, path)
        current = fingerprint(destination) if files.path_lexists(destination) else None
        if current != entry['official']:
            if current != entry['internal']:
                raise ValueError(f'Candidate content drift: {path}')
            if entry['action'] == 'delete':
                destination.unlink()
            else:
                value = entry['official']
                source_repo = internal if entry.get('resolved') else upstream
                data = git(source_repo, 'cat-file', 'blob', value['oid'])
                blob_hash = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
                if blob_hash != value['oid']:
                    raise ValueError(f'Source object mismatch: {path}')
                source = run / 'source.tmp'
                source.unlink(missing_ok=True)
                try:
                    if value['mode'] == '120000':
                        source.symlink_to(os.fsdecode(data))
                    else:
                        source.write_bytes(data)
                        source.chmod(0o755 if value['mode'] == '100755' else 0o644)
                    files.atomic_copy(source, destination)
                finally:
                    source.unlink(missing_ok=True)
        state['applied'].append(entry['path'])
        write_json(run / 'state.json', state)


def write_patch(run: Path, candidate: Path, internal: Path, upstream: Path,
                internal_commit: str, operations: dict) -> None:
    # Build the review index from raw objects, including files ignored by Git.
    index = run / 'review.index'
    index.unlink(missing_ok=True)
    env = dict(os.environ, GIT_INDEX_FILE=str(index))
    try:
        subprocess.run(
            ['git', '-C', str(candidate), 'read-tree', internal_commit],
            env=env, check=True, capture_output=True,
        )
        records = []
        for path, entry in operations.items():
            value = entry['official']
            if value is None:
                records.append(f'0 {"0" * 40}\t{path}\0'.encode())
            else:
                source_repo = internal if entry.get('resolved') else upstream
                data = git(source_repo, 'cat-file', 'blob', value['oid'])
                oid = git(internal, 'hash-object', '-w', '--stdin', data=data).decode().strip()
                if oid != value['oid']:
                    raise ValueError(f'Review object mismatch: {path}')
                records.append(f'{value["mode"]} {oid}\t{path}\0'.encode())
        subprocess.run(
            ['git', '-C', str(candidate), 'update-index', '-z', '--index-info'],
            input=b''.join(records), env=env, check=True, capture_output=True,
        )
        patch = subprocess.run(
            ['git', '-C', str(candidate), 'diff', '--cached', '--binary',
             '--no-ext-diff', '--no-textconv', internal_commit],
            env=env, check=True, capture_output=True,
        ).stdout
        temporary = run / 'candidate.patch.tmp'
        with temporary.open('wb') as stream:
            stream.write(patch)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, run / 'candidate.patch')
    finally:
        index.unlink(missing_ok=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare_parser = commands.add_parser('plan')
    prepare_parser.add_argument('--upstream-repo', type=Path, required=True)
    prepare_parser.add_argument('--internal-repo', type=Path, required=True)
    base = prepare_parser.add_mutually_exclusive_group(required=True)
    base.add_argument('--base')
    base.add_argument('--manifest', type=Path)
    prepare_parser.add_argument('--target', required=True)
    prepare_parser.add_argument('--internal-ref', default='HEAD')
    prepare_parser.add_argument('--subdir', default='llama.cpp')
    prepare_parser.add_argument('--run-dir', type=Path, required=True)
    apply_parser = commands.add_parser('apply')
    apply_parser.add_argument('--run-dir', type=Path, required=True)
    trial_parser = commands.add_parser('trial', help='Try text merges without changing the plan or candidate')
    trial_parser.add_argument('--run-dir', type=Path, required=True)
    trial_parser.add_argument('--output-name', default='trial', help='New report directory name inside the run')
    bundle_parser = commands.add_parser('resolutions', help='Prepare explicit resolution decisions from a trial')
    bundle_parser.add_argument('--run-dir', type=Path, required=True)
    bundle_parser.add_argument('--trial-name', default='trial')
    bundle_parser.add_argument('--bundle', default='resolutions')
    resolve_parser = commands.add_parser('resolve', help='Record one resolution with its rationale')
    resolve_parser.add_argument('--run-dir', type=Path, required=True)
    resolve_parser.add_argument('--bundle', default='resolutions')
    resolve_parser.add_argument('--path', required=True)
    resolve_parser.add_argument('--action', choices=['file', 'keep', 'delete'], required=True)
    resolve_parser.add_argument('--source', type=Path)
    resolve_parser.add_argument('--mode', choices=['100644', '100755'], default='100644')
    resolve_parser.add_argument('--reason', required=True)
    assemble_parser = commands.add_parser('assemble', help='Build a complete, unvalidated candidate')
    assemble_parser.add_argument('--run-dir', type=Path, required=True)
    assemble_parser.add_argument('--bundle', default='resolutions')
    adapt_parser = commands.add_parser('adapt', help='Record an explicit change outside the unresolved paths')
    adapt_parser.add_argument('--run-dir', type=Path, required=True)
    adapt_parser.add_argument('--bundle', default='resolutions')
    adapt_parser.add_argument('--path', required=True)
    adapt_parser.add_argument('--action', choices=['file', 'delete', 'drop'], required=True)
    adapt_parser.add_argument('--source', type=Path)
    adapt_parser.add_argument('--mode', choices=['100644', '100755'], default='100644')
    adapt_parser.add_argument('--reason', required=True)
    revise_parser = commands.add_parser('revise', help='Copy decisions and sources to a new mutable bundle')
    revise_parser.add_argument('--run-dir', type=Path, required=True)
    revise_parser.add_argument('--bundle', default='resolutions')
    revise_parser.add_argument('--new-bundle', required=True)
    revise_parser.add_argument('--reason', required=True)
    validate_parser = commands.add_parser('validate', help='Run explicit checks bound to an assembled candidate')
    validate_parser.add_argument('--run-dir', type=Path, required=True)
    validate_parser.add_argument('--bundle', default='resolutions')
    validate_parser.add_argument('--config', type=Path, required=True)
    validate_parser.add_argument('--output-name', default='validation')
    import sync_official_regression
    import sync_official_lifecycle
    sync_official_regression.add_commands(commands)
    sync_official_lifecycle.add_commands(commands)
    args = parser.parse_args(argv)
    try:
        if args.command in ('baseline', 'regression-config'):
            return sync_official_regression.run(args)
        if args.command in ('accept', 'deliver', 'finalize', 'status'):
            return sync_official_lifecycle.run(args)
        if args.command == 'trial':
            import sync_official_trial
            return sync_official_trial.run(args)
        if args.command == 'validate':
            import sync_official_validation
            return sync_official_validation.run(args)
        if args.command in ('resolutions', 'resolve', 'assemble', 'adapt', 'revise'):
            import sync_official_resolutions
            return sync_official_resolutions.run(args)
        (prepare if args.command == 'plan' else apply)(args)
        return 0
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f'Error: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
