"""Explicit, hash-bound decisions for assembling an unvalidated sync candidate."""
from __future__ import annotations

import hashlib
import copy
from pathlib import Path

import sync_official as sync
from sync_official_trial import MARKERS


def child(root: Path, name: str) -> Path:
    sync.safe_path(name)
    if '/' in name:
        raise ValueError('Expected a single directory name')
    path = root / name
    if path.is_symlink():
        raise ValueError(f'Symlink directory is not allowed: {path}')
    return path


def regular_file(root: Path, relative: str) -> Path:
    sync.safe_path(relative)
    sync.files.ensure_safe_ancestors(root, relative)
    path = root / relative
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Expected ordinary artifact file: {path}')
    return path


def check_content(data: bytes) -> None:
    if MARKERS.search(data):
        raise ValueError('Resolution contains suspected conflict markers')


def save_source(bundle: Path, data: bytes) -> tuple[str, str]:
    check_content(data)
    checksum = hashlib.sha256(data).hexdigest()
    relative = 'sources/' + checksum
    sources = child(bundle, 'sources')
    sources.mkdir(exist_ok=True)
    path = sources / checksum
    if path.exists() or path.is_symlink():
        if regular_file(bundle, relative).read_bytes() != data:
            raise ValueError('Existing resolution artifact differs from its hash')
    else:
        path.write_bytes(data)
    return relative, checksum


def load(bundle: Path, plan: dict) -> dict:
    decisions = sync.read_json(bundle / 'decisions.json')
    if decisions.get('schema_version') != 1 or decisions.get('plan_digest') != sync.digest(plan):
        raise ValueError('Resolution schema or plan digest mismatch')
    expected = {e['path'] for e in plan['entries'] if e['action'] == 'unresolved'}
    entries = decisions.get('entries')
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise ValueError('Invalid decision entries')
    paths = [e['path'] for e in entries]
    if len(paths) != len(set(paths)) or set(paths) != expected:
        raise ValueError('Decisions must cover exactly the unresolved paths')
    for entry in entries:
        if entry.get('action') not in ('pending', 'file', 'keep', 'delete'):
            raise ValueError('Invalid resolution action')
        if entry['action'] != 'pending' and not str(entry.get('reason', '')).strip():
            raise ValueError('Every resolution needs a rationale')
    adaptations = decisions.get('adaptations', [])
    if not isinstance(adaptations, list) or not all(isinstance(e, dict) for e in adaptations):
        raise ValueError('Invalid adaptations')
    known = {e['path']: e['expected'] for e in plan['entries']}
    seen = set(paths)
    for entry in adaptations:
        path = sync.safe_path(entry['path'])
        if path in seen:
            raise ValueError('Adaptations must not duplicate decisions or each other')
        seen.add(path)
        if entry.get('action') not in ('file', 'delete') or not str(entry.get('reason', '')).strip():
            raise ValueError('Adaptations require file/delete and a rationale')
        if 'before' not in entry or entry['before'] != known.get(path):
            raise ValueError(f'Adaptation preimage differs from frozen plan: {path}')
    return decisions


def save_decisions(bundle: Path, decisions: dict) -> None:
    sync.write_json(bundle / 'decisions.json', decisions)
    lines = ['# Resolution decisions (unvalidated)', '',
             f'Plan: `{decisions["plan_digest"]}`', '',
             '| Path | Decision | Rationale |', '| --- | --- | --- |']
    for entry in decisions['entries'] + decisions.get('adaptations', []):
        def escape(value):
            return str(value).replace('|', '&#124;').replace('\n', ' ').replace('`', '&#96;')
        lines.append(f'| `{escape(entry["path"])}` | {entry["action"]} | {escape(entry["reason"])} |')
    sync.files.atomic_write_text(bundle / 'decisions.md', '\n'.join(lines) + '\n')


def adapt(args, bundle: Path, plan: dict) -> None:
    if (bundle / 'execution.json').exists():
        raise ValueError('Bundle is frozen; use revise before adapting files')
    decisions = load(bundle, plan)
    path = sync.safe_path(args.path)
    if any(entry['path'] == path for entry in decisions['entries']):
        raise ValueError('Use resolve for an unresolved path')
    if not args.reason.strip():
        raise ValueError('A nonempty rationale is required')
    entries = decisions.setdefault('adaptations', [])
    prior = next((entry for entry in entries if entry['path'] == path), None)
    if args.action == 'drop':
        if prior is None or args.source is not None:
            raise ValueError('drop requires an existing adaptation and no --source')
        entries.remove(prior)
    else:
        before = next((e['expected'] for e in plan['entries'] if e['path'] == path), None)
        entry = {'path': path, 'action': args.action, 'before': before, 'reason': args.reason}
        if args.action == 'file':
            if args.source is None or args.source.is_symlink() or not args.source.is_file():
                raise ValueError('File adaptations require an ordinary --source file')
            source, checksum = save_source(bundle, args.source.read_bytes())
            entry.update(source=source, sha256=checksum, mode=args.mode)
        elif args.source is not None or before is None:
            raise ValueError('delete requires an existing planned file and no --source')
        if prior is not None:
            entries.remove(prior)
        entries.append(entry)
        entries.sort(key=lambda e: e['path'])
    decisions.setdefault('adaptation_log', []).append(
        {'path': path, 'action': args.action, 'reason': args.reason})
    save_decisions(bundle, decisions)
    print(f'Recorded adaptation {args.action}: {path}')


def revise(args, root: Path, bundle: Path, plan: dict) -> None:
    if not args.reason.strip():
        raise ValueError('A nonempty revision rationale is required')
    decisions = load(bundle, plan)
    freeze = bundle / 'execution.json'
    if freeze.exists() and sync.read_json(freeze).get('decisions_digest') != sync.digest(decisions):
        raise ValueError('Source bundle differs from its frozen decisions')
    sources = []
    for entry in decisions['entries'] + decisions.get('adaptations', []):
        if entry['action'] == 'file':
            data = regular_file(bundle, entry['source']).read_bytes()
            if hashlib.sha256(data).hexdigest() != entry['sha256']:
                raise ValueError(f'Source hash mismatch: {entry["path"]}')
            check_content(data)
            sources.append((entry['path'], data))
    target = child(root, args.new_bundle)
    target.mkdir(exist_ok=False)
    revision = copy.deepcopy(decisions)
    revision['parent'] = {'bundle': args.bundle, 'decisions_digest': sync.digest(decisions),
                          'reason': args.reason}
    by_path = {entry['path']: entry for entry in revision['entries'] + revision.get('adaptations', [])}
    for path, data in sources:
        relative, checksum = save_source(target, data)
        by_path[path].update(source=relative, sha256=checksum)
    save_decisions(target, revision)
    print(f'Revision ready: {target / "decisions.json"}')


def prepare(args, root: Path, bundle: Path, plan: dict) -> None:
    trial = child(root, args.trial_name)
    result = sync.read_json(trial / 'result.json')
    if result.get('status') != 'complete' or result.get('plan_digest') != sync.digest(plan):
        raise ValueError('A complete trial for this plan is required')
    by_path = {e['path']: e for e in plan['entries'] if e['action'] == 'unresolved'}
    items = result['results']
    if len(items) != len(by_path) or {e['path'] for e in items} != set(by_path):
        raise ValueError('Trial does not cover exactly the unresolved paths')
    bundle.mkdir(exist_ok=False)
    decisions = {'schema_version': 1, 'plan_digest': sync.digest(plan),
                 'trial_digest': sync.digest(result), 'trial_name': args.trial_name, 'entries': []}
    for item in items:
        original = by_path[item['path']]
        if item['inputs'] != {side: original[side] for side in ('base', 'internal', 'official')}:
            raise ValueError('Trial input fingerprints do not match plan')
        entry = {'path': item['path'], 'action': 'pending', 'reason': '', 'origin': item['status']}
        if item['status'] == 'text_clean':
            source = regular_file(trial, item['directory'] + '/' + item['artifacts']['output'])
            data = source.read_bytes()
            if hashlib.sha256(data).hexdigest() != item['output_sha256']:
                raise ValueError(f'Trial output hash mismatch: {item["path"]}')
            artifact, checksum = save_source(bundle, data)
            entry.update(action='file', source=artifact, sha256=checksum, mode=item['result_mode'],
                         reason='Text merge completed without conflicts; semantic validation remains required.')
        decisions['entries'].append(entry)
    save_decisions(bundle, decisions)
    print(f'Decisions: {bundle / "decisions.json"}; pending: '
          f'{sum(e["action"] == "pending" for e in decisions["entries"])}')


def record(args, bundle: Path, plan: dict) -> None:
    if (bundle / 'execution.json').exists():
        raise ValueError('Bundle is frozen for execution; create a new bundle for revised decisions')
    decisions = load(bundle, plan)
    path = sync.safe_path(args.path)
    entry = next((e for e in decisions['entries'] if e['path'] == path), None)
    if entry is None:
        raise ValueError('Only paths in the unresolved inventory can be resolved')
    if not args.reason.strip():
        raise ValueError('A nonempty rationale is required')
    replacement = {'path': path, 'action': args.action, 'reason': args.reason, 'origin': 'recorded'}
    if args.action == 'file':
        if args.source is None or args.source.is_symlink() or not args.source.is_file():
            raise ValueError('File resolutions require an ordinary --source file')
        artifact, checksum = save_source(bundle, args.source.read_bytes())
        replacement.update(source=artifact, sha256=checksum, mode=args.mode)
    elif args.source is not None:
        raise ValueError('--source is only valid for file resolutions')
    entry.clear()
    entry.update(replacement)
    save_decisions(bundle, decisions)
    print(f'Recorded {args.action}: {path}')


def assemble(bundle: Path, plan: dict, upstream: Path, internal: Path, before: dict) -> None:
    decisions = load(bundle, plan)
    pending = [e['path'] for e in decisions['entries'] if e['action'] == 'pending']
    if pending:
        raise ValueError(f'{len(pending)} unresolved decisions remain; candidate was not created')
    prefix = plan['versions']['subdir'] + '/'
    originals = {e['path']: e for e in plan['entries']}
    operations = {prefix + e['path']: dict(e) for e in plan['entries']
                  if e['action'] in ('copy', 'replace', 'delete')}
    imports = []
    for decision in decisions['entries'] + decisions.get('adaptations', []):
        original = originals.get(decision['path'], {'internal': None})
        value = original['internal']
        if decision['action'] == 'file':
            if decision.get('mode') not in ('100644', '100755'):
                raise ValueError('Resolved files must have a regular Git file mode')
            data = regular_file(bundle, decision['source']).read_bytes()
            if hashlib.sha256(data).hexdigest() != decision['sha256']:
                raise ValueError(f'Resolution source hash mismatch: {decision["path"]}')
            check_content(data)
            oid = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
            value = {'mode': decision['mode'], 'oid': oid}
            imports.append(data)
        elif decision['action'] == 'delete':
            value = None
        operations.pop(prefix + decision['path'], None)
        if value != original['internal']:
            operations[prefix + decision['path']] = {
                'path': decision['path'], 'internal': original['internal'], 'official': value,
                'action': 'delete' if value is None else 'replace' if original['internal'] else 'copy',
                'resolved': decision['action'] == 'file',
            }
    expected = dict(before)
    for path, entry in operations.items():
        if entry['official'] is None:
            expected.pop(path, None)
        else:
            expected[path] = entry['official']
    for path in expected:
        if any(parent.as_posix() in expected for parent in Path(path).parents):
            raise ValueError(f'Resolutions create a file/directory collision: {path}')
    # Directory/file migrations need an explicit directory-operation plan, not implicit cleanup.
    for path in operations:
        if any(parent.as_posix() in before for parent in Path(path).parents):
            raise ValueError(f'File-to-directory migration requires a separate plan: {path}')
        if operations[path]['official'] and any(p.startswith(path + '/') for p in before):
            raise ValueError(f'Directory-to-file migration requires a separate plan: {path}')
    execution = {'plan_digest': sync.digest(plan), 'decisions_digest': sync.digest(decisions),
                 'delete_paths': [p for p, e in operations.items() if e['official'] is None],
                 'expected_tree_digest': sync.digest(expected)}
    freeze = bundle / 'execution.json'
    if freeze.exists():
        if sync.read_json(freeze) != execution:
            raise ValueError('Frozen execution does not match decisions')
    else:
        sync.write_json(freeze, execution)
    for data in imports:
        sync.git(internal, 'hash-object', '-w', '--stdin', data=data)
    sync.execute_operations(bundle, plan, upstream, internal, before, operations,
                            complete_status='candidate_complete_unvalidated', unresolved=0)
    sync.files.atomic_write_text(bundle / 'report.md',
        '# Complete candidate (unvalidated)\n\n'
        f'Plan: `{sync.digest(plan)}`\n\nDecisions: `{sync.digest(decisions)}`\n\n'
        f'Resolved paths: {len(decisions["entries"])}\n\n'
        'All recorded decisions are applied. Build, semantic, quality, and acceptance gates have not run.\n')


def run(args) -> int:
    root = args.run_dir.resolve()
    with sync.locked(root):
        plan, upstream, internal, before = sync.checked_plan(root)
        bundle = child(root, args.bundle)
        if args.command == 'resolutions':
            prepare(args, root, bundle, plan)
        elif args.command == 'resolve':
            record(args, bundle, plan)
        elif args.command == 'adapt':
            adapt(args, bundle, plan)
        elif args.command == 'revise':
            revise(args, root, bundle, plan)
        else:
            try:
                assemble(bundle, plan, upstream, internal, before)
            except Exception as error:
                if bundle.is_dir():
                    sync.write_json(bundle / 'state.json', {'status': 'failed', 'error': str(error)})
                raise
    return 0
