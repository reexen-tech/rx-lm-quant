"""Evidence-bound acceptance, checked delivery, documentation finalization and live status."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile

import compare_sync_metrics as metrics
import sync_official as sync
import sync_official_resolutions as resolutions
import sync_official_validation as validation


def stamp():
    return datetime.now(timezone.utc).isoformat()


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def artifact(path):
    return {'path': str(path.resolve()), 'sha256': sync.files.sha256(path)}


def context(args):
    root = args.run_dir.resolve()
    plan, _, repo, _ = sync.checked_plan(root)
    bundle = resolutions.child(root, args.bundle)
    output = resolutions.child(bundle, args.validation)
    return root, plan, repo, bundle, output


def metric_reports(state):
    reports = {}
    for check in state['results']:
        for item in check.get('artifacts', []):
            path = Path(item['path'])
            if path.name != 'result.json':
                continue
            report = sync.read_json(path)
            if report.get('schema_version') == 2 and 'metrics' in report:
                for log in report['logs'].values():
                    validation.verify_file(log)
                values = {name: metrics.metric(Path(log['path']).read_text(), 'kl' if name == 'after_kl' else 'ppl')
                          for name, log in report['logs'].items()}
                computed = metrics.compare({'ppl': values['before_ppl']},
                    {'ppl': values['after_ppl'], 'kl': values['after_kl']},
                    metrics.number(str(report['metrics']['ppl']['max_increase_percent'])),
                    metrics.number(str(report['metrics']['kl']['max_kl'])))
                computed = json.loads(json.dumps(computed, default=metrics.json_number))
                if any(report[key] != computed[key] for key in ('status', 'metrics')):
                    raise ValueError('Metric report does not match its pinned logs')
                reports[check['id']] = report
    return reports


def acceptance_record(state, config, output, reason, exception=None):
    if not nonempty(reason):
        raise ValueError('Acceptance requires a scope/coverage review reason')
    reports = metric_reports(state)
    binding = {key: state[key] for key in ('candidate_tree_digest', 'config_digest', 'plan_digest',
                                         'decisions_digest', 'execution_digest')}
    binding['result_sha256'] = sync.files.sha256(output / 'result.json')
    waived = set()
    if exception is not None:
        if (exception.get('schema_version') != 1 or exception.get('binding') != binding
                or not nonempty(exception.get('authorization')) or not nonempty(exception.get('rationale'))
                or not exception.get('evidence')):
            raise ValueError('Exception must bind exact results, authorization, rationale and evidence')
        for item in exception['evidence']:
            validation.verify_file(item)
        for item in exception.get('waive', []):
            key = (item['check'], item['metric'])
            if key in waived or item['metric'] not in ('ppl', 'kl'):
                raise ValueError('Invalid or duplicate metric exception')
            if item['check'] not in reports or reports[item['check']]['metrics'][item['metric']]['passed'] is not False:
                raise ValueError('Exception may only name actually failed metric components')
            waived.add(key)
        if not waived:
            raise ValueError('Empty exception scope')
    used = set()
    for check in state['results']:
        if check['status'] == 'passed':
            continue
        if check['status'] == 'skipped' and not check['required']:
            continue
        report = reports.get(check['id'])
        failed = {(check['id'], name) for name, row in (report or {}).get('metrics', {}).items()
                  if not row['passed']}
        if (check['status'] != 'failed' or check.get('returncode') != 2 or not failed
                or not failed <= waived or report['status'] != 'failed'):
            raise ValueError(f'Unaccepted check: {check["id"]} ({check["status"]})')
        used |= failed
    if used != waived or state['status'] not in ('passed', 'failed'):
        raise ValueError('Acceptance scope does not match the raw validation result')
    record = {'schema_version': 1, 'status': 'accepted_with_exception' if exception else 'accepted',
              'raw_status': state['status'], 'binding': binding, 'reason': reason,
              'exception': exception, 'created_at': stamp(),
              'coverage': 'paired_model_regression' if 'regression' in config else 'configured_checks_only',
              'metrics': reports}
    return record


def accept(args):
    root, plan, repo, bundle, output = context(args)
    with sync.locked(root):
        state, config = validation.verify_evidence(output)
        validation.check_binding(bundle, plan, repo, state)
        record = acceptance_record(state, config, output, args.reason,
                                   sync.read_json(args.exception) if args.exception else None)
        path = output / 'acceptance.json'
        if path.exists():
            existing = sync.read_json(path)
            if {k: v for k, v in existing.items() if k != 'created_at'} != {k: v for k, v in record.items() if k != 'created_at'}:
                raise ValueError('Acceptance already exists with different evidence/reason')
        else:
            sync.write_json(path, record)
        print(f'{record["status"]}; raw validation remains {state["status"]}: {path}')
    return 0


def checked_acceptance(plan, repo, bundle, output):
    state, config = validation.verify_evidence(output)
    validation.check_binding(bundle, plan, repo, state)
    accepted = sync.read_json(output / 'acceptance.json')
    binding = dict(accepted['binding'])
    if binding.pop('result_sha256') != sync.files.sha256(output / 'result.json'):
        raise ValueError('Acceptance result changed')
    if any(state[key] != value for key, value in binding.items()):
        raise ValueError('Acceptance binding changed')
    if accepted['status'] not in ('accepted', 'accepted_with_exception'):
        raise ValueError('Candidate is not accepted')
    if accepted.get('exception'):
        for item in accepted['exception']['evidence']:
            validation.verify_file(item)
    expected = acceptance_record(state, config, output, accepted['reason'], accepted.get('exception'))
    if {k: v for k, v in accepted.items() if k != 'created_at'} != {k: v for k, v in expected.items() if k != 'created_at'}:
        raise ValueError('Acceptance no longer matches validation/evidence')
    return accepted


def live(repo):
    operations = []
    for name in ('MERGE_HEAD', 'CHERRY_PICK_HEAD', 'REVERT_HEAD', 'rebase-merge', 'rebase-apply', 'sequencer', 'BISECT_LOG'):
        path = Path(sync.git(repo, 'rev-parse', '--git-path', name).decode().strip())
        if (path if path.is_absolute() else repo / path).exists():
            operations.append(name)
    return {'observed_head': sync.resolve(repo, 'HEAD'),
            'branch': sync.git(repo, 'rev-parse', '--abbrev-ref', 'HEAD').decode().strip(),
            'git_status': sync.git(repo, 'status', '--porcelain=v1', '--untracked-files=all').decode(),
            'operations': operations}


def index_tree(repo):
    result = {}
    for entry in sync.git(repo, 'ls-files', '--stage', '-z').split(b'\0'):
        if not entry:
            continue
        metadata, path = entry.split(b'\t', 1)
        mode, oid, stage = metadata.decode().split()
        if stage != '0':
            raise ValueError('Unmerged index entries')
        result[sync.safe_path(path.decode())] = {'mode': mode, 'oid': oid}
    return result


def check_working(repo, expected):
    if index_tree(repo) != expected or sync.git(repo, 'diff-files', '--name-only'):
        raise ValueError('Index or working files differ from expected delivery')
    if sync.git(repo, 'ls-files', '--others', '--exclude-standard'):
        raise ValueError('Untracked files require human review')
    for path, entry in expected.items():
        if sync.fingerprint(repo / path) != entry:
            raise ValueError(f'Working file differs: {path}')


def deliver(args):
    root, plan, repo, bundle, output = context(args)
    with sync.locked(root):
        accepted = checked_acceptance(plan, repo, bundle, output)
        info = live(repo)
        if info['branch'] != 'auto-upstream-sync' or info['operations']:
            raise ValueError('Delivery requires auto-upstream-sync and no ongoing Git operation')
        expected = sync.disk_tree(bundle / 'candidate')
        receipt_path = output / 'delivery.json'
        acceptance = artifact(output / 'acceptance.json')
        if receipt_path.exists():
            receipt = sync.read_json(receipt_path)
            if receipt['acceptance'] != acceptance:
                raise ValueError('Delivery acceptance changed')
            if receipt['status'] == 'delivered':
                final_path = output / 'finalization.json'
                if final_path.exists():
                    final = sync.read_json(final_path)
                    check_working(repo, sync.tree(repo, final['git_tree']))
                else:
                    check_working(repo, expected)
                print('Already delivered; no changes applied')
                return 0
            # Recover a crash after git apply but before the receipt was completed.
            if index_tree(repo) == expected:
                check_working(repo, expected)
                receipt.update(status='delivered', delivered_at=stamp())
                sync.write_json(receipt_path, receipt)
                print('Recovered completed delivery')
                return 0
        if info['observed_head'] != plan['versions']['internal'] or info['git_status']:
            raise ValueError('Delivery requires clean whole repo and HEAD equal to frozen L; clean up manually')
        before = sync.tree(repo, plan['versions']['internal'])
        for path in expected.keys() - before.keys():
            if (repo / path).exists() or (repo / path).is_symlink():
                raise ValueError(f'Existing ignored path would be overwritten: {path}')
        patch = (bundle / 'candidate.patch').read_bytes()
        # Verify the patch against raw Git objects in a disposable index BEFORE touching the real index.
        with tempfile.TemporaryDirectory(prefix='sync-delivery-') as temporary:
            env = dict(os.environ, GIT_INDEX_FILE=str(Path(temporary) / 'index'))
            def isolated(*argv, data=None):
                return subprocess.run(['git', '-C', str(repo), *argv], input=data, env=env,
                                      check=True, capture_output=True).stdout
            isolated('read-tree', plan['versions']['internal'])
            if patch:
                isolated('apply', '--cached', '--binary', '-', data=patch)
            tree_id = isolated('write-tree').decode().strip()
            if sync.tree(repo, tree_id) != expected:
                raise ValueError('Candidate patch does not reproduce the validated tree')
        if patch:
            sync.git(repo, 'apply', '--check', '--index', '--binary', '-', data=patch)
        receipt = {'schema_version': 1, 'status': 'prepared', 'acceptance': acceptance,
                   'internal_commit': plan['versions']['internal'], 'git_tree': tree_id,
                   'candidate_tree_digest': accepted['binding']['candidate_tree_digest'], 'created_at': stamp()}
        sync.write_json(receipt_path, receipt)
        if patch:
            sync.git(repo, 'apply', '--index', '--binary', '-', data=patch)
        check_working(repo, expected)
        receipt.update(status='delivered', delivered_at=stamp())
        sync.write_json(receipt_path, receipt)
        print(f'Delivered to auto-upstream-sync (not committed): {receipt_path}')
    return 0


def documentation(path, subdir):
    return ((path.startswith(subdir + '/docs/reex/') and path.endswith('.md'))
            or (path.startswith(subdir + '/skills/reex/') and path.endswith('.md'))
            or (path.startswith(subdir + '/scripts/reex/skills/') and path.endswith('.md'))
            or path == subdir + '/docs/reex/official-merge-log/official-baseline.json')


def finalize(args):
    root, plan, repo, bundle, output = context(args)
    with sync.locked(root):
        accepted = checked_acceptance(plan, repo, bundle, output)
        receipt = sync.read_json(output / 'delivery.json')
        if receipt['status'] != 'delivered' or receipt['acceptance'] != artifact(output / 'acceptance.json'):
            raise ValueError('Finalize requires matching completed delivery')
        existing_final = output / 'finalization.json'
        if existing_final.exists():
            previous = sync.read_json(existing_final)
            if previous['acceptance'] != artifact(output / 'acceptance.json') or previous['delivery'] != artifact(output / 'delivery.json'):
                raise ValueError('Finalization evidence changed')
            if (index_tree(repo) == sync.tree(repo, previous['git_tree'])
                    and not sync.git(repo, 'diff-files', '--name-only')
                    and not sync.git(repo, 'ls-files', '--others', '--exclude-standard')):
                check_working(repo, sync.tree(repo, previous['git_tree']))
                print('Already finalized; no changes applied')
                return 0
        info = live(repo)
        if info['branch'] != 'auto-upstream-sync' or info['operations'] or info['observed_head'] != plan['versions']['internal']:
            raise ValueError('Finalize on delivered branch before the final commit')
        review = sync.read_json(args.documents)
        if not nonempty(review.get('review')):
            raise ValueError('Document review rationale is required')
        subdir = plan['versions']['subdir']
        roles = review['documents']
        manifest_check = repo / subdir / 'docs/reex/official-merge-log/official-baseline.json'
        if manifest_check.resolve() != manifest_check or not manifest_check.is_file():
            raise ValueError('Baseline manifest must be a regular file inside the repository')
        if set(roles) != {'our_changes', 'merge_log', 'metrics', 'index'}:
            raise ValueError('Document roles must include our_changes, merge_log, metrics and index')
        expected_roles = {'our_changes': subdir + '/docs/reex/OUR_CHANGES.md',
                          'index': subdir + '/docs/reex/official-merge-log/README.md'}
        for role, path in roles.items():
            sync.safe_path(path)
            if (not documentation(path, subdir) or not path.endswith('.md')
                    or (repo / path).resolve() != repo / path
                    or not (repo / path).is_file() or not (repo / path).read_text().strip()
                    or (role in expected_roles and path != expected_roles[role])):
                raise ValueError(f'Missing or invalid reviewed document: {role}')
        log_dir = subdir + '/docs/reex/official-merge-log/'
        if not roles['merge_log'].startswith(log_dir) or not roles['metrics'].startswith(log_dir):
            raise ValueError('Merge log and metric report must be in official-merge-log')
        original = sync.tree(repo, receipt['git_tree'])
        current = index_tree(repo)
        # Include unstaged files and new docs explicitly. Never stage arbitrary local changes.
        names = set(current) | set(original)
        names |= {p.decode() for p in sync.git(repo, 'ls-files', '--others', '--exclude-standard', '-z').split(b'\0') if p}
        actual = {}
        for path in names:
            full = repo / path
            if full.exists() or full.is_symlink():
                actual[path] = sync.fingerprint(full)
        changed = sorted(path for path in names if actual.get(path) != original.get(path))
        manifest_rel = log_dir + 'official-baseline.json'
        reviewed = review.get('reviewed_changes', [])
        if (set(changed) - set(reviewed) - {manifest_rel} or any(not documentation(path, subdir) for path in changed)
                or any(actual.get(p, {}).get('mode') not in ('100644', '100755') for p in changed)):
            raise ValueError('Unreviewed change, deleted document, or runtime source changed; revalidate source changes')
        manifest_path = repo / log_dir / 'official-baseline.json'
        manifest = sync.read_json(manifest_path)
        if manifest.get('accepted_upstream') not in (plan['versions']['base'], plan['versions']['official']):
            raise ValueError('Baseline manifest no longer matches this sync')
        manifest.update(accepted_upstream=plan['versions']['official'],
                        source_log=roles['merge_log'][len(log_dir):])
        manifest_rel = manifest_path.relative_to(repo).as_posix()
        # Validate everything above before writing metadata or staging docs.
        sync.write_json(manifest_path, manifest)
        to_stage = sorted(set(changed) | {manifest_rel})
        sync.git(repo, 'add', '--', *to_stage)
        final_tree = sync.git(repo, 'write-tree').decode().strip()
        final = sync.tree(repo, final_tree)
        check_working(repo, final)
        delta = {p: {'before': original.get(p), 'after': final.get(p)} for p in original.keys() | final.keys()
                 if original.get(p) != final.get(p)}
        record = {'schema_version': 1, 'status': 'complete', 'acceptance': artifact(output / 'acceptance.json'),
                  'delivery': artifact(output / 'delivery.json'), 'git_tree': final_tree,
                  'candidate_tree_digest': accepted['binding']['candidate_tree_digest'],
                  'final_tree_digest': sync.digest(final), 'runtime_source_unchanged': True,
                  'documentation_diff': delta, 'documents': {role: artifact(repo / p) for role, p in roles.items()},
                  'review': review['review'], 'created_at': stamp()}
        archive = output / ('finalization-' + final_tree + '.json')
        if archive.exists():
            record = sync.read_json(archive)
        else:
            sync.write_json(archive, record)
        sync.write_json(output / 'finalization.json', record)
        lines = ['# Completed upstream synchronization', '',
                 f'Acceptance: **{accepted["status"]}**; raw validation: **{accepted["raw_status"]}**.', '',
                 f'Frozen versions: `{json.dumps(plan["versions"], sort_keys=True)}`', '',
                 f'Final Git tree: `{final_tree}`; runtime source unchanged after validation.', '',
                 f'Coverage: `{accepted["coverage"]}`. Documentation review: {review["review"]}', '',
                 '| Model | PPL before | PPL after | PPL change % | KL | PPL pass | KL pass |',
                 '| --- | --- | --- | --- | --- | --- | --- |']
        for name, report in accepted['metrics'].items():
            ppl, kl = report['metrics']['ppl'], report['metrics']['kl']
            lines.append(f'| {name} | {ppl["before"]["value"]} | {ppl["after"]["value"]} | '
                         f'{ppl["relative_change_percent"]} | {kl["after"]["value"]} | {ppl["passed"]} | {kl["passed"]} |')
        lines += ['', 'Build/runtime logs: [validation report](report.md).',
                  'Pinned inputs/parameters: [config](config.json); [raw results](result.json).',
                  'Acceptance and any one-time exception: [acceptance](acceptance.json).',
                  'Final tree and reviewed documentation differences: [finalization](finalization.json).']
        report = '\n'.join(lines) + '\n'
        archived_report = output / ('completion-' + final_tree + '.md')
        if not archived_report.exists():
            sync.files.atomic_write_text(archived_report, report)
        sync.files.atomic_write_text(output / 'completion.md', report)
        print(f'Complete; final docs/manifest staged in the same sync change: {output / "completion.md"}')
    return 0


def status(args):
    root, plan, repo, bundle, output = context(args)
    info = dict(live(repo), frozen_internal=plan['versions']['internal'], bundle=str(bundle))
    for name in ('state', 'execution'):
        path = bundle / (name + '.json')
        if path.exists():
            info[name] = sync.read_json(path).get('status', 'present')
    for name in ('result', 'acceptance', 'delivery', 'finalization'):
        path = output / (name + '.json')
        info[name] = sync.read_json(path).get('status', 'present') if path.exists() else 'absent'
    final_path = output / 'finalization.json'
    info['final_tree_matches_index'] = False
    info['final_tree_committed'] = False
    if final_path.exists():
        final = sync.read_json(final_path)
        try:
            info['final_tree_matches_index'] = sync.digest(index_tree(repo)) == final['final_tree_digest']
        except ValueError as error:
            info['index_error'] = str(error)
        info['final_tree_committed'] = sync.git(repo, 'rev-parse', 'HEAD^{tree}').decode().strip() == final['git_tree']
    if (output / 'acceptance.json').exists():
        try:
            checked_acceptance(plan, repo, bundle, output)
            info['evidence_valid'] = True
        except (OSError, ValueError, KeyError) as error:
            info.update(evidence_valid=False, evidence_error=str(error))
    print(json.dumps(info, indent=2))
    return 0


def add_commands(commands):
    for name in ('accept', 'deliver', 'finalize', 'status'):
        parser = commands.add_parser(name, help=__doc__ if name == 'status' else name.capitalize() + ' checked synchronization')
        parser.add_argument('--run-dir', type=Path, required=True)
        parser.add_argument('--bundle', default='resolutions')
        parser.add_argument('--validation', default='validation')
        if name == 'accept':
            parser.add_argument('--reason', required=True)
            parser.add_argument('--exception', type=Path)
        if name == 'finalize':
            parser.add_argument('--documents', type=Path, required=True)


def run(args):
    return {'accept': accept, 'deliver': deliver, 'finalize': finalize, 'status': status}[args.command](args)
