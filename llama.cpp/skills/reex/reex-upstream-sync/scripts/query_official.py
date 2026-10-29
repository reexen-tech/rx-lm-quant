#!/usr/bin/env python3
"""Query an upstream revision with bounded retries and preserved evidence.

Only ls-remote is retried. No objects are fetched and no repository is changed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from urllib.parse import urlsplit, urlunsplit


OFFICIAL_URL = 'https://github.com/ggml-org/llama.cpp.git'
RETRY_DELAYS = (2, 5)


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def redact(text):
    def clean(match):
        try:
            url = urlsplit(match[0])
            authority = url.netloc.rsplit('@', 1)[-1]
            if '@' in url.netloc:
                authority = '[redacted]@' + authority
            return urlunsplit((url.scheme, authority, url.path,
                               '[redacted]' if url.query else '',
                               '[redacted]' if url.fragment else ''))
        except ValueError:
            return '[invalid URL]'
    return re.sub(r'[a-zA-Z][a-zA-Z0-9+.-]*://[^\s<>"\']+', clean, text)


def check_ref(ref):
    result = subprocess.run(['git', 'check-ref-format', ref], stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=5)
    if result.returncode:
        raise ValueError(f'Invalid Git ref: {ref}')


def requested_ref(value):
    if value != 'HEAD':
        if not value.startswith(('refs/heads/', 'refs/tags/')):
            raise ValueError('Use HEAD or an exact refs/heads/... or refs/tags/... ref')
        check_ref(value)
    return value


def parse_refs(stdout, ref):
    requested_ref(ref)
    objects, symbols = {}, {}
    for line in stdout.splitlines():
        fields = line.split('\t')
        if len(fields) != 2 or not all(fields):
            raise ValueError('Expected tab-separated ls-remote fields')
        value, name = fields
        base_name = name.removesuffix('^{}')
        if base_name != 'HEAD':
            check_ref(base_name)
        if value.startswith('ref: '):
            target = value[5:]
            check_ref(target)
            if name in symbols or name != base_name:
                raise ValueError('Duplicate or invalid symbolic ref')
            symbols[name] = target
        else:
            if not re.fullmatch(r'[0-9a-f]{40}', value) or name in objects:
                raise ValueError('Invalid SHA-1 or duplicate advertised ref')
            objects[name] = value
    if ref == 'HEAD':
        target = symbols.get('HEAD', '')
        if not target.startswith('refs/heads/') or 'HEAD' not in objects:
            raise ValueError('Remote HEAD must identify a default branch and its SHA-1')
        if target in objects and objects[target] != objects['HEAD']:
            raise ValueError('Remote HEAD and default branch disagree')
        return {'target_ref': target, 'target_commit': objects['HEAD']}
    if ref not in objects:
        raise ValueError(f'Remote did not advertise the exact ref: {ref}')
    commit = objects.get(ref + '^{}', objects[ref]) if ref.startswith('refs/tags/') else objects[ref]
    return {'target_ref': ref, 'target_commit': commit}


def classify_error(stderr, timed_out):
    text = stderr.lower()
    permanent = {
        'authentication': ('authentication failed', 'could not read username',
                           'terminal prompts disabled', 'permission denied',
                           'could not read password', 'access denied'),
        'certificate': ('certificate verification failed', 'certificate verify failed',
                        'ssl certificate problem', 'certificate has expired',
                        'certificate is not yet valid', 'certificate subject name',
                        'self-signed certificate', 'unable to get local issuer',
                        'host key verification failed', 'remote host identification has changed'),
        'source': ('repository not found', 'not a git repository', "couldn't find remote ref",
                   'no such file or directory', 'no space left on device', 'bad config'),
    }
    for kind, phrases in permanent.items():
        if any(phrase in text for phrase in phrases):
            return kind, False
    statuses = {int(code) for code in re.findall(
        r'(?:requested url returned error:\s*|http(?:/[0-9.]+)?\s+)([45][0-9]{2})\b', text)}
    if statuses - {408, 429, 502, 503, 504}:
        return 'http_permanent', False
    if timed_out:
        return 'timeout', True
    transient = {
        'tls_interrupted': ('gnutls recv error (-110)', 'tls connection was non-properly terminated'),
        'connection_reset': ('connection reset', 'connection was reset'),
        'timeout': ('connection timed out', 'operation timed out', 'timeout was reached'),
        'dns_temporary': ('temporary failure in name resolution', 'try again for a temporary failure'),
    }
    for kind, phrases in transient.items():
        if any(phrase in text for phrase in phrases):
            return kind, True
    return ('http_transient', True) if statuses else ('unknown_error', False)


def run_query(argv, timeout):
    env = dict(os.environ, LC_ALL='C', GIT_TERMINAL_PROMPT='0', GCM_INTERACTIVE='Never')
    process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, env=env, start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        return process.returncode, stdout, stderr, False
    except BaseException as error:
        # Git's transport helpers share this group; killing only Git can leave
        # them holding the output pipes open after a timeout.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = process.communicate()
        if isinstance(error, subprocess.TimeoutExpired):
            return process.returncode, stdout, stderr, True
        raise


def effective_source(url):
    result = subprocess.run(['git', 'ls-remote', '--get-url', '--', url],
                            stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=5)
    lines = result.stdout.decode('utf-8').splitlines()
    if len(lines) != 1 or not lines[0]:
        raise ValueError('Cannot determine the effective Git source URL')
    return lines[0]


def report(result):
    lines = ['# Official upstream revision query', '', f'Status: **{result["status"]}**', '',
             f'- Source: `{result["source_url"]}`',
             f'- Effective Git source: `{result["effective_source_url"]}`',
             f'- Requested ref: `{result["requested_ref"]}`',
             f'- Target ref: `{result["target_ref"]}`', f'- Target SHA: `{result["target_commit"]}`',
             f'- Successful attempt: `{result["successful_attempt"]}`', '',
             'Only queries remote refs. Object type, snapshot completeness and ancestry still require local preflight.',
             'URL credentials and query strings are redacted in saved logs.', '']
    if result.get('error'):
        lines += [result['error'], '']
    lines += ['| Attempt | Started (UTC) | Seconds | Exit | Classification | Retry Delay | Logs |',
              '| --- | --- | ---: | --- | --- | ---: | --- |']
    for item in result['attempts']:
        lines.append(f'| {item["number"]} | {item["started_at"]} | {item["elapsed_seconds"]:.3f} | '
                     f'{item["exit_code"]} | {item["classification"]} | {item["retry_delay_seconds"]} | '
                     f'[stdout]({item["stdout"]}), [stderr]({item["stderr"]}) |')
    return '\n'.join(lines) + '\n'


def save(output, result):
    (output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (output / 'report.md').write_text(report(result), encoding='utf-8')


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('Must be positive')
    return number


def positive_seconds(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('Must be positive and finite')
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default=OFFICIAL_URL)
    parser.add_argument('--ref', default='HEAD', help='HEAD or an exact refs/heads/... or refs/tags/...')
    parser.add_argument('--attempts', type=positive_int, default=3, help='Total attempts, including the first (default: 3)')
    parser.add_argument('--timeout-seconds', type=positive_seconds, default=45,
                        help='Per-attempt timeout (default: 45)')
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='New evidence directory; existing evidence is never overwritten')
    args = parser.parse_args(argv)
    try:
        requested_ref(args.ref)
        if not args.url or any(ord(char) < 32 for char in args.url):
            raise ValueError('Source URL must be nonempty and contain no control characters')
        args.output_dir.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f'Cannot start query: {redact(str(error))}', file=sys.stderr)
        return 2
    result = {'schema_version': 1, 'status': 'running', 'source_url': redact(args.url),
              'effective_source_url': None,
              'requested_ref': args.ref, 'target_ref': None, 'target_commit': None,
              'successful_attempt': None, 'target_observed_at': None, 'attempts': [],
              'max_attempts': args.attempts, 'timeout_seconds': args.timeout_seconds}
    patterns = [args.ref] + ([args.ref + '^{}'] if args.ref.startswith('refs/tags/') else [])
    command = ['git', 'ls-remote', '--symref', '--', args.url, *patterns]
    try:
        source = effective_source(args.url)
        result['effective_source_url'] = redact(source)
        if source != args.url:
            raise ValueError('Git rewrites the requested source URL; provide the intended source explicitly with --url')
        for number in range(1, args.attempts + 1):
            attempt = {'number': number, 'started_at': timestamp(), 'retry_delay_seconds': 0}
            started = time.monotonic()
            try:
                code, stdout, stderr, timed_out = run_query(command, timeout=args.timeout_seconds)
                kind, retryable = classify_error(stderr.decode('utf-8', errors='replace'), timed_out)
            except OSError as error:
                code, stdout, stderr, timed_out = None, b'', str(error).encode('utf-8'), False
                kind, retryable = 'execution_error', False
            attempt.update(elapsed_seconds=time.monotonic() - started, finished_at=timestamp(),
                           exit_code=code, timed_out=timed_out, classification=kind, retryable=retryable)
            for stream, raw in (('stdout', stdout), ('stderr', stderr)):
                content = redact(raw.decode('utf-8', errors='replace')).encode('utf-8')
                name = f'attempt-{number}.{stream}.log'
                (args.output_dir / name).write_bytes(content)
                attempt[stream] = name
                attempt[stream + '_sha256'] = hashlib.sha256(content).hexdigest()
            result['attempts'].append(attempt)
            if code == 0 and not timed_out:
                try:
                    target = parse_refs(stdout.decode('utf-8'), args.ref)
                except (ValueError, OSError, subprocess.SubprocessError) as error:
                    attempt.update(classification='invalid_ref_output', retryable=False)
                    result.update(status='error', error=redact(str(error)))
                else:
                    attempt.update(classification='success', retryable=False)
                    result.update(target, status='passed', successful_attempt=number,
                                  target_observed_at=attempt['finished_at'])
                break
            if retryable and number < args.attempts:
                delay = RETRY_DELAYS[min(number - 1, len(RETRY_DELAYS) - 1)]
                attempt['retry_delay_seconds'] = delay
                save(args.output_dir, result)
                print(f'Query attempt {number}/{args.attempts}: {kind}; retrying in {delay}s.', file=sys.stderr)
                time.sleep(delay)
            else:
                result.update(status='error' if kind == 'execution_error' else 'failed',
                              error=f'Query stopped after attempt {number}: {kind}')
                break
        result['completed_at'] = timestamp()
        save(args.output_dir, result)
    except (OSError, ValueError, subprocess.SubprocessError, KeyboardInterrupt) as error:
        result.update(status='error', error=redact(str(error)) or 'Query interrupted', completed_at=timestamp(),
                      target_ref=None, target_commit=None, successful_attempt=None, target_observed_at=None)
        try:
            save(args.output_dir, result)
        except OSError:
            pass
        print(result['error'], file=sys.stderr)
        return 2
    print(f'Query {result["status"]}: {args.output_dir / "report.md"}')
    return 0 if result['status'] == 'passed' else 2


if __name__ == '__main__':
    sys.exit(main())
