#!/usr/bin/env python3
"""Compare one model's before/after PPL and KL logs; no model execution.

The caller must bind the logs to successful runs with identical inputs and
the same reference logits. This gate does not establish that provenance.
"""
from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
from pathlib import Path
import re
import sys


LABELS = {'ppl': r'Final\s+estimate:\s*PPL\s*=', 'kl': r'Mean\s+KLD\s*:'}


def number(value: str) -> Decimal:
    try:
        result = Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f'Invalid numeric value: {value}') from error
    if not result.is_finite() or not math.isfinite(float(result)):
        raise ValueError(f'Nonfinite numeric value: {value}')
    return result


def metric(text: str, kind: str) -> dict:
    # One completed invocation per log. Reject concatenated retries instead
    # of selecting a convenient result. Do not substitute KLD Mean PPL(Q).
    matches = list(re.finditer(LABELS[kind] + r'\s*([^\s]+)([^\r\n]*)', text))
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one final {kind} metric, found {len(matches)}')
    value = number(matches[0][1])
    if value < 0 or (kind == 'ppl' and value == 0):
        raise ValueError(f'Invalid {kind} value: {value}')
    tail = matches[0][2]
    uncertainty = re.search(r'(?:\+/-|±)\s*(\S+)', tail)
    error = number(uncertainty[1]) if uncertainty else None
    if error is not None and error < 0:
        raise ValueError(f'Negative {kind} uncertainty')
    return {'value': value, 'uncertainty': error}


def compare(before: dict, after: dict, ppl_percent: Decimal, kl_absolute: Decimal) -> dict:
    if ppl_percent < 0 or kl_absolute < 0:
        raise ValueError('Regression limits must be nonnegative')
    ppl_change = (after['ppl']['value'] / before['ppl']['value'] - 1) * 100
    kl_change = after['kl']['value'] - before['kl']['value']
    rows = {
        'ppl': {'before': before['ppl'], 'after': after['ppl'],
                'delta': after['ppl']['value'] - before['ppl']['value'],
                'relative_change_percent': ppl_change,
                'max_increase_percent': ppl_percent, 'passed': ppl_change <= ppl_percent},
        'kl': {'before': before['kl'], 'after': after['kl'], 'delta': kl_change,
               'max_absolute_increase': kl_absolute, 'passed': kl_change <= kl_absolute},
    }
    return {'status': 'passed' if all(row['passed'] for row in rows.values()) else 'failed',
            'metrics': rows}


def json_number(value):
    if isinstance(value, Decimal):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError('Metric calculation overflow')
        return result
    raise TypeError(type(value).__name__)


def report(result: dict) -> str:
    lines = ['# Synchronization model regression', '', f'Status: **{result["status"]}**', '',
             'Only compares these logs. Build/runtime success and identical inputs must be checked separately.', '']
    if 'error' in result:
        lines += [result['error'], '']
    if 'metrics' in result:
        lines += ['| Metric | Before | After | Change | Limit | Passed |',
                  '| --- | --- | --- | --- | --- | --- |']
        for kind, row in result['metrics'].items():
            values = []
            for phase in ('before', 'after'):
                data = row[phase]
                values.append(str(data['value']) + (f' ± {data["uncertainty"]}'
                              if data['uncertainty'] is not None else ''))
            change = (f'{row["relative_change_percent"]:+.6f}%'
                      if kind == 'ppl' else f'{row["delta"]:+.8f}')
            limit = (f'≤ {row["max_increase_percent"]}%'
                     if kind == 'ppl' else f'≤ {row["max_absolute_increase"]}')
            lines.append(f'| {kind.upper()} | {values[0]} | {values[1]} | {change} | {limit} | {row["passed"]} |')
    lines += ['', '## Inputs', '']
    for name, item in result['logs'].items():
        lines.append(f'- {name}: `{item["path"]}`; SHA256 `{item["sha256"]}`')
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for phase in ('before', 'after'):
        for kind in LABELS:
            parser.add_argument(f'--{phase}-{kind}', type=Path, required=True)
    parser.add_argument('--max-ppl-increase-percent', default='1')
    parser.add_argument('--max-kl-increase', default='0.001')
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='New report directory; existing evidence is never overwritten')
    args = parser.parse_args(argv)
    try:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        print(f'Cannot create output: {error}', file=sys.stderr)
        return 2
    result = {'schema_version': 1, 'status': 'error', 'logs': {}}
    try:
        values = {}
        for phase in ('before', 'after'):
            values[phase] = {}
            for kind in LABELS:
                name = f'{phase}_{kind}'
                path = getattr(args, name).resolve()
                raw = path.read_bytes()
                result['logs'][name] = {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()}
                values[phase][kind] = metric(raw.decode('utf-8'), kind)
        result.update(compare(values['before'], values['after'],
                              number(args.max_ppl_increase_percent), number(args.max_kl_increase)))
        # Check serializability before emitting a passed report.
        json.dumps(result, default=json_number, allow_nan=False)
    except (OSError, ValueError, ArithmeticError) as error:
        result.update(status='error', error=str(error))
        result.pop('metrics', None)
    (args.output_dir / 'result.json').write_text(
        json.dumps(result, indent=2, default=json_number, allow_nan=False) + '\n', encoding='utf-8')
    (args.output_dir / 'report.md').write_text(report(result), encoding='utf-8')
    print(f'Metrics {result["status"]}: {args.output_dir / "report.md"}')
    return 0 if result['status'] == 'passed' else 2


if __name__ == '__main__':
    sys.exit(main())
