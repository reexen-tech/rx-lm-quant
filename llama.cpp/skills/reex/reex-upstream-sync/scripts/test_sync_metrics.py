import contextlib
from decimal import Decimal
import io
import json
from pathlib import Path
import tempfile
import unittest

import compare_sync_metrics as metrics


class MetricsTests(unittest.TestCase):
    def run_gate(self, directory, *, before_ppl='10', after_ppl='10.1',
                 after_kl='0.001', extra=()):
        args = []
        for phase, ppl, kl in [('before', before_ppl, None), ('after', after_ppl, after_kl)]:
            for kind, text in [('ppl', f'Final estimate: PPL = {ppl} +/- 0.01\n'),
                               ('kl', f'Mean PPL(Q): 999.000 ± 0.100\nMean    KLD: {kl} ± 0.000001\n')]:
                if kind == 'kl' and phase == 'before':
                    continue
                path = directory / f'{phase}-{kind}.log'
                path.write_text(text, encoding='utf-8')
                args += [f'--{phase}-{kind}', str(path)]
        output = directory / 'comparison'
        with contextlib.redirect_stdout(io.StringIO()):
            code = metrics.main([*args, '--output-dir', str(output), *extra])
        return code, json.loads((output / 'result.json').read_text()), output

    def test_inclusive_thresholds_and_auditable_report(self):
        with tempfile.TemporaryDirectory() as root:
            code, result, output = self.run_gate(Path(root))
            self.assertEqual(code, 0)
            self.assertEqual(result['metrics']['ppl']['relative_change_percent'], 1)
            self.assertEqual(result['metrics']['kl']['after']['value'], .001)
            self.assertEqual(len(result['logs']), 3)
            self.assertTrue(all(len(item['sha256']) == 64 for item in result['logs'].values()))
            self.assertIn('± 0.01', (output / 'report.md').read_text())

    def test_each_regression_fails_independently(self):
        for changes in ({'after_ppl': '10.10001'}, {'after_kl': '0.001001'},
                        {'after_ppl': '8', 'after_kl': '0.004'},
                        {'after_ppl': '12', 'after_kl': '0.001'}):
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as root:
                code, result, _ = self.run_gate(Path(root), **changes)
                self.assertEqual(code, 2)
                self.assertEqual(result['status'], 'failed')

    def test_zero_kl_and_improvement(self):
        with tempfile.TemporaryDirectory() as root:
            code, result, _ = self.run_gate(Path(root), after_ppl='9', after_kl='0')
            self.assertEqual(code, 0)
            self.assertEqual(result['metrics']['ppl']['relative_change_percent'], -10)

    def test_missing_ambiguous_and_invalid_metrics(self):
        examples = [('', 'ppl'), ('Mean PPL(Q): 12', 'ppl'),
                    ('Final estimate: PPL = 1\nFinal estimate: PPL = 2', 'ppl'),
                    ('Final estimate: PPL = 0', 'ppl'),
                    ('Mean KLD: NaN', 'kl'), ('Mean KLD: inf', 'kl'),
                    ('Mean KLD: 1e999', 'kl'), ('Mean KLD: 0.1 ± nan', 'kl')]
        for text, kind in examples:
            with self.subTest(text=text), self.assertRaises(ValueError):
                metrics.metric(text, kind)

    def test_kl_is_directly_against_baseline_without_self_kl(self):
        with tempfile.TemporaryDirectory() as root:
            code, result, _ = self.run_gate(Path(root), after_kl='0.002')
            self.assertEqual(code, 2)
            self.assertNotIn('before_kl', result['logs'])
            self.assertNotIn('before', result['metrics']['kl'])
            self.assertEqual(result['metrics']['kl']['direction'], 'D_KL(baseline || candidate)')

    def test_negative_cache_estimate_is_preserved_with_bounded_magnitude(self):
        for value, expected in [('-0.000015', 0), ('-0.001', 0), ('-0.001001', 2), ('-1', 2)]:
            with self.subTest(value=value), tempfile.TemporaryDirectory() as root:
                code, result, _ = self.run_gate(Path(root), after_kl=value)
                self.assertEqual(code, expected)
                self.assertEqual(result['metrics']['kl']['after']['value'], float(value))
                self.assertTrue(result['metrics']['kl']['negative_estimate'])

    def test_scientific_notation(self):
        self.assertEqual(metrics.metric('Mean    KLD: 1.2e-5 ± 3e-7', 'kl'),
                         {'value': Decimal('0.000012'), 'uncertainty': Decimal('0.0000003')})

    def test_bad_input_and_limits_produce_error_report(self):
        for changes in ({'after_ppl': 'nan'}, {'extra': ['--max-kl', '-1']},
                        {'extra': ['--max-ppl-increase-percent', 'inf']}):
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as root:
                code, result, output = self.run_gate(Path(root), **changes)
                self.assertEqual(code, 2)
                self.assertEqual(result['status'], 'error')
                self.assertIn('error', result)
                self.assertTrue((output / 'report.md').is_file())

    def test_existing_report_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            _, _, output = self.run_gate(directory)
            original = (output / 'result.json').read_bytes()
            with contextlib.redirect_stderr(io.StringIO()):
                code, _, _ = self.run_gate(directory, after_ppl='20')
            self.assertEqual(code, 2)
            self.assertEqual(original, (output / 'result.json').read_bytes())


if __name__ == '__main__':
    unittest.main()
