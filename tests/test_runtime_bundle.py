"""Mounted application defaults and cache invalidation boundaries."""
import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from quant_pipeline import cache, tests as fixtures
from quant_pipeline.schema import resolve_config, quantized_path


class RuntimeBundleTest(unittest.TestCase):
    def test_gpu_defaults_allow_explicit_override_and_cpu_has_no_defaults(self):
        manifest = {'runtime_defaults': {'LLAMA_REEX_SAGE_A8W8': '1', 'LLAMA_REEX_SAGE_GROUP': '64'}}
        with patch.dict(os.environ, {}, clear=True), patch.object(cache, 'installed_manifest', return_value=manifest):
            self.assertEqual(cache.sage_runtime_settings()['LLAMA_REEX_SAGE_A8W8'], '1')
            with patch.dict(os.environ, {'LLAMA_REEX_SAGE_A8W8': '0'}):
                self.assertEqual(cache.sage_runtime_settings()['LLAMA_REEX_SAGE_A8W8'], '0')
        with patch.dict(os.environ, {}, clear=True), patch.object(cache, 'installed_manifest', return_value={}):
            self.assertIsNone(cache.sage_runtime_settings()['LLAMA_REEX_SAGE_A8W8'])

    def test_runtime_or_native_change_invalidates_existing_quantization(self):
        fixtures._patch_binaries()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / 'model.gguf'; model.write_bytes(b'model')
            evaluation = root / 'eval.txt'; evaluation.write_text('evaluation')
            raw = fixtures._base_config(model, evaluation)
            raw['output'] = str(root / 'run')
            config = resolve_config(raw)
            output = quantized_path(config)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b'quantized')
            original = {'native': {'sha256': 'native-a'}, 'runtime': {'image_tag': 'runtime:v1'}}
            with patch.object(cache, 'installed_manifest', return_value=original):
                before = cache.PipelineCache(config, version='1.0.0')
                before.record('quantize', output)
                self.assertTrue(cache.PipelineCache(config, version='1.0.0').lookup('quantize', output).hit)
            changed_build = copy.deepcopy(original)
            changed_build['runtime'].update(image_id='another-local-build', config_sha256='new-build-scripts')
            with patch.object(cache, 'installed_manifest', return_value=changed_build):
                self.assertTrue(cache.PipelineCache(config, version='1.0.0').lookup('quantize', output).hit)
            for section, key in [('native', 'sha256'), ('runtime', 'image_tag')]:
                changed = copy.deepcopy(original); changed[section][key] += '-new'
                with self.subTest(section=section, key=key), patch.object(cache, 'installed_manifest', return_value=changed):
                    self.assertFalse(cache.PipelineCache(config, version='1.0.0').lookup('quantize', output).hit)
