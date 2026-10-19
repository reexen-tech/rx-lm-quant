"""The public basic-quantization name is used without legacy aliases."""
import unittest

from quant_pipeline.methods import plan_quantization_method
from quant_pipeline.schema import ConfigError, normalize_user_config


class BasicQuantizationTest(unittest.TestCase):
    def test_default_and_explicit_method_use_the_same_name_and_directory(self):
        for quant in ('Q8_0_64', {'format': 'Q8_0_64'},
                      {'method': 'basic-quantization', 'format': 'Q8_0_64'}):
            with self.subTest(quant=quant):
                config = normalize_user_config({'model': '/models/model.gguf', 'quant': quant})
                self.assertEqual(config['quantization']['method'], 'basic-quantization')
                self.assertEqual(config['quantization']['recipe'], 'basic-quantization')
                self.assertEqual(config['experiment']['output_dir'], './runs/model/Q8_0_64/basic-quantization')
                plan = plan_quantization_method(config)
                self.assertEqual(plan.method, 'basic-quantization')
                self.assertEqual(plan.finalizer, 'basic-quantization')

    def test_removed_and_unpublished_names_are_rejected(self):
        for method in ('rtn', 'RTN', 'block64', 'direct', 'direct-quantization'):
            with self.subTest(method=method), self.assertRaises(ConfigError):
                normalize_user_config({'model': '/models/model.gguf',
                                       'quant': {'method': method, 'format': 'Q8_0_64'}})

    def test_imatrix_and_explicit_output_keep_their_meaning(self):
        config = normalize_user_config({'model': '/models/model.gguf',
            'quant': {'method': 'basic-quantization', 'format': 'Q8_0_64', 'calibration': '/datasets/text.txt'},
            'output': '/workspace/custom-output', 'advanced': {'imatrix_chunks': 1}})
        self.assertEqual(config['experiment']['output_dir'], '/workspace/custom-output')
        self.assertTrue(config['quantization']['use_imatrix'])
        self.assertTrue(config['calibration']['enabled'])
        self.assertEqual(config['calibration']['dataset_file'], '/datasets/text.txt')
        self.assertEqual(config['calibration']['n_chunks'], 1)
        for advanced in ({'calibration_samples': 1}, {'calibration_sequence_length': 128}):
            with self.subTest(advanced=advanced), self.assertRaises(ConfigError):
                normalize_user_config({'model': '/models/model.gguf', 'quant': 'Q8_0_64', 'advanced': advanced})

    def test_algorithm_preprocessing_uses_the_correct_finalizer(self):
        for method, finalizer in [('awq', 'basic-quantization'), ('smoothquant', 'basic-quantization'),
                                  ('gptq', 'packed_converter'), ('spinquant', 'packed_converter')]:
            with self.subTest(method=method):
                config = normalize_user_config({'model': '/models/model',
                    'quant': {'method': method, 'format': 'Q4_0_64', 'calibration': '/datasets/calibration.jsonl'}})
                config['binaries'] = {'export_' + method + '_hf': '/tools/export.py'}
                plan = plan_quantization_method(config)
                self.assertEqual(plan.method, method)
                self.assertEqual(plan.finalizer, finalizer)
                self.assertEqual(plan.preprocessing.name, method)


if __name__ == '__main__':
    unittest.main()
