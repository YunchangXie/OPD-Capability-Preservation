"""Integration checks for shared configuration, custom paths, and frozen recovery."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import eval_core as core
from eval_config import EvalConfig, load_config
from notebook_utils import evaluation_paths
import prepare_assets as assets

HERE = Path(__file__).resolve().parents[1]


class SharedConfigTests(unittest.TestCase):
    def test_custom_paths_download_and_staging_share_model_registry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            settings = copy.deepcopy(load_config().settings)
            settings['paths'].update(project_root=str(root), eval_dir='evaluation',
                                     script_subdir='scripts', model_dir='checkpoints',
                                     raw_data_dir='raw', data_dir='questions',
                                     runtime_root=str(root / 'scratch'), runtime_model_subdir='weights',
                                     logs_subdir='output/logs', results_subdir='output/results',
                                     dataset_cache_subdir='arrow-cache', nltk_subdir='language')
            settings['models']['custom'] = {'folder': 'new-model', 'repo_id': 'example/custom',
                                             'revision': 'fixed-revision'}
            settings['run'].update(model='custom', smoke_limit=3, prepare_models=['custom'])
            cfg = EvalConfig(HERE / 'eval_config.toml', settings)

            def download(**kwargs):
                target = Path(kwargs['local_dir'])
                target.mkdir(parents=True)
                (target / 'model.safetensors.index.json').write_text(json.dumps(
                    {'weight_map': {'weight': 'model-00001-of-00001.safetensors'}}))
                (target / 'model-00001-of-00001.safetensors').write_bytes(b'fixture-only')
                for name in ('config.json', 'generation_config.json', 'tokenizer.json'):
                    (target / name).write_text('{}')
                (target / 'tokenizer_config.json').write_text('{"chat_template":"fixture"}')

            with patch.object(assets, 'snapshot_download', side_effect=download) as fetch:
                model = assets.download_model(root, 'custom', cfg)
            self.assertEqual(model, root / 'checkpoints/new-model')
            self.assertEqual(fetch.call_args.kwargs['repo_id'], 'example/custom')
            self.assertEqual(fetch.call_args.kwargs['revision'], 'fixed-revision')
            staged, source = core.stage_model(root, 'custom', cfg.path('runtime_root'), cfg)
            self.assertEqual(staged, root / 'scratch/weights/new-model')
            self.assertEqual(source['revision'], 'fixed-revision')
            self.assertEqual(cfg.path('dataset_cache_dir'), root / 'scratch/arrow-cache')
            self.assertEqual(cfg.path('nltk_dir'), root / 'scratch/language')
            command, log, result = evaluation_paths(cfg, 'math')
            self.assertEqual(command[command.index('--limit') + 1], '3')
            self.assertEqual(command[command.index('--model') + 1], 'custom')
            self.assertEqual(Path(command[2]), root / 'evaluation/scripts/eval_vanilla_math.py')
            self.assertEqual(log, root / 'evaluation/output/logs/custom_fp32_math_smoke3.log')
            self.assertEqual(result, root / 'evaluation/output/results/custom_fp32_math_smoke3')

    def test_root_and_runtime_overrides_relocate_all_dependent_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            cfg = load_config(root=base / 'drive', runtime_root=base / 'gpu')
            self.assertEqual(cfg.path('model_dir'), base / 'drive/model')
            self.assertEqual(cfg.path('results_dir'), base / 'drive/results')
            for name in ('runtime_model_dir', 'dataset_cache_dir', 'nltk_dir', 'background_dir'):
                self.assertTrue(cfg.path(name).is_relative_to(base / 'gpu'), name)
            self.assertTrue(cfg.path('snapshots_dir').is_relative_to(cfg.path('logs_dir')))

    def test_precision_protocol_and_invalid_generation_settings_are_rejected(self):
        for field, value in [('dtype', 'bfloat16'), ('tf32', True), ('autocast', True),
                             ('gpu_id', -1), ('seed', -1), ('num_beams', 0), ('top_p', 1.1)]:
            with self.subTest(field=field):
                settings = copy.deepcopy(load_config().settings)
                settings['inference'][field] = value
                with self.assertRaises(ValueError):
                    EvalConfig(HERE / 'eval_config.toml', settings)

    def test_engine_uses_configured_gpu_seed_attention_and_generation_budget(self):
        import torch
        settings = copy.deepcopy(load_config().settings)
        settings['inference'].update(gpu_id=1, seed=123, attention='eager', num_beams=2)
        settings['inference']['max_new_tokens']['gsm8k'] = 37
        cfg = EvalConfig(HERE / 'eval_config.toml', settings)
        parameter = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
        model = Mock(device='cpu', config=SimpleNamespace(max_position_embeddings=128))
        model.requires_grad_.return_value = model
        model.eval.return_value = model
        model.parameters.side_effect = lambda: iter([parameter])
        model.generation_config.eos_token_id = 1
        model.generate.return_value = torch.tensor([[9, 8, 7, 1]])

        class Inputs(dict):
            def to(self, device):
                return self

        tokenizer = Mock(pad_token_id=0, eos_token_id=1)
        tokenizer.convert_tokens_to_ids.return_value = 2
        tokenizer.return_value = Inputs(input_ids=torch.tensor([[9, 8]]), attention_mask=torch.tensor([[1, 1]]))
        tokenizer.apply_chat_template.return_value = 'prompt'
        loader = Mock()
        loader.from_pretrained.return_value = model
        token_loader = Mock()
        token_loader.from_pretrained.return_value = tokenizer
        module = SimpleNamespace(__version__='5.0.0', AutoModelForCausalLM=loader,
                                 AutoTokenizer=token_loader, GenerationConfig=SimpleNamespace)
        with patch.dict('sys.modules', {'transformers': module}), \
             patch('torch.cuda.is_available', return_value=True), \
             patch('torch.manual_seed') as seed:
            engine = core.Engine(Path('fixture'), cfg)
            engine.infer('gsm8k', {'question': 'Find 1+1.', 'id': 'fixture'})
        seed.assert_called_once_with(123)
        self.assertEqual(loader.from_pretrained.call_args.kwargs['device_map'], {'': 1})
        self.assertEqual(loader.from_pretrained.call_args.kwargs['attn_implementation'], 'eager')
        generation = model.generate.call_args.kwargs['generation_config']
        self.assertEqual(generation.max_new_tokens, 37)
        self.assertEqual(generation.num_beams, 2)

    def test_cli_config_controls_suite_and_freeze_refuses_changed_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            config_path = root / 'shared.toml'
            text = (HERE / 'eval_config.toml').read_text()
            text = text.replace('math = ["gsm8k", "math500"]', 'math = ["gsm8k"]')
            text = text.replace('smoke_limit = 10', 'smoke_limit = 1')
            text = text.replace('data_dir = "data/opd_eval_v1"', 'data_dir = "frozen"')
            text = text.replace('results_subdir = "results"', 'results_subdir = "custom-results"')
            config_path.write_text(text)
            data = root / 'frozen'
            data.mkdir()
            row = {'id': 'gsm8k/main/test/0', 'source_index': 0,
                   'question': 'Find 1+1.', 'answer': '#### 2'}
            path = data / 'gsm8k.jsonl'
            path.write_text(json.dumps(row) + '\n')
            (data / 'manifest.json').write_text(json.dumps({'datasets': {
                'gsm8k': {'count': 1, 'sha256': core.digest(path)}}}))
            engine = Mock()
            engine.infer_batch.return_value = [{'response': '#### 2', 'response_tokens': 3,
                                               'response_token_ids': [1, 2, 3], 'truncated': False}]
            argv = ['eval', '--config', str(config_path), '--root', str(root),
                    '--runtime-root', str(root / 'runtime')]
            with patch('sys.argv', argv), patch('torch.cuda.is_available', return_value=True), \
                 patch('torch.cuda.get_device_name', return_value='CPU_TEST_ONLY'), \
                 patch.object(core, 'stage_model', return_value=(Path('fixture'), {'revision': 'test'})), \
                 patch.object(core, 'Engine', return_value=engine):
                core.main('math')
                task_dir = root / 'custom-results/Qwen3-1.7B_fp32_math_smoke1/gsm8k'
                record = (task_dir / 'records/000000.json').read_bytes()
                frozen = json.loads((task_dir / 'config.json').read_text())
                self.assertEqual(frozen['shared_configuration']['settings']['run']['smoke_limit'], 1)
                self.assertEqual(frozen['shared_configuration']['resolved_paths']['data_dir'], str(data))
                core.main('math')
                engine.infer_batch.assert_called_once()
                config_path.write_text(text.replace('seed = 42', 'seed = 99'))
                with self.assertRaisesRegex(ValueError, 'Run configuration differs'):
                    core.main('math')
                self.assertEqual((task_dir / 'records/000000.json').read_bytes(), record)
                engine.infer_batch.assert_called_once()


if __name__ == '__main__':
    unittest.main(verbosity=2)
