"""CPU checks for local checkpoints; downloads and GPU inference are never run."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eval_config import EvalConfig, load_config
import eval_core as core
import prepare_assets as assets


class LocalModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        settings = copy.deepcopy(load_config().settings)
        settings['paths'].update(project_root=str(self.root), runtime_root=str(self.root / 'runtime'),
                                 selection_file=str(self.root / 'selection.json'))
        settings['models'] = {
            'local': {'folder': 'local_checkpoint', 'repo_id': ' ', 'revision': ''},
            'hf': {'folder': 'hf_checkpoint', 'repo_id': 'example/model', 'revision': 'fixed'},
        }
        settings['run'].update(model='local', prepare_models=['local'], run_name='{model}_{suite}_{phase}')
        self.cfg = EvalConfig(load_config().source, settings)
        self.folder = self.cfg.path('model_dir') / 'local_checkpoint'
        (self.root / 'selection.json').write_text(json.dumps({'selected_test_indices': [0]}))

    def checkpoint(self, *, sharded=False, folder=None):
        folder = folder or self.folder
        folder.mkdir(parents=True, exist_ok=True)
        for name in ('config.json', 'generation_config.json', 'tokenizer.json'):
            (folder / name).write_text('{}')
        (folder / 'tokenizer_config.json').write_text('{"chat_template":"fixture"}')
        # Only file checks and hashing use these bytes, never a model loader.
        if sharded:
            names = ['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors']
            (folder / 'model.safetensors.index.json').write_text(json.dumps(
                {'weight_map': {'a': names[0], 'b': names[1]}}))
        else:
            names = ['model.safetensors']
        for name in names:
            (folder / name).write_bytes(b'fixture-weight-A')
        return names

    def run_preparation(self, model='local'):
        with patch.object(assets, 'load_config', return_value=self.cfg), \
             patch.object(assets, 'prepare_datasets'), \
             patch.object(assets, 'verify_prepared_assets') as verify, \
             patch('sys.argv', ['prepare_assets.py', '--model', model]):
            assets.main()
        return verify

    def test_public_config_supports_local_general_kl(self):
        cfg = load_config()
        self.assertEqual(cfg.run['model'], 'Qwen3-1.7B')
        self.assertEqual(cfg.models['general_kl'][1:], ('', ''))

    def test_omitted_source_fields_are_optional(self):
        settings = copy.deepcopy(self.cfg.settings)
        settings['models']['local'] = {'folder': 'local_checkpoint'}
        cfg = EvalConfig(self.cfg.source, settings)
        self.assertEqual(cfg.models['local'], ('local_checkpoint', '', ''))

    def test_non_string_source_is_rejected(self):
        for field in ('repo_id', 'revision'):
            settings = copy.deepcopy(self.cfg.settings)
            settings['models']['local'][field] = 42
            with self.subTest(field=field), self.assertRaises(ValueError):
                EvalConfig(self.cfg.source, settings)

    def test_existing_empty_directory_skips_download(self):
        self.folder.mkdir(parents=True)
        with patch.object(assets, 'download_model') as download:
            verify = self.run_preparation()
        download.assert_not_called()
        self.assertEqual(verify.call_args.args[2], ('local',))

    def test_existing_model_skips_network_without_creating_receipt(self):
        self.checkpoint()
        before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        with patch.object(assets, 'download_model') as download, \
             patch.object(assets, 'snapshot_download') as network:
            self.run_preparation()
        download.assert_not_called()
        network.assert_not_called()
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.folder.iterdir()})

    def test_missing_model_with_no_source_errors_before_network_or_model_mkdir(self):
        with patch.object(assets, 'snapshot_download') as download:
            with self.assertRaisesRegex(ValueError, 'needs downloading'):
                self.run_preparation()
        download.assert_not_called()
        self.assertFalse(self.folder.exists())

    def test_missing_hf_model_downloads_with_configured_source(self):
        def fetch(**kwargs):
            self.checkpoint(folder=Path(kwargs['local_dir']))
        with patch.object(assets, 'snapshot_download', side_effect=fetch) as download:
            self.run_preparation('hf')
        download.assert_called_once()
        self.assertEqual(download.call_args.kwargs['repo_id'], 'example/model')
        self.assertEqual(download.call_args.kwargs['revision'], 'fixed')

    def test_local_single_file_and_sharded_models_pass_both_load_checks(self):
        for sharded in (False, True):
            with self.subTest(sharded=sharded):
                folder = self.folder / str(sharded)
                weights = self.checkpoint(sharded=sharded, folder=folder)
                self.assertEqual(core.check_model_directory(folder), weights)
        self.checkpoint()
        core.validate_model_source(self.cfg, 'local')
        self.assertEqual(assets.check_model_files(self.root, 'local', self.cfg)['weight_shards'], 1)

    def test_stage_records_local_hashes_without_modifying_original(self):
        weights = self.checkpoint()
        before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        target, identity = core.stage_model(self.root, 'local', self.cfg.path('runtime_root'), self.cfg)
        self.assertEqual(identity['source_type'], 'local')
        self.assertEqual(identity['directory'], str(self.folder))
        self.assertEqual(identity['repo_id'], '')
        self.assertEqual(identity['files_sha256'][weights[0]], core.digest(self.folder / weights[0]))
        self.assertEqual((target / weights[0]).read_bytes(), before[weights[0]])
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.folder.iterdir()})
        self.assertFalse((target / 'download_source.json').exists())

    def test_same_directory_staging_preserves_all_files(self):
        self.checkpoint(sharded=True)
        cfg = self.cfg.updated(paths={'runtime_root': str(self.root)})
        before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        target, identity = core.stage_model(self.root, 'local', self.root, cfg)
        self.assertEqual(target, self.folder)
        self.assertIn('model.safetensors.index.json', identity['files_sha256'])
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.folder.iterdir()})

    def test_changed_same_size_weights_refresh_runtime_copy_and_hash(self):
        weights = self.checkpoint()
        target, before = core.stage_model(self.root, 'local', self.cfg.path('runtime_root'), self.cfg)
        path = self.folder / weights[0]
        path.write_bytes(b'fixture-weight-B')
        self.assertEqual(path.stat().st_size, (target / weights[0]).stat().st_size)
        _, after = core.stage_model(self.root, 'local', self.cfg.path('runtime_root'), self.cfg)
        self.assertEqual((target / weights[0]).read_bytes(), path.read_bytes())
        self.assertNotEqual(before['files_sha256'], after['files_sha256'])

    def test_missing_shard_and_missing_template_still_fail(self):
        weights = self.checkpoint(sharded=True)
        (self.folder / weights[0]).unlink()
        with self.assertRaisesRegex(ValueError, 'weight shard'):
            core.validate_model_source(self.cfg, 'local')
        self.checkpoint(sharded=True)
        (self.folder / 'tokenizer_config.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'chat template'):
            assets.check_model_files(self.root, 'local', self.cfg)

    def test_conflicting_layouts_fail_without_deleting_runtime(self):
        self.checkpoint(sharded=True)
        (self.folder / 'model.safetensors').write_bytes(b'old')
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            core.validate_model_source(self.cfg, 'local')
        (self.folder / 'model.safetensors').unlink()
        target = self.cfg.path('runtime_model_dir') / 'local_checkpoint'
        target.mkdir(parents=True)
        stale = target / 'model.safetensors'
        stale.write_bytes(b'old')
        with self.assertRaisesRegex(ValueError, 'Stale model layout'):
            core.stage_model(self.root, 'local', self.cfg.path('runtime_root'), self.cfg)
        self.assertEqual(stale.read_bytes(), b'old')

    def test_known_hf_receipt_mismatch_is_still_rejected(self):
        folder = self.cfg.path('model_dir') / 'hf_checkpoint'
        self.checkpoint(folder=folder)
        (folder / 'download_source.json').write_text(json.dumps({'repo_id': 'wrong/model', 'revision': 'fixed'}))
        with self.assertRaisesRegex(ValueError, 'source record'):
            core.validate_model_source(self.cfg, 'hf')

    def test_local_receipt_is_optional_but_existing_metadata_is_retained(self):
        self.checkpoint()
        recorded = {'repo_id': 'original/source', 'revision': 'original-revision'}
        (self.folder / 'download_source.json').write_text(json.dumps(recorded))
        _, identity = core.stage_model(self.root, 'local', self.cfg.path('runtime_root'), self.cfg)
        self.assertEqual(identity['recorded_source'], recorded)

    def test_invalid_existing_receipt_is_not_silently_ignored(self):
        self.checkpoint()
        (self.folder / 'download_source.json').write_text('null')
        with self.assertRaisesRegex(ValueError, 'Invalid model source record'):
            core.validate_model_source(self.cfg, 'local')

    def test_prepared_assets_accepts_local_model_without_source_receipt(self):
        self.checkpoint()
        settings = copy.deepcopy(self.cfg.settings)
        for source in settings['datasets'].values():
            source['count'] = 1
        cfg = EvalConfig(self.cfg.source, settings)
        data = cfg.path('data_dir')
        data.mkdir(parents=True)
        manifest = {'datasets': {}}
        for task, source in cfg.datasets.items():
            row = {'id': task, 'source_index': 0}
            if task == 'mmlu':
                row['fewshot'] = [{}] * 5
            path = data / f'{task}.jsonl'
            path.write_text(json.dumps(row) + '\n')
            manifest['datasets'][task] = dict(source, sha256=core.digest(path))
        (data / 'manifest.json').write_text(json.dumps(manifest))
        (data / 'mmlu_selection.json').write_text(json.dumps({'selected_test_indices': [0]}))
        result = assets.verify_prepared_assets(self.root, {'selected_test_indices': [0]}, cfg=cfg)
        self.assertEqual(set(result['models']), {'local'})

    def test_completed_local_sequence_rejects_changed_weights(self):
        self.checkpoint()
        run_name = 'local_math_full'
        cfg = self.cfg.updated(run={'run_name': run_name})
        _, identity = core.stage_model(self.root, 'local', cfg.path('runtime_root'), cfg)
        row = {'id': 'gsm8k/0'}
        manifest = {'datasets': {'gsm8k': {'count': 1}}}
        output = cfg.path('results_dir') / run_name / 'gsm8k'
        output.mkdir(parents=True)
        frozen = {'shared_configuration': cfg.effective(), 'task': 'gsm8k', 'full': True,
                  'question_ids': [row['id']], 'data': manifest['datasets']['gsm8k'],
                  'code_sha256': {}, 'model': identity}
        core.atomic_json(output / 'config.json', frozen)
        import hashlib
        signature = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
        record = {'status': 'completed', 'id': row['id'], 'config_sha256': signature,
                  'correct': True, 'response_tokens': 3, 'truncated': False, 'extraction_failed': False}
        core.atomic_json(output / 'records/000000.json', record)
        core.atomic_json(output / 'summary.json', core.summarize('gsm8k', [record], 1))
        core.verify_sequence_output(cfg, 'local', run_name, ['gsm8k'], manifest, {'gsm8k': [row]}, {}, True)
        (self.folder / 'model.safetensors').write_bytes(b'fixture-weight-B')
        with self.assertRaisesRegex(ValueError, 'Local model files differ'):
            core.verify_sequence_output(cfg, 'local', run_name, ['gsm8k'], manifest, {'gsm8k': [row]}, {}, True)


if __name__ == '__main__':
    unittest.main()
