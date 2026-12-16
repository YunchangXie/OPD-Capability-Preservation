"""CPU checks of multi-question generation, choice scoring, CLI and recovery."""

import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import eval_core as core
from eval_config import EvalConfig, load_config, parse_batch_overrides, command_batch_overrides
from notebook_utils import evaluation_paths

HERE = Path(__file__).resolve().parents[1]


class BatchConfigTests(unittest.TestCase):
    def test_legacy_config_defaults_to_one_and_overrides_merge_per_task(self):
        settings = copy.deepcopy(load_config().settings)
        settings['inference'].pop('batch_size')
        cfg = EvalConfig(HERE / 'eval_config.toml', settings)
        self.assertEqual(cfg.inference['batch_size'],
                         dict.fromkeys(('gsm8k', 'math500', 'ifeval', 'mmlu'), 1))
        cfg = cfg.updated(batch_sizes={'gsm8k': 4, 'mmlu': 3})
        cfg = cfg.updated(batch_sizes=parse_batch_overrides(['gsm8k=8', 'ifeval=2']))
        self.assertEqual(cfg.inference['batch_size'],
                         {'gsm8k': 8, 'math500': 1, 'ifeval': 2, 'mmlu': 3})

    def test_invalid_batch_sizes_and_duplicate_cli_values_are_rejected(self):
        for task, size in [('gsm8k', 0), ('math500', -1), ('ifeval', True),
                           ('mmlu', 1.5), ('mmlu', '2'), ('unknown', 2)]:
            with self.subTest(task=task, size=size), self.assertRaises(ValueError):
                load_config().updated(batch_sizes={task: size})
        for values in [['gsm8k=0'], ['math500=-1'], ['ifeval=true'], ['mmlu=1.5'],
                       ['unknown=2'], ['8'], ['gsm8k=2', 'gsm8k=4']]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                parse_batch_overrides(values)

    def test_notebook_commands_carry_effective_task_overrides(self):
        cfg = load_config().updated(batch_sizes={'gsm8k': 8, 'math500': 4, 'ifeval': 2, 'mmlu': 3})
        for suite in ('math', 'general'):
            command, _, _ = evaluation_paths(cfg, suite)
            self.assertEqual(command_batch_overrides(command),
                             {task: cfg.batch_size(task) for task in cfg.suites[suite]})
        self.assertEqual(command_batch_overrides(['python', '--batch-size=mmlu=8']), {'mmlu': 8})

    def test_cli_override_wins_over_toml_without_resetting_other_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'eval_config.toml'
            text = (HERE / 'eval_config.toml').read_text()
            text = text.replace('gsm8k = 8\n', 'gsm8k = 4\n').replace('mmlu = 1\n', 'mmlu = 3\n')
            path.write_text(text)
            cfg = load_config(path).updated(batch_sizes=parse_batch_overrides(['gsm8k=1']))
            self.assertEqual(cfg.inference['batch_size'],
                             {'gsm8k': 1, 'math500': 4, 'ifeval': 1, 'mmlu': 3})

    def test_bad_cli_values_fail_before_data_staging_or_model_loading(self):
        for values in [['unknown=2'], ['mmlu=0'], ['gsm8k=2', 'gsm8k=3']]:
            argv = ['eval']
            for value in values:
                argv += ['--batch-size', value]
            with self.subTest(values=values), patch('sys.argv', argv), \
                 patch('sys.stderr', new_callable=io.StringIO), \
                 patch.object(core, 'stage_model') as stage, patch.object(core, 'Engine') as engine:
                with self.assertRaises(SystemExit) as error:
                    core.main('general')
                self.assertEqual(error.exception.code, 2)
                stage.assert_not_called()
                engine.assert_not_called()

    def test_both_entrypoint_help_texts_show_full_batch_cli(self):
        for suite in ('math', 'general'):
            result = subprocess.run([sys.executable, str(HERE / f'eval_vanilla_{suite}.py'), '--help'],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            for flag in ('--batch-size TASK=N', '--model', '--full', '--run-name'):
                self.assertIn(flag, result.stdout)


class Inputs(dict):
    def to(self, device):
        return self


class GenerationTokenizer:
    eos_token_id = 1
    padding_side = 'right'  # Engine must set this before batched generation.
    prompts = {'short': [9, 8], 'long': [7, 6, 5, 4], 'medium': [8, 7, 6]}

    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def apply_chat_template(self, conversation, **kwargs):
        assert kwargs['enable_thinking'] is False
        return conversation[-1]['content']

    def __call__(self, texts, *, add_special_tokens, padding, return_tensors):
        assert self.padding_side == 'left' and padding and not add_special_tokens
        sequences = [self.prompts[text] for text in texts]
        width = max(map(len, sequences))
        return Inputs(input_ids=torch.tensor([[self.pad_token_id] * (width - len(seq)) + seq
                                              for seq in sequences]),
                      attention_mask=torch.tensor([[0] * (width - len(seq)) + [1] * len(seq)
                                                   for seq in sequences]))

    def decode(self, tokens, skip_special_tokens):
        return ' '.join(str(x) for x in tokens if x not in (0, 1, 2))


class GenerationModel:
    device = torch.device('cpu')

    def __init__(self, pad_token_id):
        self.config = SimpleNamespace(max_position_embeddings=128)
        self.pad = pad_token_id
        self.calls = 0

    def generate(self, input_ids, attention_mask, generation_config):
        self.calls += 1
        assert generation_config.max_new_tokens == 4
        assert generation_config.use_cache and not generation_config.do_sample
        assert generation_config.num_beams == 1
        answers = {8: [20, 1, self.pad, self.pad], 4: [21, 22, 23, 2], 6: [24, 25, 26, 27]}
        for seq, mask in zip(input_ids, attention_mask):
            assert mask[-1] == 1
            assert mask.tolist() == sorted(mask.tolist())
        suffix = torch.tensor([answers[int(seq[-1])] for seq in input_ids])
        return torch.cat([input_ids, suffix], dim=1)


class GenerationBatchTests(unittest.TestCase):
    def engine(self, pad=0):
        settings = copy.deepcopy(load_config().settings)
        settings['inference']['max_new_tokens'] = dict.fromkeys(('gsm8k', 'math500', 'ifeval'), 4)
        engine = object.__new__(core.Engine)
        engine.cfg = EvalConfig(HERE / 'eval_config.toml', settings)
        engine.tokenizer = GenerationTokenizer(pad)
        engine.model = GenerationModel(pad)
        engine.eos = [1, 2]
        return engine

    def test_all_generation_tasks_split_variable_prompts_eos_and_padding(self):
        for task, field in [('gsm8k', 'question'), ('math500', 'problem'), ('ifeval', 'prompt')]:
            for pad in (0, 1):  # Padding may be identical to EOS.
                with self.subTest(task=task, pad=pad), patch.dict('sys.modules', {
                        'transformers': SimpleNamespace(GenerationConfig=SimpleNamespace)}):
                    engine = self.engine(pad)
                    rows = [{field: name, 'id': name} for name in ('short', 'long', 'medium')]
                    results = engine.infer_batch(task, rows)
                    self.assertEqual(engine.model.calls, 1)
                    self.assertEqual([r['response_token_ids'] for r in results],
                                     [[20, 1], [21, 22, 23, 2], [24, 25, 26, 27]])
                    self.assertEqual([r['prompt_tokens'] for r in results], [2, 4, 3])
                    self.assertEqual([r['response_tokens'] for r in results], [2, 4, 4])
                    self.assertEqual([r['truncated'] for r in results], [False, False, True])
                    for row, result in zip(rows, results):
                        self.assertEqual(result['prompt_sha256'], hashlib.sha256(row[field].encode()).hexdigest())
                        single = engine.infer(task, row)
                        self.assertIn('generation_seconds', single)
                        self.assertNotIn('generation_seconds', result)
                        for key in ('response', 'response_tokens', 'prompt_tokens', 'truncated', 'stop_reason'):
                            self.assertEqual(result[key], single[key])

    def test_context_budget_is_checked_for_each_question_without_truncation(self):
        engine = self.engine()
        engine.model.config.max_position_embeddings = 6
        with patch.dict('sys.modules', {'transformers': SimpleNamespace(GenerationConfig=SimpleNamespace)}):
            with self.assertRaisesRegex(ValueError, 'long-id'):
                engine.infer_batch('gsm8k', [{'id': 'short-id', 'question': 'short'},
                                             {'id': 'long-id', 'question': 'long'}])
        self.assertEqual(engine.model.calls, 0)
        self.assertEqual(engine.infer_batch('gsm8k', []), [])


class MMLUBatchTests(unittest.TestCase):
    def test_variable_prefix_and_multitoken_candidate_scores_match_single_questions(self):
        suffixes = [[1], [2, 3], [4], [5, 6, 7]]
        prefixes = [[9, 8, 9], [9], [8, 8, 9, 8, 9]]
        probabilities = [[0.9, 0.3, 0.2, 0.1], [0.1, 0.95, 0.2, 0.1], [0.1, 0.2, 0.99, 0.3]]

        class Tokenizer:
            pad_token_id = 0

            def encode(self, text, add_special_tokens=False):
                return suffixes['ABCD'.index(text.strip())]

        class Model:
            device = torch.device('cpu')

            def __call__(self, input_ids, attention_mask, position_ids, use_cache, logits_to_keep):
                assert not use_cache
                batch, width = input_ids.shape
                logits = torch.full((batch, width, 10), -math.inf)
                for i in range(batch):
                    candidate = i % 4
                    suffix = suffixes[candidate]
                    real = input_ids[i][attention_mask[i].bool()].tolist()
                    prefix = real[:-len(suffix)]
                    question = prefixes.index(prefix)
                    assert real[-len(suffix):] == suffix
                    assert position_ids[i][attention_mask[i].bool()].tolist() == list(range(len(real)))
                    p = probabilities[question][candidate]
                    logits[i, :, 8] = 0.0
                    for j, token in enumerate(suffix):
                        position = width - len(suffix) - 1 + j
                        logits[i, position, 8] = math.log(1 - p)
                        logits[i, position, token] = math.log(p)
                return SimpleNamespace(logits=logits[:, -logits_to_keep:])

        batch = core.continuation_scores_batch(Model(), Tokenizer(), prefixes)
        self.assertEqual([max(range(4), key=lambda i: scores[i]) for scores in batch], [0, 1, 2])
        for question, prefix in enumerate(prefixes):
            single = core.continuation_scores(Model(), Tokenizer(), prefix)
            for candidate in range(4):
                self.assertAlmostEqual(batch[question][candidate], single[candidate], places=6)
                expected = len(suffixes[candidate]) * math.log(probabilities[question][candidate])
                self.assertAlmostEqual(batch[question][candidate], expected, places=5)

    def test_engine_returns_one_mmlu_prediction_per_question(self):
        engine = object.__new__(core.Engine)
        engine.cfg = load_config()
        engine.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=128))
        engine.tokenizer = Mock(pad_token_id=0)
        engine.tokenizer.return_value = {'input_ids': [[9, 8], [9, 8, 7, 6]]}
        engine.tokenizer.encode.return_value = [32]
        rows = [{'id': 'first', 'answer': 1}, {'id': 'second', 'answer': 3}]
        with patch.object(core, 'render_prompt', side_effect=['first-prompt', 'second-prompt']), \
             patch.object(core, 'continuation_scores_batch', return_value=[[-3, -1, -4, -5], [-4, -3, -2, -1]]):
            results = engine.infer_batch('mmlu', rows)
        self.assertEqual([r['predicted'] for r in results], ['B', 'D'])
        self.assertTrue(all(r['correct'] for r in results))
        self.assertEqual([r['prompt_tokens'] for r in results], [2, 4])
        engine.tokenizer.apply_chat_template.assert_not_called()


class BatchRecoveryTests(unittest.TestCase):
    def rows(self, count=5):
        return [{'id': f'gsm8k/{i}', 'source_index': i, 'answer': f'#### {i}'} for i in range(count)]

    def infer(self, task, rows):
        return [{'response': row['answer'], 'response_tokens': 3, 'truncated': False} for row in rows]

    def test_whole_batch_is_saved_before_grader_failure_and_reused_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            cfg = load_config().updated(batch_sizes={'gsm8k': 3})
            rows = self.rows()
            infer = Mock(side_effect=self.infer)
            with patch.object(core, 'grade', side_effect=RuntimeError('scorer interrupted')):
                with self.assertRaisesRegex(RuntimeError, 'scorer interrupted'):
                    core.evaluate_task('gsm8k', rows, folder, 'signature', cfg, infer)
            records = sorted((folder / 'records').glob('*.json'))
            self.assertEqual(len(records), 3)
            self.assertTrue(all(json.loads(p.read_text())['status'] == 'generated' for p in records))
            completed = core.evaluate_task('gsm8k', rows, folder, 'signature', cfg, infer)
            self.assertEqual([len(call.args[1]) for call in infer.call_args_list], [3, 2])
            self.assertTrue(all(r['correct'] for r in completed))
            self.assertEqual([r['id'] for r in completed], [row['id'] for row in rows])
            core.evaluate_task('gsm8k', rows, folder, 'signature', cfg, infer)
            self.assertEqual(infer.call_count, 2)

    def test_interruption_between_batches_resumes_only_missing_items(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            cfg = load_config().updated(batch_sizes={'gsm8k': 2})
            rows = self.rows()
            infer = Mock(side_effect=[self.infer('gsm8k', rows[:2]), RuntimeError('runtime gone')])
            with self.assertRaisesRegex(RuntimeError, 'runtime gone'):
                core.evaluate_task('gsm8k', rows, folder, 'signature', cfg, infer)
            resumed = Mock(side_effect=self.infer)
            completed = core.evaluate_task('gsm8k', rows, folder, 'signature', cfg, resumed)
            self.assertEqual([[r['id'] for r in call.args[1]] for call in resumed.call_args_list],
                             [['gsm8k/2', 'gsm8k/3'], ['gsm8k/4']])
            self.assertEqual(len(completed), 5)

    def test_invalid_saved_record_is_rejected_before_any_new_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            core.atomic_json(folder / 'records/000003.json',
                             {'id': 'wrong', 'config_sha256': 'signature', 'status': 'completed'})
            infer = Mock()
            with self.assertRaisesRegex(ValueError, 'Resume record'):
                core.evaluate_task('gsm8k', self.rows(), folder, 'signature', load_config(), infer)
            infer.assert_not_called()

    def test_wrong_batch_result_count_does_not_publish_misaligned_records(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            cfg = load_config().updated(batch_sizes={'gsm8k': 2})
            with self.assertRaisesRegex(ValueError, 'result count'):
                core.evaluate_task('gsm8k', self.rows(), folder, 'signature', cfg, lambda task, rows: [])
            self.assertFalse((folder / 'records').exists())


class BatchEntryPointTests(unittest.TestCase):
    def test_math_and_general_entrypoints_use_batches_and_freeze_cli_overrides(self):
        for suite in ('math', 'general'):
            for size in (1, 2):
                with self.subTest(suite=suite, size=size), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory).resolve()
                    cfg = load_config(root=root)
                    data = cfg.path('data_dir')
                    data.mkdir(parents=True)
                    manifest = {'datasets': {}}
                    for task in cfg.suites[suite]:
                        rows = []
                        for i in range(3):
                            row = {'id': f'{task}/{i}', 'source_index': i}
                            if task == 'gsm8k':
                                row.update(question='Find 2.', answer='#### 2')
                            elif task == 'math500':
                                row.update(problem='Find 2.', answer='2')
                            elif task == 'ifeval':
                                row.update(key=i, prompt='Include alpha.', kwargs=[{'keywords': ['alpha']}],
                                           instruction_id_list=['keywords:existence'])
                            else:
                                row.update(question='Find 2.', choices=['1', '2', '3', '4'], answer=1,
                                           subject='college_mathematics',
                                           fewshot=[{'question': 'Find 2.', 'choices': ['1','2','3','4'], 'answer': 1}] * 5)
                            rows.append(row)
                        path = data / f'{task}.jsonl'
                        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                        manifest['datasets'][task] = {'count': 3, 'sha256': core.digest(path)}
                    (data / 'manifest.json').write_text(json.dumps(manifest))
                    engine = Mock()

                    def infer(task, rows):
                        if task == 'mmlu':
                            return [{'predicted': 'B', 'gold': 'B', 'correct': True,
                                     'scores': dict(zip('ABCD', [-2, -1, -3, -4]))} for row in rows]
                        text = {'gsm8k': '#### 2', 'math500': r'\boxed{2}', 'ifeval': 'alpha'}[task]
                        return [{'response': text, 'response_tokens': 3, 'truncated': False} for row in rows]

                    engine.infer_batch.side_effect = infer
                    argv = ['eval', '--root', str(root), '--full']
                    for task in cfg.suites[suite]:
                        argv += ['--batch-size', f'{task}={size}']
                    with patch('sys.argv', argv), patch('torch.cuda.is_available', return_value=True), \
                         patch('torch.cuda.get_device_name', return_value='CPU_TEST_ONLY'), \
                         patch.object(core, 'stage_model', return_value=(Path('fixture'), {'revision': 'test'})), \
                         patch.object(core, 'Engine', return_value=engine):
                        entry = HERE / f'eval_vanilla_{suite}.py'
                        runpy.run_path(str(entry), run_name='__main__')
                        expected_sizes = ([1, 1, 1] if size == 1 else [2, 1]) * 2
                        self.assertEqual([len(c.args[1]) for c in engine.infer_batch.call_args_list], expected_sizes)
                        output = cfg.path('results_dir') / f'Qwen3-1.7B_fp32_{suite}_full'
                        for task in cfg.suites[suite]:
                            frozen = json.loads((output / task / 'config.json').read_text())
                            self.assertEqual(frozen['batch_size'], size)
                            self.assertEqual(frozen['shared_configuration']['settings']['inference']['batch_size'][task], size)
                            self.assertEqual(json.loads((output / task / 'summary.json').read_text())['accuracy'], 1.0)
                        # Changing just the batch override must not reuse these results.
                        argv[-1] = f'{cfg.suites[suite][-1]}={size + 1}'
                        with self.assertRaisesRegex(ValueError, 'Run configuration differs'):
                            runpy.run_path(str(entry), run_name='__main__')


class TinyQwenIntegrationTests(unittest.TestCase):
    def test_actual_qwen3_generation_and_full_logit_mmlu_reference(self):
        try:
            from transformers import Qwen3Config, Qwen3ForCausalLM
        except ImportError:
            # Run optional model-library dependencies in a fresh interpreter so
            # their Hub version cannot conflict with asset-preparation tests.
            libraries = os.environ.get('OPD_QWEN_TEST_PYTHONPATH')
            if libraries:
                env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1',
                       'PYTHONPATH': os.pathsep.join([str(HERE / 'tests'), str(HERE), libraries])}
                env.pop('OPD_QWEN_TEST_PYTHONPATH', None)
                result = subprocess.run(
                    [sys.executable, '-m', 'unittest',
                     'test_batching.TinyQwenIntegrationTests.test_actual_qwen3_generation_and_full_logit_mmlu_reference'],
                    cwd=HERE, env=env, capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotIn('skipped=', result.stderr, 'The configured optional library path must provide Qwen3.')
                return
            self.skipTest('Optional integration check requires Transformers with Qwen3 support.')
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.manual_seed(42)
        config = Qwen3Config(vocab_size=48, hidden_size=16, intermediate_size=32,
                            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                            head_dim=8, max_position_embeddings=128, sliding_window=None,
                            pad_token_id=0, eos_token_id=1, bos_token_id=2,
                            tie_word_embeddings=True)
        config._attn_implementation = 'sdpa'
        model = Qwen3ForCausalLM(config).eval()

        class Tokenizer(GenerationTokenizer):
            suffixes = {' A': [32], ' B': [33, 36], ' C': [34], ' D': [35, 37, 38]}

            def encode(self, text, add_special_tokens=False):
                return self.suffixes[text]

        tokenizer = Tokenizer(0)
        engine = GenerationBatchTests().engine()
        engine.tokenizer = tokenizer
        engine.model = model
        for task, field in [('gsm8k', 'question'), ('math500', 'problem'), ('ifeval', 'prompt')]:
            rows = [{field: text, 'id': text} for text in ('short', 'long', 'medium')]
            many = engine.infer_batch(task, rows)
            for row, batched in zip(rows, many):
                single = engine.infer(task, row)
                for key in ('response_token_ids', 'prompt_tokens', 'prompt_sha256', 'truncated'):
                    self.assertEqual(single[key], batched[key], (task, key))
        prefixes = [[9, 8], [9, 8, 7, 6, 5], [9, 8, 7]]
        many = core.continuation_scores_batch(model, tokenizer, prefixes)
        for question, prefix in enumerate(prefixes):
            single = core.continuation_scores(model, tokenizer, prefix)
            for candidate, suffix in enumerate(tokenizer.suffixes.values()):
                ids = torch.tensor([prefix + suffix])
                with torch.inference_mode():
                    logits = model(input_ids=ids, use_cache=False).logits
                start = len(prefix) - 1
                reference = -torch.nn.functional.cross_entropy(
                    logits[0, start:start + len(suffix)].float(), torch.tensor(suffix), reduction='sum').item()
                self.assertAlmostEqual(many[question][candidate], reference, delta=1e-5)
                self.assertAlmostEqual(many[question][candidate], single[candidate], delta=1e-5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
