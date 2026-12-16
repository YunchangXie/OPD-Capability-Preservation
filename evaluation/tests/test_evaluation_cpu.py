"""CPU tests of grading, continuation indexing, and interrupted-run recovery."""

import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import eval_core as core


def mmlu_row():
    return {
        'id': 'mmlu/all/test/0', 'source_index': 0, 'subject': 'college_mathematics',
        'question': 'What is 2 + 2?', 'choices': ['5', '4', '6', '7'], 'answer': 1,
        'fewshot': [
            {'question': f'Development example {i}', 'choices': ['a', 'b', 'c', 'd'],
             'answer': i % 4}
            for i in range(5)
        ],
    }


class PromptTests(unittest.TestCase):
    def test_shared_engine_loads_fp32_on_transformers_4_and_5(self):
        import torch
        for release, dtype_key in [('4.51.3', 'torch_dtype'), ('5.0.0', 'dtype')]:
            with self.subTest(release=release):
                parameter = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
                model = Mock()
                model.requires_grad_.return_value = model
                model.eval.return_value = model
                model.parameters.side_effect = lambda: iter([parameter])
                model.generation_config.eos_token_id = 1
                model.device = 'CPU_TEST_ONLY'
                tokenizer = Mock(pad_token_id=0, eos_token_id=1)
                tokenizer.convert_tokens_to_ids.return_value = 2
                auto_model = Mock()
                auto_model.from_pretrained.return_value = model
                auto_tokenizer = Mock()
                auto_tokenizer.from_pretrained.return_value = tokenizer
                module = SimpleNamespace(__version__=release, AutoModelForCausalLM=auto_model,
                                         AutoTokenizer=auto_tokenizer)
                with patch.dict('sys.modules', {'transformers': module}), \
                     patch('torch.cuda.is_available', return_value=True):
                    core.Engine(Path('unused'))
                kwargs = auto_model.from_pretrained.call_args.kwargs
                self.assertIs(kwargs[dtype_key], torch.float32)
                self.assertNotIn('dtype' if dtype_key == 'torch_dtype' else 'torch_dtype', kwargs)
                self.assertEqual(kwargs['device_map'], {'': 0})

    def test_mmlu_scores_at_final_answer_without_chat_boundary_or_gold(self):
        tokenizer = Mock()
        row = mmlu_row()
        text = core.render_prompt(tokenizer, 'mmlu', row)
        tokenizer.apply_chat_template.assert_not_called()
        self.assertTrue(text.startswith(
            'The following are multiple choice questions (with answers) about college mathematics.\n\n'))
        self.assertTrue(text.endswith('What is 2 + 2?\nA. 5\nB. 4\nC. 6\nD. 7\nAnswer:'))
        self.assertEqual(text.count('\nAnswer:'), 6)
        for i, example in enumerate(row['fewshot']):
            self.assertIn(core.mcq_text(example, True), text)
        for answer in range(4):
            self.assertEqual(core.render_prompt(tokenizer, 'mmlu', dict(row, answer=answer)), text)

    def test_generation_tasks_keep_their_non_thinking_chat_template(self):
        for task, row in [('gsm8k', {'question': 'Question'}),
                          ('math500', {'problem': 'Problem'}),
                          ('ifeval', {'prompt': 'Instructions'})]:
            with self.subTest(task=task):
                tokenizer = Mock()
                tokenizer.apply_chat_template.return_value = 'CHAT_RENDERED'
                self.assertEqual(core.render_prompt(tokenizer, task, row), 'CHAT_RENDERED')
                tokenizer.apply_chat_template.assert_called_once_with(
                    core.messages(task, row), tokenize=False,
                    add_generation_prompt=True, enable_thinking=False)

    def test_engine_passes_raw_completion_tokens_to_mmlu_scorer(self):
        import hashlib
        import torch

        class Inputs(dict):
            def to(self, device):
                return self

        tokenizer = Mock()
        tokenizer.apply_chat_template.side_effect = AssertionError('Unexpected chat template')
        tokenizer.return_value = {'input_ids': [[9, 8, 9]]}
        tokenizer.encode.return_value = [32]
        engine = object.__new__(core.Engine)
        engine.tokenizer = tokenizer
        engine.model = SimpleNamespace(device=torch.device('cpu'),
                                       config=SimpleNamespace(max_position_embeddings=128))
        row = mmlu_row()
        with patch.object(core, 'continuation_scores_batch', return_value=[[-4.0, -0.1, -3.0, -2.0]]) as scorer:
            result = engine.infer('mmlu', row)
        text = tokenizer.call_args.args[0][0]
        self.assertTrue(text.endswith('\nAnswer:'))
        tokenizer.assert_called_once_with([text], add_special_tokens=False)
        tokenizer.apply_chat_template.assert_not_called()
        scorer.assert_called_once_with(engine.model, tokenizer, [[9, 8, 9]])
        self.assertEqual(result['predicted'], 'B')
        self.assertTrue(result['correct'])
        self.assertEqual(result['prompt_sha256'], hashlib.sha256(text.encode()).hexdigest())


class GradingTests(unittest.TestCase):
    def test_gsm_marker_and_numeric_normalization(self):
        self.assertEqual(core.gsm_answer('Work: 2 + 3.\n#### 1,200.00'), '1.2E+3')
        self.assertEqual(core.gsm_answer(r'\boxed{42}'), '42')
        self.assertIsNone(core.gsm_answer('I calculated 42 but have no final answer.'))
        self.assertIsNone(core.gsm_answer('#### 1/2'))
        self.assertEqual(core.gsm_answer('#### 1\nCorrection: #### 2'), '2')

    def test_math_equivalence_and_incorrect_answer(self):
        for gold, answer, expected in [
            (r'\frac{1}{2}', r'\boxed{0.5}', True),
            (r'\sqrt{12}', r'\boxed{2\sqrt{3}}', True),
            ('x+1', r'\boxed{1+x}', True),
            ('2', r'\boxed{3}', False),
        ]:
            with self.subTest(gold=gold):
                self.assertEqual(core.grade('math500', {'answer': gold, 'id': 'test'}, answer)['correct'], expected)

    def test_official_instruction_checker(self):
        row = {'key': 1, 'prompt': 'Include alpha.',
               'instruction_id_list': ['keywords:existence'], 'kwargs': [{'keywords': ['alpha']}]}
        self.assertTrue(core.grade('ifeval', row, 'alpha')['strict_prompt'])
        self.assertTrue(core.grade('ifeval', row, 'alpha')['loose_prompt'])
        self.assertFalse(core.grade('ifeval', row, 'beta')['strict_prompt'])

    def test_no_test_answer_in_prompt(self):
        row = {'question': 'QUESTION', 'answer': 'SECRET_TEST_GOLD', 'problem': 'PROBLEM'}
        self.assertNotIn('SECRET_TEST_GOLD', json.dumps(core.messages('gsm8k', row)))
        self.assertNotIn('SECRET_TEST_GOLD', json.dumps(core.messages('math500', row)))

    def test_domain_and_non_math_summary(self):
        rows = [{'subject': 'college_mathematics', 'correct': True},
                {'subject': 'philosophy', 'correct': False},
                {'subject': 'high_school_psychology', 'correct': True}]
        result = core.summarize('mmlu', rows, 3)
        self.assertEqual(result['non_math'], {'count': 2, 'accuracy': 0.5})
        self.assertEqual(result['by_domain']['humanities']['accuracy'], 0.0)


class ContinuationTests(unittest.TestCase):
    def test_multitoken_candidates_exclude_prompt_and_padding(self):
        import torch
        suffixes = [[1], [2, 3], [4], [5, 6, 7]]
        probabilities = [0.55, 0.9, 0.7, 0.99]
        prefix = [9, 8, 9]

        class Tokenizer:
            pad_token_id = 0

            def encode(self, text, add_special_tokens=False):
                return suffixes['ABCD'.index(text.strip())]

        class Model:
            device = torch.device('cpu')

            def __call__(self, input_ids, attention_mask, position_ids, use_cache, logits_to_keep):
                batch, width = input_ids.shape
                logits = torch.full((batch, width, 10), -math.inf)
                for i, suffix in enumerate(suffixes):
                    expected_mask = [0] * (width - len(prefix) - len(suffix)) + [1] * (len(prefix) + len(suffix))
                    assert attention_mask[i].tolist() == expected_mask
                    logits[i, :, 8] = 0.0
                    for j, token in enumerate(suffix):
                        position = width - len(suffix) - 1 + j
                        logits[i, position, 8] = math.log(1 - probabilities[i])
                        logits[i, position, token] = math.log(probabilities[i])
                from types import SimpleNamespace
                return SimpleNamespace(logits=logits[:, -logits_to_keep:, :])

        scores = core.continuation_scores(Model(), Tokenizer(), prefix)
        for i, score in enumerate(scores):
            self.assertAlmostEqual(score, len(suffixes[i]) * math.log(probabilities[i]), places=5)
        self.assertEqual(max(range(4), key=lambda i: scores[i]), 3)


class RecoveryTests(unittest.TestCase):
    def test_mmlu_run_records_new_protocol_and_refuses_legacy_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'data/opd_eval_v1'
            data.mkdir(parents=True)
            row = mmlu_row()
            path = data / 'mmlu.jsonl'
            path.write_text(json.dumps(row) + '\n')
            manifest = {'datasets': {'mmlu': {'count': 1, 'sha256': core.digest(path)}}}
            (data / 'manifest.json').write_text(json.dumps(manifest))
            engine = Mock()
            engine.infer_batch.return_value = [{
                'scores': {'A': -4.0, 'B': -0.1, 'C': -3.0, 'D': -2.0},
                'predicted': 'B', 'gold': 'B', 'correct': True,
            }]
            argv = ['eval', '--root', str(root), '--limit', '1']
            with patch('sys.argv', argv), patch('torch.cuda.is_available', return_value=True), \
                 patch('torch.cuda.get_device_name', return_value='CPU_TEST_ONLY'), \
                 patch.object(core, 'stage_model', return_value=(Path('unused'), {'revision': 'test'})), \
                 patch.object(core, 'Engine', return_value=engine):
                core.main(('mmlu',))
                task_dir = root / 'results/Qwen3-1.7B_fp32_smoke1/mmlu'
                config_path = task_dir / 'config.json'
                config = json.loads(config_path.read_text())
                self.assertEqual(config['protocol_version'], 2)
                self.assertEqual(config['mmlu_prompt_format'], 'raw_completion_5shot')
                self.assertIsNone(config['enable_thinking'])
                core.main(('mmlu',))
                engine.infer_batch.assert_called_once_with('mmlu', [row])
                legacy = dict(config, protocol_version=1, enable_thinking=False,
                              prompt_template='5-shot subject MCQ')
                del legacy['mmlu_prompt_format']
                core.atomic_json(config_path, legacy)
                with self.assertRaisesRegex(ValueError, 'Run configuration differs'):
                    core.main(('mmlu',))
                self.assertEqual(engine.infer_batch.call_count, 1)

    def test_saved_generation_is_not_regenerated_after_scorer_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'data/opd_eval_v1'
            data.mkdir(parents=True)
            row = {'id': 'gsm8k/main/test/0', 'source_index': 0,
                   'question': 'Find the answer.', 'answer': 'Calculation.\n#### 42'}
            path = data / 'gsm8k.jsonl'
            path.write_text(json.dumps(row) + '\n')
            manifest = {'datasets': {'gsm8k': {'count': 1, 'sha256': core.digest(path)}}}
            (data / 'manifest.json').write_text(json.dumps(manifest))
            calls = []

            class Engine:
                def __init__(self, model_dir, cfg=None):
                    pass

                def infer_batch(self, task, items):
                    calls.extend(item['id'] for item in items)
                    return [{'response': '#### 42', 'response_tokens': 3,
                             'response_token_ids': [1, 2, 3], 'truncated': False} for item in items]

            original_grade = core.grade

            def broken_grader(task, item, response, cfg=None):
                if response == '#### 42':
                    raise RuntimeError('simulated interruption after raw generation was saved')
                return original_grade(task, item, response, cfg)

            argv = ['eval', '--root', str(root), '--limit', '1']
            with patch('sys.argv', argv), patch('torch.cuda.is_available', return_value=True), \
                 patch('torch.cuda.get_device_name', return_value='CPU_TEST_ONLY'), \
                 patch.object(core, 'stage_model', return_value=(Path('unused'), {'revision': 'test'})), \
                 patch.object(core, 'Engine', Engine):
                with patch.object(core, 'grade', side_effect=broken_grader):
                    with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                        core.main(('gsm8k',))
                record_path = root / 'results/Qwen3-1.7B_fp32_smoke1/gsm8k/records/000000.json'
                self.assertEqual(json.loads(record_path.read_text())['status'], 'generated')
                core.main(('gsm8k',))
                self.assertEqual(calls, ['gsm8k/main/test/0'])
                self.assertEqual(json.loads(record_path.read_text())['status'], 'completed')

    def test_resume_refuses_changed_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            core.freeze(path, {'dtype': 'float32'})
            core.freeze(path, {'dtype': 'float32'})
            with self.assertRaises(ValueError):
                core.freeze(path, {'dtype': 'bfloat16'})


if __name__ == '__main__':
    unittest.main(verbosity=2)
