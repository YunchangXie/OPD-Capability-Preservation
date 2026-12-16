"""CPU checks for accuracy grading, full-answer generation, and evaluation records."""

import asyncio
import gc
import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from opd_verl.config import ROOT
from opd_verl.evaluation import (
    INSTRUCTION,
    accuracy_metrics,
    check_evaluation,
    flexible_answer,
    load_validation,
    parse_answer,
)
from opd_verl.evaluation_runtime import fit_with_explicit_tracking, generate_records, make_task_runner
from scripts.data.prepare_gsm8k_validation import native_rows, serialize_rows, validate_disjoint


@pytest.mark.parametrize('record', json.loads(
    (ROOT / 'tests/fixtures/gsm8k_legacy_grading.json').read_text())['examples'])
def test_scoring_matches_previous_gsm8k_protocol(record):
    assert parse_answer(record['text']) == record['strict']
    assert flexible_answer(record['text']) == record['flexible']


def test_frozen_membership_and_training_overlap_rejection():
    source = [{'question': f'Question {index}', 'answer': '#### 7'} for index in range(7473)]
    rows, digest = native_rows(source)
    assert len(rows) == 256 and rows[0]['source_index'] == 1865
    assert len({row['source_index'] for row in rows}) == 256
    assert len(digest) == 64
    validate_disjoint(rows, [[{'role': 'user', 'content': 'Other question'}]])
    with pytest.raises(ValueError, match='overlaps 1'):
        validate_disjoint(rows, [[{'role': 'user', 'content': '  ' + rows[0]['question'] + '\n'}]])


def test_validation_hash_and_prompt_integrity(tmp_path):
    rows, _ = native_rows([{'question': f'Q {i}', 'answer': '#### 7'} for i in range(7473)])
    path = tmp_path / 'validation.jsonl'
    payload = serialize_rows(rows)
    path.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    assert len(load_validation(path, expected_sha256=sha, samples=8)) == 8
    path.write_bytes(payload + b'\n')
    with pytest.raises(ValueError, match='hash'):
        load_validation(path, expected_sha256=sha)


class Tokenizer:
    eos_token_id = 9

    def convert_tokens_to_ids(self, token):
        return 10

    def apply_chat_template(self, prompt, **kwargs):
        assert kwargs['enable_thinking'] is False
        return [1, 2]

    def decode(self, tokens, **kwargs):
        return 'Calculation: 7. #### 7'


def test_full_answer_evaluation_exceeds_prefix_cap_and_uses_only_student_client():
    calls = []

    class Client:
        async def generate(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(token_ids=[3] * 300, stop_reason='completed')

    row = {'source_index': 1, 'question': 'Q', 'answer': '#### 7',
           'prompt': [{'role': 'system', 'content': INSTRUCTION}, {'role': 'user', 'content': 'Q'}]}
    records = asyncio.run(generate_records(
        Client(), Tokenizer(), [row], response_length=2048, concurrency=8, prompt_length=1024,
    ))
    assert records[0]['correct'] and records[0]['strict_correct']
    assert records[0]['response_tokens'] == 300 > 256
    assert not records[0]['truncated']
    params = calls[0]['sampling_params']
    assert params['max_tokens'] == 2048 and params['temperature'] == 0
    assert params['logprobs'] is False
    assert accuracy_metrics(records, records)['eval/accuracy'] == 1


@pytest.mark.parametrize('tokens,reason', [([], 'completed'), ([1], 'aborted'), ([1] * 2049, 'completed')])
def test_evaluation_rejects_incomplete_generations(tokens, reason):
    class Client:
        async def generate(self, **kwargs):
            return SimpleNamespace(token_ids=tokens, stop_reason=reason)
    row = {'source_index': 1, 'question': 'Q', 'answer': '#### 7', 'prompt': []}
    with pytest.raises(ValueError, match='validation generation'):
        asyncio.run(generate_records(Client(), Tokenizer(), [row], response_length=2048,
                                     concurrency=8, prompt_length=1024))


@pytest.mark.parametrize('fail', [False, True])
def test_custom_runner_only_replaces_validation_and_restores_native_class(monkeypatch, fail):
    import opd_verl.evaluation_runtime as runtime

    class NativeTrainer:
        def training_update(self):
            return 'native update'

    native = ModuleType('verl.trainer.main_ppo')
    native.RayPPOTrainer = NativeTrainer

    class TaskRunner:
        def run(self, config):
            trainer = native.RayPPOTrainer()
            assert trainer.training_update() == 'native update'
            if fail:
                raise RuntimeError('failure')
            return trainer._validate()

    native.TaskRunner = TaskRunner
    parent = ModuleType('verl.trainer')
    parent.main_ppo = native
    monkeypatch.setitem(sys.modules, 'verl', ModuleType('verl'))
    monkeypatch.setitem(sys.modules, 'verl.trainer', parent)
    monkeypatch.setitem(sys.modules, 'verl.trainer.main_ppo', native)
    monkeypatch.setitem(sys.modules, 'ray', SimpleNamespace(remote=lambda **kw: lambda cls: cls))
    monkeypatch.setattr(runtime, 'run_validation', lambda trainer, options: options)
    runner = make_task_runner({'samples': 256})()
    if fail:
        with pytest.raises(RuntimeError, match='failure'):
            runner.run(None)
    else:
        assert runner.run(None) == {'samples': 256}
    assert native.RayPPOTrainer is NativeTrainer


def test_missing_scheduled_evaluation_is_detected(tmp_path):
    (tmp_path / 'metrics.jsonl').write_text(json.dumps({'step': 0, 'data': {'eval/accuracy': 0.5}}) + '\n')
    with pytest.raises(ValueError, match='scheduled'):
        check_evaluation(tmp_path, 1250)


@pytest.mark.parametrize('training_fails, finish_fails', [(False, False), (True, False), (False, True)])
def test_tracking_finishes_once_outside_async_gc_and_restores_factory(
        monkeypatch, training_fails, finish_fails):
    calls = []

    class Backend:
        def __init__(self, name):
            self.name = name

        def finish(self, **kwargs):
            # W&B's synchronous finish rejects calls from an active async loop.
            with pytest.raises(RuntimeError):
                asyncio.get_running_loop()
            calls.append((self.name, kwargs))
            if self.name == 'wandb' and finish_fails:
                raise ValueError('upload failure')

    class NativeTracking:
        def __init__(self):
            self.logger = {name: Backend(name) for name in ('wandb', 'file')}
            self.cycle = self

        def __del__(self):
            for name, backend in self.logger.items():
                backend.finish(**({'exit_code': 0} if name == 'wandb' else {}))

    module = ModuleType('verl.utils.tracking')
    module.Tracking = NativeTracking
    parent = ModuleType('verl.utils')
    parent.tracking = module
    monkeypatch.setitem(sys.modules, 'verl', ModuleType('verl'))
    monkeypatch.setitem(sys.modules, 'verl.utils', parent)
    monkeypatch.setitem(sys.modules, 'verl.utils.tracking', module)

    def fit():
        module.Tracking()

        async def validation():
            gc.collect()
            assert calls == []

        asyncio.run(validation())
        if training_fails:
            raise ValueError('training failure')
        return 'trained'

    if training_fails:
        with pytest.raises(ValueError, match='training failure'):
            fit_with_explicit_tracking(fit)
    elif finish_fails:
        with pytest.raises(RuntimeError, match='tracking finalization failed'):
            fit_with_explicit_tracking(fit)
    else:
        assert fit_with_explicit_tracking(fit) == 'trained'
    assert module.Tracking is NativeTracking
    gc.collect()
    assert calls == [('wandb', {'exit_code': int(training_fails)}), ('file', {})]


def test_accuracy_and_logged_record_integrity(tmp_path):
    baseline = [
        {'source_index': 1, 'correct': True, 'strict_correct': True, 'strict_format': True,
         'predicted': '7', 'response_tokens': 10, 'truncated': False},
        {'source_index': 2, 'correct': False, 'strict_correct': False, 'strict_format': True,
         'predicted': '8', 'response_tokens': 20, 'truncated': False},
    ]
    current = [dict(baseline[0], correct=False, strict_correct=False),
               dict(baseline[1], correct=True, strict_correct=True)]
    metrics = accuracy_metrics(current, baseline)
    assert metrics['eval/accuracy'] == metrics['eval/strict_accuracy'] == 0.5
    assert metrics['eval/wrong_to_right'] == metrics['eval/right_to_wrong'] == 1
    assert metrics['eval/accuracy_delta'] == 0
    assert metrics['eval/mean_response_tokens'] == 15
    (tmp_path / 'validation').mkdir()
    entries = []
    for step, records in [(0, baseline), (25, current)]:
        (tmp_path / 'validation' / f'{step}.jsonl').write_text(
            ''.join(json.dumps(row) + '\n' for row in records))
        entries.append({'step': step, 'data': dict(accuracy_metrics(records, baseline),
                                                 **{'eval/response_cap': 2048})})
    path = tmp_path / 'metrics.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in entries))
    assert check_evaluation(tmp_path, 25, samples=2)['rounds'] == 2
    entries[-1]['data']['eval/accuracy'] = 0.7
    path.write_text(''.join(json.dumps(row) + '\n' for row in entries))
    with pytest.raises(ValueError, match='disagree'):
        check_evaluation(tmp_path, 25, samples=2)


def test_stale_student_weight_version_is_rejected():
    class Client:
        async def generate(self, **kwargs):
            return SimpleNamespace(token_ids=[3], stop_reason='completed', extra_fields={'global_steps': 1})
    row = {'source_index': 1, 'question': 'Q', 'answer': '#### 7', 'prompt': []}
    with pytest.raises(ValueError, match='weight version'):
        asyncio.run(generate_records(Client(), Tokenizer(), [row], response_length=2048,
                                     concurrency=8, prompt_length=1024, expected_step=25))


def test_evaluation_runtime_writes_answers_and_logs_correct_scores(tmp_path, monkeypatch):
    from opd_verl.evaluation_runtime import run_validation

    rows, _ = native_rows([{'question': f'Q {i}', 'answer': '#### 7'} for i in range(7473)])
    path = tmp_path / 'questions.jsonl'
    payload = serialize_rows(rows)
    path.write_bytes(payload)
    loop = asyncio.new_event_loop()
    fake = ModuleType('verl.utils.ray_utils')
    fake.get_event_loop = lambda: loop
    monkeypatch.setitem(sys.modules, 'verl', ModuleType('verl'))
    monkeypatch.setitem(sys.modules, 'verl.utils', ModuleType('verl.utils'))
    monkeypatch.setitem(sys.modules, 'verl.utils.ray_utils', fake)
    logs = []

    class Client:
        async def generate(self, **kwargs):
            return SimpleNamespace(token_ids=[3, 9], stop_reason='completed',
                                   extra_fields={'global_steps': 0})

    trainer = SimpleNamespace(
        global_steps=0, tokenizer=Tokenizer(),
        config=SimpleNamespace(data=SimpleNamespace(val_files=[str(path)], max_prompt_length=1024),
                               trainer=SimpleNamespace(validation_data_dir=str(tmp_path / 'answers'))),
        llm_server_manager=SimpleNamespace(get_client=lambda: Client()),
        _maybe_log_val_generations=lambda **kwargs: logs.append(kwargs),
    )
    options = {'file_sha256': hashlib.sha256(payload).hexdigest(), 'samples': 8,
               'response_length': 2048, 'concurrency': 8}
    try:
        metrics = run_validation(trainer, options)
    finally:
        loop.close()
    assert metrics['eval/accuracy'] == metrics['eval/strict_accuracy'] == 1
    assert metrics['eval/num_examples'] == 8 and metrics['eval/accuracy_delta'] == 0
    answers = [json.loads(line) for line in (tmp_path / 'answers/0.jsonl').read_text().splitlines()]
    assert len(answers) == 8 and all(row['student_weight_step'] == 0 for row in answers)
    assert logs[0]['scores'] == [1.0] * 8


@pytest.fixture
def restart_validation(tmp_path, monkeypatch):
    import opd_verl.evaluation_runtime as runtime

    rows, _ = native_rows([{'question': f'Q {i}', 'answer': '#### 7'} for i in range(7473)])
    payload = serialize_rows(rows)
    source = tmp_path / 'questions.jsonl'
    source.write_bytes(payload)
    loop = asyncio.new_event_loop()
    calls = []
    monkeypatch.setitem(sys.modules, 'verl.utils.ray_utils', SimpleNamespace(get_event_loop=lambda: loop))
    options = {'file_sha256': hashlib.sha256(payload).hexdigest(), 'samples': 8,
               'response_length': 2048, 'concurrency': 8}

    class RestartTokenizer(Tokenizer):
        def decode(self, tokens, **kwargs):
            return 'Calculation: #### 8' if tokens[0] == 4 else 'Calculation: #### 7'

    def make_trainer(step):
        trainer = SimpleNamespace(
            global_steps=step, tokenizer=RestartTokenizer(),
            config=SimpleNamespace(data=SimpleNamespace(val_files=[str(source)], max_prompt_length=1024),
                                   trainer=SimpleNamespace(validation_data_dir=str(tmp_path / 'validation'))),
            _maybe_log_val_generations=lambda **kwargs: None,
        )

        class Client:
            async def generate(self, **kwargs):
                calls.append(trainer.global_steps)
                return SimpleNamespace(
                    token_ids=[4 if trainer.global_steps == 0 else 3, 9], stop_reason='completed',
                    extra_fields={'global_steps': trainer.global_steps},
                )

        trainer.llm_server_manager = SimpleNamespace(get_client=lambda: Client())
        return trainer

    try:
        yield SimpleNamespace(root=tmp_path, make=make_trainer, options=options, calls=calls,
                              evaluate=lambda trainer: runtime.run_validation(trainer, options))
    finally:
        loop.close()


def test_resumed_validation_preserves_existing_step_and_original_baseline(restart_validation):
    fixture = restart_validation
    original = fixture.make(0)
    assert fixture.evaluate(original)['eval/accuracy'] == 0
    initial = (fixture.root / 'validation/0.jsonl').read_bytes()
    original.global_steps = 2
    fixture.evaluate(original)
    previous = (fixture.root / 'validation/2.jsonl').read_bytes()

    resumed = fixture.make(2)
    metrics = fixture.evaluate(resumed)
    assert metrics['eval/initial_student_accuracy'] == 0
    assert metrics['eval/accuracy_delta'] == metrics['eval/accuracy'] == 1
    first_path = Path(metrics['eval/records_file'])
    assert first_path.parts[0] == 'attempts' and first_path.name == '2.jsonl'
    assert (fixture.root / 'validation' / first_path).is_file()
    resumed.global_steps = 3
    next_metrics = fixture.evaluate(resumed)
    assert Path(next_metrics['eval/records_file']).parent == first_path.parent
    assert (fixture.root / 'validation/2.jsonl').read_bytes() == previous
    assert (fixture.root / 'validation/0.jsonl').read_bytes() == initial
    retry = fixture.evaluate(fixture.make(2))
    assert retry['eval/records_file'] != metrics['eval/records_file']


def test_restart_without_checkpoint_also_preserves_existing_step_zero(restart_validation):
    fixture = restart_validation
    fixture.evaluate(fixture.make(0))
    initial = (fixture.root / 'validation/0.jsonl').read_bytes()
    repeated = fixture.evaluate(fixture.make(0))
    assert repeated['eval/records_file'] != '0.jsonl'
    assert repeated['eval/accuracy_delta'] == 0
    assert (fixture.root / 'validation/0.jsonl').read_bytes() == initial


@pytest.mark.parametrize('damage', ['missing', 'question', 'step', 'count'])
def test_invalid_original_baseline_fails_before_generating_again(restart_validation, damage):
    fixture = restart_validation
    fixture.evaluate(fixture.make(0))
    path = fixture.root / 'validation/0.jsonl'
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if damage == 'missing':
        path.unlink()
    else:
        if damage == 'question':
            records[0]['question'] = 'Different question'
        elif damage == 'step':
            records[0]['student_weight_step'] = 2
        else:
            records.pop()
        path.write_text(''.join(json.dumps(row) + '\n' for row in records))
    before = list(fixture.calls)
    with pytest.raises(ValueError, match='baseline'):
        fixture.evaluate(fixture.make(2))
    assert fixture.calls == before


def test_evaluation_checker_combines_resume_logs_and_drops_abandoned_future(restart_validation):
    fixture = restart_validation
    original = fixture.make(0)
    old = []
    for step in (0, 2, 25):
        original.global_steps = step
        old.append({'step': step, 'data': fixture.evaluate(original)})
    metrics = fixture.root / 'metrics.jsonl'
    metrics.write_text(''.join(json.dumps(row) + '\n' for row in old))
    resumed = fixture.make(2)
    new = []
    for step in (2, 3):
        resumed.global_steps = step
        new.append({'step': step, 'data': fixture.evaluate(resumed)})
    attempt = fixture.root / 'launches/2'
    attempt.mkdir(parents=True)
    resumed_metrics = attempt / 'metrics.jsonl'
    resumed_metrics.write_text(''.join(json.dumps(row) + '\n' for row in new))
    (attempt / 'logging.json').write_text(json.dumps({'metrics': str(resumed_metrics)}))
    report = check_evaluation(fixture.root, 3, samples=8)
    assert report['rounds'] == 3 and report['final_accuracy'] == 1
    # A reset-to-step-2 baseline must not be accepted as the original baseline.
    new[-1]['data']['eval/accuracy_delta'] = 0
    resumed_metrics.write_text(''.join(json.dumps(row) + '\n' for row in new))
    with pytest.raises(ValueError, match='disagree'):
        check_evaluation(fixture.root, 3, samples=8)
