"""Shared command construction and saved-result inspection for both notebooks."""

from collections import Counter
import json
from pathlib import Path
import sys

from eval_config import load_config


def evaluation_paths(cfg, suite, *, model=None, full=False):
    model = model or cfg.run['model']
    if model not in cfg.models:
        raise ValueError(f'Unknown configured model: {model}')
    if suite not in cfg.suites:
        raise ValueError(f'Unknown configured suite: {suite}')
    limit = cfg.run['smoke_limit']
    run_name = cfg.resolve_run_name(model, suite, full=full)
    command = [sys.executable, '-u', str(cfg.path('script_dir') / f'eval_vanilla_{suite}.py'),
               '--config', str(cfg.source), '--root', str(cfg.path('project_root')),
               '--runtime-root', str(cfg.path('runtime_root')), '--model', model,
               *(['--full'] if full else ['--limit', str(limit)]), '--run-name', run_name]
    for task in cfg.suites[suite]:
        command.extend(['--batch-size', f'{task}={cfg.batch_size(task)}'])
    return command, cfg.path('logs_dir') / f'{run_name}.log', cfg.path('results_dir') / run_name


def sequence_paths(cfg, suite, models, *, full=False):
    """Build a single background launch that owns the complete model sequence."""
    models = cfg.validate_models(models)
    _, status = cfg.sequence_layout(suite, models, full=full)
    command = [sys.executable, '-u', str(cfg.path('script_dir') / f'eval_vanilla_{suite}.py'),
               '--config', str(cfg.source), '--root', str(cfg.path('project_root')),
               '--runtime-root', str(cfg.path('runtime_root')), '--models', *models,
               *(['--full'] if full else ['--limit', str(cfg.run['smoke_limit'])])]
    if cfg.run['run_name']:
        command += ['--run-name', cfg.run['run_name']]
    for task in cfg.suites[suite]:
        command += ['--batch-size', f'{task}={cfg.batch_size(task)}']
    return command, status.with_suffix('.log'), status


def show_results(run_dir, suite, cfg=None):
    """Read durable summaries and all completed MMLU predictions, without inference."""
    cfg = cfg or load_config()
    for task in cfg.suites[suite]:
        task_dir = Path(run_dir) / task
        summary_path = task_dir / 'summary.json'
        if not summary_path.exists():
            summary_path = task_dir / 'progress.json'
        print(f'\n--- {task} ---')
        if not summary_path.exists():
            print('No saved progress yet:', task_dir)
            continue
        summary = json.loads(summary_path.read_text())
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if task != 'mmlu':
            continue
        config = json.loads((task_dir / 'config.json').read_text())
        if config.get('mmlu_prompt_format') != 'raw_completion_5shot':
            raise ValueError('These are not corrected MMLU completion results.')
        records = [json.loads(path.read_text())
                   for path in sorted((task_dir / 'records').glob('*.json'))]
        records = [r for r in records if r['status'] == 'completed']
        n = len(records)
        if not n:
            continue
        if any(r['predicted'] not in ('A', 'B', 'C', 'D') or r['gold'] not in ('A', 'B', 'C', 'D')
               for r in records):
            raise ValueError('Invalid MMLU prediction or gold letter.')
        correct = sum(r['predicted'] == r['gold'] for r in records)
        if summary['status'] == 'completed':
            if n != summary['completed'] or abs(correct / n - summary['accuracy']) > 1e-12:
                raise ValueError('MMLU records and summary disagree.')
        predicted = Counter(r['predicted'] for r in records)
        gold = Counter(r['gold'] for r in records)
        print(f'MMLU record accuracy: {correct / n:.2%} ({correct}/{n})')
        print('Option   Predicted   Predicted %   Gold')
        for letter in 'ABCD':
            print(f'{letter:6s}   {predicted[letter]:9d}   {predicted[letter] / n:10.2%}   {gold[letter]:4d}')
