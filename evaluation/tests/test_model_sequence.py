"""Real CPU subprocess tests of one-GPU model queues; no checkpoint is loaded."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import eval_core as core
import background_eval_cell as bg
from eval_config import load_config
from notebook_utils import sequence_paths
from background_eval_cell import _bg_pid_identity

HERE = Path(__file__).resolve().parents[1]

# Only the fixture entrypoint substitutes the inference engine. The coordinator,
# model staging, real graders, signatures, records, summaries and replay are real.
FIXTURE_ENTRY = '''import atexit,json,os,sys,time
from pathlib import Path
import eval_core as core

if '--models' in sys.argv or '--model' not in sys.argv:
    assert 'torch' not in sys.modules
    core.main('math')
    assert 'torch' not in sys.modules
else:
    root=Path(sys.argv[sys.argv.index('--root')+1])
    model=sys.argv[sys.argv.index('--model')+1]
    def event(kind,**extra):
        with (root/'events.jsonl').open('a') as f:
            f.write(json.dumps(dict(kind=kind,model=model,pid=os.getpid(),time=time.time(),**extra))+'\\n')
    previous=root/'previous_pid'
    alive=False
    if previous.exists():
        try:os.kill(int(previous.read_text()),0);alive=True
        except ProcessLookupError:pass
    event('child_start',previous_alive=alive)
    assert not alive,'previous model process still alive'
    previous.write_text(str(os.getpid()))
    atexit.register(lambda:event('child_exit'))
    import torch
    torch.cuda.is_available=lambda:True
    torch.cuda.get_device_name=lambda device:'CPU_TEST_ONLY'
    class Engine:
        def __init__(self,path,cfg):
            self.cfg=cfg
            event('model_load',batches=cfg.inference['batch_size'],seed=cfg.inference['seed'])
            pause=root/'pause_model'
            if pause.exists() and pause.read_text()==model:
                while not (root/'continue').exists():time.sleep(0.05)
        def infer_batch(self,task,rows):
            marker=root/('failed_'+model)
            fail=root/'fail_model'
            if fail.exists() and fail.read_text()==model and not marker.exists() and rows[0]['source_index']>=2:
                marker.write_text('yes')
                raise SystemExit(7)
            event('infer',task=task,ids=[r['id'] for r in rows])
            return [dict(response=('#### 2' if task=='gsm8k' else r'\\boxed{2}'),
                         response_tokens=3,response_token_ids=[1,2,3],truncated=False) for row in rows]
    core.Engine=Engine
    core.main('math')
    omit=root/'omit_summary_model'
    if omit.exists() and omit.read_text()==model:
        cfg=core.load_config(Path(sys.argv[sys.argv.index('--config')+1]),root=root)
        name=sys.argv[sys.argv.index('--run-name')+1]
        (cfg.path('results_dir')/name/'math500/summary.json').unlink()
'''


class ModelSequenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve() / 'project with spaces'
        self.root.mkdir()
        self.runner = self.root / 'runner'
        self.runner.mkdir()
        for path in [*HERE.glob('*.py'), HERE / 'eval_config.toml', HERE / 'mmlu_selection.json',
                     HERE / 'requirements-eval.txt']:
            shutil.copy2(path, self.runner / path.name)
        shutil.copytree(HERE / 'vendor', self.runner / 'vendor',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        (self.runner / 'eval_vanilla_math.py').write_text(FIXTURE_ENTRY)
        config = self.runner / 'eval_config.toml'
        text = config.read_text().replace(
            'project_root = ' + json.dumps(load_config().settings['paths']['project_root']),
            'project_root = ' + json.dumps(str(self.root)))
        text = text.replace('runtime_root = ' + json.dumps(load_config().settings['paths']['runtime_root']),
                            'runtime_root = ' + json.dumps(str(self.root / 'runtime')))
        text = text.replace('gsm8k = 8\n', 'gsm8k = 2\n').replace('math500 = 4\n', 'math500 = 3\n')
        config.write_text(text)
        self.cfg = load_config(config)
        data = self.cfg.path('data_dir')
        data.mkdir(parents=True)
        manifest = {'datasets': {}}
        for task, field, answer in [('gsm8k', 'question', '#### 2'), ('math500', 'problem', '2')]:
            rows = [{'id': f'{task}/{i}', 'source_index': i, field: 'Find 2.', 'answer': answer} for i in range(3)]
            path = data / f'{task}.jsonl'
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            manifest['datasets'][task] = {'count': 3, 'sha256': core.digest(path)}
        (data / 'manifest.json').write_text(json.dumps(manifest))
        self.models = ['Qwen3-1.7B', 'prefix']
        for name in self.models:
            folder, repo, revision = self.cfg.models[name]
            target = self.cfg.path('model_dir') / folder
            target.mkdir(parents=True)
            for filename in ('config.json', 'generation_config.json', 'tokenizer.json'):
                (target / filename).write_text('{}')
            (target / 'tokenizer_config.json').write_text('{"chat_template":"test"}')
            (target / 'model.safetensors.index.json').write_text('{"weight_map":{"weight":"model-00001.safetensors"}}')
            (target / 'model-00001.safetensors').write_bytes(b'test fixture, not model weights')
            (target / 'download_source.json').write_text(json.dumps({'repo_id': repo, 'revision': revision}))
        self.template = '{model}_sequence_test_{phase}'
        self.runs, self.state_path = self.cfg.updated(run={'run_name': self.template}).sequence_layout(
            'math', self.models, full=True, limit=10)
        self.command = [sys.executable, '-u', str(self.runner / 'eval_vanilla_math.py'),
                        '--config', str(config), '--models', *self.models, '--full', '--run-name', self.template]
        self.parents = []

    def tearDown(self):
        for process in self.parents:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    process.terminate()
                process.wait(timeout=10)
        # A SIGKILL test can leave a child after its parent is reaped. Only stop
        # processes whose command still points inside this test's private tree.
        for event in self.events('child_start'):
            pid = event['pid']
            command = subprocess.run(['ps', '-p', str(pid), '-o', 'command='], capture_output=True, text=True)
            if str(self.root) in command.stdout and _bg_pid_identity(pid) is not None:
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + 5
                while _bg_pid_identity(pid) is not None and time.monotonic() < deadline:
                    time.sleep(0.05)
        bg._bg_reap()
        self.temp.cleanup()

    def run_queue(self, command=None, timeout=30):
        return subprocess.run(command or self.command, capture_output=True, text=True, timeout=timeout,
                              env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})

    def start_queue(self):
        process = subprocess.Popen(self.command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   start_new_session=True, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        self.parents.append(process)
        return process

    def events(self, kind=None):
        path = self.root / 'events.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        return [r for r in rows if r['kind'] == kind] if kind else rows

    def state(self):
        return json.loads(self.state_path.read_text())

    def wait_event(self, kind, timeout=15):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.events(kind):
                return self.events(kind)[-1]
            time.sleep(0.05)
        self.fail(f'Timed out waiting for {kind}')

    def resume_command(self, *extra):
        return [sys.executable, str(self.runner / 'eval_vanilla_math.py'),
                '--resume-sequence', str(self.state_path), *extra]

    def test_models_are_sequential_and_completed_results_are_revalidated_without_inference(self):
        first = self.run_queue()
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        self.assertEqual(self.state()['status'], 'completed')
        self.assertEqual([e['model'] for e in self.events('model_load')], self.models)
        self.assertEqual([(e['kind'], e['model']) for e in self.events() if e['kind'] in ('child_start', 'child_exit')],
                         [('child_start', self.models[0]), ('child_exit', self.models[0]),
                          ('child_start', self.models[1]), ('child_exit', self.models[1])])
        self.assertTrue(all(not e['previous_alive'] for e in self.events('child_start')))
        for event in self.events('model_load'):
            self.assertEqual(event['batches']['gsm8k'], 2)
            self.assertEqual(event['batches']['math500'], 3)
        count = len(self.events('infer'))
        second = self.run_queue()
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        self.assertEqual(len(self.events('infer')), count)
        self.assertEqual(len(self.events('model_load')), 2)
        self.assertEqual([len(item['attempts']) for item in self.state()['models']], [2, 2])
        self.assertTrue(all('--models' not in item['attempts'][-1]['command'] for item in self.state()['models']))

    def test_first_failure_stops_next_model_and_resume_reuses_saved_items(self):
        (self.root / 'fail_model').write_text(self.models[0])
        failed = self.run_queue()
        self.assertEqual(failed.returncode, 7, failed.stdout + failed.stderr)
        self.assertEqual([e['model'] for e in self.events('child_start')], self.models[:1])
        self.assertEqual(self.state()['models'][1]['status'], 'pending')
        record = self.cfg.path('results_dir') / self.runs[self.models[0]] / 'gsm8k/records/000000.json'
        saved = record.read_bytes()
        # Resume must use the original TOML and code, despite changes to uploaded files.
        current = self.runner / 'eval_config.toml'
        current.write_text(current.read_text().replace('seed = 42', 'seed = 999'))
        rejected = self.run_queue()
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn('Sequence configuration differs', rejected.stderr)
        self.assertEqual(len(self.events('child_start')), 1)
        (self.runner / 'eval_core.py').write_text((self.runner / 'eval_core.py').read_text() + '\n# newer source\n')
        resumed = self.run_queue(self.resume_command())
        self.assertEqual(resumed.returncode, 0, resumed.stdout + resumed.stderr)
        self.assertEqual(self.state()['status'], 'completed')
        self.assertEqual(record.read_bytes(), saved)
        events = [e for e in self.events('infer') if e['model'] == self.models[0] and e['task'] == 'gsm8k']
        self.assertEqual([e['ids'] for e in events], [['gsm8k/0', 'gsm8k/1'], ['gsm8k/2']])
        self.assertTrue(all(e['seed'] == 42 for e in self.events('model_load')))

    def test_later_model_failure_rechecks_completed_model_without_loading_it_again(self):
        (self.root / 'fail_model').write_text(self.models[1])
        failed = self.run_queue()
        self.assertEqual(failed.returncode, 7, failed.stdout + failed.stderr)
        self.assertEqual([item['status'] for item in self.state()['models']], ['completed', 'failed'])
        resumed = self.run_queue(self.resume_command())
        self.assertEqual(resumed.returncode, 0, resumed.stdout + resumed.stderr)
        self.assertEqual([e['model'] for e in self.events('model_load')].count(self.models[0]), 1)

    def test_exit_zero_without_complete_summary_is_not_success(self):
        (self.root / 'omit_summary_model').write_text(self.models[0])
        result = self.run_queue()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.state()['status'], 'failed')
        self.assertEqual(self.state()['models'][0]['attempts'][0]['returncode'], 0)
        self.assertEqual([e['model'] for e in self.events('child_start')], self.models[:1])

    def test_bad_later_checkpoint_is_rejected_before_any_child_starts(self):
        folder = self.cfg.models[self.models[1]][0]
        (self.cfg.path('model_dir') / folder / 'download_source.json').write_text('{}')
        result = self.run_queue()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.events(), [])
        self.assertFalse(self.state_path.exists())

    def test_unknown_duplicates_and_output_collisions_are_rejected(self):
        for models in [['__unregistered_model__'], [self.models[0], self.models[0]]]:
            with self.subTest(models=models), self.assertRaises(ValueError):
                self.cfg.validate_models(models)
        cfg = self.cfg.updated(run={'run_name': 'same_directory'})
        with self.assertRaisesRegex(ValueError, 'collide'):
            cfg.sequence_layout('math', self.models, full=True)
        for flags in [['--models', '__unregistered_model__'], ['--model', 'prefix', '--models', 'Qwen3-1.7B'],
                      ['--models', 'prefix', 'prefix']]:
            result = self.run_queue([sys.executable, str(self.runner / 'eval_vanilla_math.py'), *flags])
            self.assertEqual(result.returncode, 2, result.stderr)

    def test_notebook_sequence_command_forwards_configured_batches_and_model_order(self):
        cfg = self.cfg.updated(run={'run_name': self.template}, batch_sizes={'gsm8k': 4})
        command, log, status = sequence_paths(cfg, 'math', self.models, full=True)
        self.assertEqual(status, self.state_path)
        self.assertEqual(log, status.with_suffix('.log'))
        start = command.index('--models') + 1
        self.assertEqual(command[start:start + 2], self.models)
        self.assertNotIn('--model', command)
        self.assertIn('gsm8k=4', command)
        self.assertIn('math500=3', command)
        self.assertEqual(command[command.index('--run-name') + 1], self.template)

    def test_foreign_running_sequence_requires_explicit_confirmation(self):
        (self.root / 'fail_model').write_text(self.models[0])
        self.assertEqual(self.run_queue().returncode, 7)
        state = self.state()
        state.update(status='running', owner={'hostname': 'other-runtime', 'boot_id': 'other'})
        core.atomic_json(self.state_path, state)
        refused = self.run_queue(self.resume_command())
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn('Previous sequence runtime may still be running', refused.stderr)
        completed = self.run_queue(self.resume_command('--previous-runtime-gone'))
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertEqual(self.state()['status'], 'completed')

    def test_tampered_completed_records_are_rejected_before_loading_any_model(self):
        result = self.run_queue()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        record_path = self.cfg.path('results_dir') / self.runs[self.models[0]] / 'gsm8k/records/000000.json'
        record = json.loads(record_path.read_text())
        record['id'] = 'wrong'
        core.atomic_json(record_path, record)
        result = self.run_queue(self.resume_command())
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.state()['models'][0]['status'], 'failed')
        self.assertEqual(self.state()['models'][1]['status'], 'pending')
        self.assertEqual(len(self.events('model_load')), 2)

    def test_terminate_stops_current_child_and_does_not_start_next(self):
        (self.root / 'pause_model').write_text(self.models[0])
        parent = self.start_queue()
        event = self.wait_event('model_load')
        parent.terminate()
        parent.wait(timeout=15)
        self.assertEqual(self.state()['status'], 'interrupted')
        self.assertIsNone(_bg_pid_identity(event['pid']))
        self.assertEqual([e['model'] for e in self.events('child_start')], self.models[:1])

    def test_orphaned_child_holds_queue_lock_and_prevents_duplicate_after_parent_kill(self):
        (self.root / 'pause_model').write_text(self.models[0])
        parent = self.start_queue()
        event = self.wait_event('model_load')
        parent.kill()
        parent.wait(timeout=10)
        self.assertIsNotNone(_bg_pid_identity(event['pid']))
        duplicate = self.run_queue()
        self.assertNotEqual(duplicate.returncode, 0)
        self.assertIn('surviving child', duplicate.stderr)
        os.kill(event['pid'], signal.SIGTERM)
        deadline = time.monotonic() + 5
        while _bg_pid_identity(event['pid']) is not None and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertIsNone(_bg_pid_identity(event['pid']))
        (self.root / 'continue').write_text('yes')
        resumed = self.run_queue(self.resume_command())
        self.assertEqual(resumed.returncode, 0, resumed.stdout + resumed.stderr)

    def test_background_supervisor_lock_covers_the_entire_model_sequence(self):
        (self.root / 'pause_model').write_text(self.models[1])
        command = [*self.command, '--root', str(self.root)]
        log = self.cfg.path('logs_dir') / 'sequence_launcher.log'
        launched = bg.run_with_output(command, log)
        self.parents.append(bg._BG_CHILDREN[launched['pid']])
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if any(e['model'] == self.models[1] for e in self.events('model_load')):
                break
            time.sleep(0.05)
        else:
            self.fail('Second model did not start: ' + log.read_text())
        self.assertEqual(self.state()['models'][0]['status'], 'completed')
        with self.assertRaisesRegex(RuntimeError, 'already active'):
            bg.run_with_output(command, self.cfg.path('logs_dir') / 'duplicate.log')
        reordered = list(command)
        start = reordered.index('--models') + 1
        reordered[start:start + 2] = list(reversed(self.models))
        with self.assertRaisesRegex(RuntimeError, 'different model sequence'):
            bg.run_with_output(reordered, log)
        (self.root / 'continue').write_text('yes')
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            state = bg._bg_latest(log)
            if state['status'] in ('completed', 'failed'):
                break
            time.sleep(0.05)
        self.assertEqual(state['status'], 'completed', log.read_text())
        self.assertEqual(state['returncode'], 0)
        self.assertEqual(self.state()['status'], 'completed')


if __name__ == '__main__':
    unittest.main(verbosity=2)
