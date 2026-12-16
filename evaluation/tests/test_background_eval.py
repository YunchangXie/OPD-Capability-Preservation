"""Exercise detached launch, direct logging, duplicate protection, and source replay."""
import hashlib
import importlib.util
import json
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('background_under_test', HERE / 'background_eval_cell.py')
bg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bg)

FAKE_CORE = '''import argparse,json,sys,time
from pathlib import Path
def main(tasks):
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--run-name',required=True)
    p.add_argument('--full',action='store_true')
    p.add_argument('--config')
    p.add_argument('--runtime-root')
    p.add_argument('--batch-size',action='append',default=[])
    a=p.parse_args()
    if a.config:
        from eval_config import load_config
        from eval_config import parse_batch_overrides
        cfg=load_config(a.config).updated(batch_sizes=parse_batch_overrides(a.batch_size))
        print('CONFIG_SEED',cfg.inference['seed'],flush=True)
        print('CONFIG_BATCH',cfg.batch_size('gsm8k'),flush=True)
    result=a.root/'records';result.mkdir(exist_ok=True)
    print('MODEL',a.model,'TASKS',tasks,flush=True)
    print('STDERR_REACHED_LOG',file=sys.stderr,flush=True)
    should_fail=(a.root/'fail_once').exists() and not (a.root/'failed_before').exists()
    for i in range(4):
        target=result/(str(i)+'.json')
        if target.exists():
            print('SKIP',i,flush=True);continue
        time.sleep(0.35)
        target.write_text(json.dumps({'id':i,'answer':i}))
        with (a.root/'generated.txt').open('a') as f:f.write(str(i)+'\\n')
        print('SAVED',i,flush=True)
        if should_fail and i==1:
            (a.root/'failed_before').write_text('yes')
            raise SystemExit(7)
    print('TASK_COMPLETE',flush=True)
'''


class DetachedLaunchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.root = self.base / 'Drive project with spaces'
        self.root.mkdir()
        self.home = self.base / 'runtime'
        self.home.mkdir()
        self.runner = self.root / 'runner'
        self.runner.mkdir()
        (self.runner / 'eval_core.py').write_text(FAKE_CORE)
        (self.runner / 'eval_math.py').write_text('from eval_core import main\nmain(("gsm8k","math500"))\n')
        shutil.copy2(HERE / 'eval_config.py', self.runner / 'eval_config.py')
        shutil.copy2(HERE / 'eval_config.toml', self.runner / 'eval_config.toml')
        (self.runner / 'requirements-eval.txt').write_text('')
        (self.runner / 'vendor').mkdir()
        (self.runner / 'vendor' / 'SOURCE.json').write_text('{}')
        self.log = self.root / 'logs' / 'full.log'
        self.command = [sys.executable, '-u', str(self.runner / 'eval_math.py'),
                        '--root', str(self.root), '--model', 'prefix', '--full', '--run-name', 'prefix_full',
                        '--config', str(self.runner / 'eval_config.toml'), '--runtime-root', str(self.home)]

    def tearDown(self):
        # All normal test jobs finish before cleanup; do not leave a detached test child.
        state = bg._bg_latest(self.log)
        if state and state['status'] in ('starting', 'running') and bg._bg_live(state):
            try:
                os_pid = state.get('pid')
                if os_pid:
                    import os
                    os.killpg(os_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        self.temp.cleanup()
        bg._bg_reap()

    def wait_terminal(self, timeout=12):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = bg._bg_latest(self.log)
            if state and state['status'] in ('completed', 'failed') and not bg._bg_live(state):
                return state
            time.sleep(0.05)
        self.fail('Background test job did not terminate: ' + str(bg._bg_latest(self.log)))

    def parent_launch(self, command=None):
        # Start from a short-lived, separate parent, just as a notebook launches the worker.
        driver = self.base / 'short_lived_parent.py'
        driver.write_text(
            'import importlib.util,sys\nfrom pathlib import Path\nfrom unittest.mock import patch\n'
            f'sys.path.insert(0,{str(HERE)!r})\n'
            f'spec=importlib.util.spec_from_file_location("bg",{str(HERE / "background_eval_cell.py")!r})\n'
            'bg=importlib.util.module_from_spec(spec);spec.loader.exec_module(bg)\n'
            f'with patch.object(Path,"home",return_value=Path({str(self.home)!r})):\n'
            f'    bg.run_with_output({(command or self.command)!r},Path({str(self.log)!r}))\n'
        )
        return subprocess.run([sys.executable, str(driver)], capture_output=True, text=True, timeout=5)

    def test_parent_exits_worker_survives_and_writes_both_streams(self):
        before = hashlib.sha256((self.runner / 'eval_core.py').read_bytes()).hexdigest()
        result = self.parent_launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Cell returned', result.stdout)
        self.assertNotEqual(bg._bg_latest(self.log)['status'], 'completed')
        state = self.wait_terminal()
        self.assertEqual(state['status'], 'completed')
        self.assertEqual(state['returncode'], 0)
        self.assertIn('MODEL prefix', self.log.read_text())
        self.assertIn('STDERR_REACHED_LOG', self.log.read_text())
        self.assertEqual((self.root / 'generated.txt').read_text().splitlines(), ['0', '1', '2', '3'])
        self.assertEqual(hashlib.sha256((self.runner / 'eval_core.py').read_bytes()).hexdigest(), before)

    def test_duplicate_launch_is_not_started(self):
        first = self.parent_launch()
        self.assertEqual(first.returncode, 0, first.stderr)
        first_attempt = bg._bg_latest(self.log)['attempt']
        second = self.parent_launch()
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertIn('Already running', second.stdout)
        self.assertEqual(bg._bg_latest(self.log)['attempt'], first_attempt)
        self.assertEqual(self.wait_terminal()['status'], 'completed')

    def test_failure_code_and_resume_after_original_runner_is_removed(self):
        (self.root / 'fail_once').write_text('yes')
        self.assertEqual(self.parent_launch().returncode, 0)
        state = self.wait_terminal()
        self.assertEqual(state['returncode'], 7)
        self.assertEqual(state['status'], 'failed')
        shutil.rmtree(self.runner)
        with patch.object(Path, 'home', return_value=self.home):
            bg.resume_background(self.log)
        resumed = self.wait_terminal()
        self.assertEqual(resumed['status'], 'completed')
        self.assertNotEqual(resumed['attempt'], state['attempt'])
        self.assertEqual((self.root / 'generated.txt').read_text().splitlines(), ['0', '1', '2', '3'])
        self.assertIn('SKIP 0', self.log.read_text())

    def test_inline_general_entry_uses_persistent_source_snapshot(self):
        entry = (f'import sys\nsys.path.insert(0, {str(self.runner)!r})\n'
                 'from eval_core import main\nmain(("ifeval","mmlu"))\n')
        command = [sys.executable, '-u', '-c', entry, *self.command[3:]]
        self.assertEqual(self.parent_launch(command).returncode, 0)
        state = bg._bg_latest(self.log)
        self.assertIn(state['source_snapshot'], state['command'][3])
        self.assertNotIn(str(self.runner), state['command'][3])
        self.assertEqual(self.wait_terminal()['status'], 'completed')
        self.assertIn("TASKS ('ifeval', 'mmlu')", self.log.read_text())

    def test_foreign_runtime_is_not_assumed_dead(self):
        folder = Path(str(self.log.resolve()) + '.background')
        state_path = folder / 'foreign.json'
        state = {'owner': {'hostname': 'another-runtime', 'boot_id': 'other'},
                 'status': 'running', 'status_path': str(state_path)}
        bg._bg_atomic(state_path, state)
        bg._bg_atomic(folder / 'latest.json', {'file': 'foreign.json'})
        with patch.object(Path, 'home', return_value=self.home):
            with self.assertRaisesRegex(RuntimeError, 'Previous runtime may still be running'):
                bg.run_with_output(self.command, self.log)
            bg.run_with_output(self.command, self.log, previous_runtime_gone=True)
        self.assertEqual(self.wait_terminal()['status'], 'completed')

    def test_detached_worker_ignores_hangup_and_prevents_another_gpu_job(self):
        import os
        self.assertEqual(self.parent_launch().returncode, 0)
        deadline = time.monotonic() + 3
        state = bg._bg_latest(self.log)
        while not state.get('pid') and time.monotonic() < deadline:
            time.sleep(0.02)
            state = bg._bg_latest(self.log)
        os.kill(state['pid'], signal.SIGHUP)
        with patch.object(Path, 'home', return_value=self.home):
            with self.assertRaisesRegex(RuntimeError, 'already active'):
                bg.run_with_output(self.command, self.root / 'logs' / 'other.log')
        self.assertEqual(self.wait_terminal()['status'], 'completed')

    def test_active_log_cannot_be_reused_for_another_model(self):
        self.assertEqual(self.parent_launch().returncode, 0)
        command = list(self.command)
        command[command.index('--model') + 1] = 'vanilla'
        deadline = time.monotonic() + 3
        while not bg._bg_latest(self.log).get('pid') and time.monotonic() < deadline:
            time.sleep(0.02)
        with patch.object(Path, 'home', return_value=self.home):
            with self.assertRaisesRegex(RuntimeError, 'different launch arguments'):
                bg.run_with_output(command, self.log)
        self.assertEqual(self.wait_terminal()['status'], 'completed')

    def test_real_runner_snapshot_preserves_frozen_code_fingerprint(self):
        shutil.copy2(HERE / 'eval_core.py', self.runner / 'eval_core.py')
        shutil.copy2(HERE / 'requirements-eval.txt', self.runner / 'requirements-eval.txt')
        shutil.copytree(HERE / 'vendor', self.runner / 'vendor', dirs_exist_ok=True)
        def load(path, name):
            specification = importlib.util.spec_from_file_location(name, path / 'eval_core.py')
            module = importlib.util.module_from_spec(specification)
            specification.loader.exec_module(module)
            return module
        before = load(self.runner, 'original_eval_fingerprint').code_hash()
        _, snapshot = bg._bg_snapshot(self.command, self.root.resolve())
        after = load(Path(snapshot), 'snapshot_eval_fingerprint').code_hash()
        self.assertEqual(before, after)
        self.assertEqual(load(self.runner, 'unchanged_eval_fingerprint').code_hash(), before)

    def test_resume_uses_saved_config_after_original_config_changes(self):
        (self.root / 'fail_once').write_text('yes')
        self.assertEqual(self.parent_launch().returncode, 0)
        original = self.wait_terminal()
        saved = Path(original['source_snapshot']) / 'eval_config.toml'
        self.assertIn('seed = 42', saved.read_text())
        current = self.runner / 'eval_config.toml'
        current.write_text(current.read_text().replace('seed = 42', 'seed = 999'))
        bg.resume_background(self.log)
        resumed = self.wait_terminal()
        self.assertEqual(resumed['status'], 'completed')
        self.assertEqual(resumed['source_snapshot'], original['source_snapshot'])
        self.assertEqual(self.log.read_text().count('CONFIG_SEED 42'), 2)
        self.assertNotIn('CONFIG_SEED 999', self.log.read_text())
        self.assertEqual((self.root / 'generated.txt').read_text().splitlines(), ['0', '1', '2', '3'])

    def test_active_launch_rejects_changed_config_and_keeps_original_job(self):
        self.assertEqual(self.parent_launch().returncode, 0)
        deadline = time.monotonic() + 3
        while not bg._bg_latest(self.log).get('pid') and time.monotonic() < deadline:
            time.sleep(0.02)
        current = self.runner / 'eval_config.toml'
        current.write_text(current.read_text().replace('seed = 42', 'seed = 999'))
        with self.assertRaisesRegex(RuntimeError, 'different configuration'):
            bg.run_with_output(self.command, self.log)
        self.assertEqual(self.wait_terminal()['status'], 'completed')

    def test_legacy_snapshot_keeps_command_without_config_flags(self):
        (self.runner / 'eval_config.py').unlink()
        command = self.command[:self.command.index('--config')]
        rewritten, snapshot = bg._bg_snapshot(command, self.root.resolve())
        self.assertNotIn('--config', rewritten)
        self.assertNotIn('--runtime-root', rewritten)
        self.assertEqual(Path(rewritten[2]).parent, Path(snapshot))

    def test_cli_batch_override_is_frozen_and_replayed_after_config_edit(self):
        (self.root / 'fail_once').write_text('yes')
        command = [*self.command, '--batch-size', 'gsm8k=3']
        self.assertEqual(self.parent_launch(command).returncode, 0)
        original = self.wait_terminal()
        self.assertEqual(original['status'], 'failed')
        self.assertEqual(original['configuration']['settings']['inference']['batch_size']['gsm8k'], 3)
        current = self.runner / 'eval_config.toml'
        current.write_text(current.read_text().replace('gsm8k = 8\n', 'gsm8k = 9\n'))
        bg.resume_background(self.log)
        resumed = self.wait_terminal()
        self.assertEqual(resumed['status'], 'completed')
        self.assertEqual(resumed['source_snapshot'], original['source_snapshot'])
        self.assertEqual(self.log.read_text().count('CONFIG_BATCH 3'), 2)
        self.assertEqual((self.root / 'generated.txt').read_text().splitlines(), ['0', '1', '2', '3'])

    def test_active_launch_rejects_changed_cli_batch_size(self):
        command = [*self.command, '--batch-size', 'gsm8k=3']
        self.assertEqual(self.parent_launch(command).returncode, 0)
        deadline = time.monotonic() + 3
        while not bg._bg_latest(self.log).get('pid') and time.monotonic() < deadline:
            time.sleep(0.02)
        changed = [*self.command, '--batch-size', 'gsm8k=4']
        with self.assertRaisesRegex(RuntimeError, 'different configuration'):
            bg.run_with_output(changed, self.log)
        self.assertEqual(self.wait_terminal()['status'], 'completed')

    def test_runtime_gone_confirmation_is_not_reused_implicitly_on_another_resume(self):
        previous = {'command': [*self.command, '--models', 'prefix', 'Qwen3-1.7B', '--previous-runtime-gone']}
        with patch.object(bg, '_bg_latest', return_value=previous), patch.object(bg, 'run_with_output') as launch:
            bg.resume_background(self.log)
            self.assertNotIn('--previous-runtime-gone', launch.call_args.args[0])
            self.assertFalse(launch.call_args.kwargs['previous_runtime_gone'])
            bg.resume_background(self.log, previous_runtime_gone=True)
            self.assertNotIn('--previous-runtime-gone', launch.call_args.args[0])
            self.assertTrue(launch.call_args.kwargs['previous_runtime_gone'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
