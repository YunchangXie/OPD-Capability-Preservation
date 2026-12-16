"""Launch detached evaluations using shared configuration and durable source snapshots."""
import ast
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import uuid

from eval_config import load_config, command_batch_overrides

_BG_CHILDREN = {}


def _bg_reap():
    for pid, child in list(_BG_CHILDREN.items()):
        if child.poll() is not None:
            del _BG_CHILDREN[pid]


_BG_WORKER = r'''
import datetime, json, os, signal, socket, subprocess, sys, traceback
from pathlib import Path

def identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except FileNotFoundError:
        result = subprocess.run(["ps", "-p", str(pid), "-o", "stat=", "-o", "lstart="],
                                capture_output=True, text=True)
        parts = result.stdout.strip().split(None, 1)
        return parts[1] if len(parts) == 2 and not parts[0].startswith("Z") else None
    except (PermissionError, ProcessLookupError):
        return None

def save(state):
    target = Path(state["status_path"])
    partial = target.with_name(target.name + ".partial-" + str(os.getpid()))
    partial.write_text(json.dumps(state, indent=2) + "\n")
    os.replace(partial, target)

state = json.loads(Path(sys.argv[1]).read_text())
# Keep the inherited lock descriptor open until the supervisor exits.
lock_fd = int(sys.argv[2])
signal.signal(signal.SIGHUP, signal.SIG_IGN)
state.update(status="running", pid=os.getpid(), pid_identity=identity(os.getpid()))
try:
    save(state)
    print("BACKGROUND_STARTED", state["attempt"], "supervisor_pid=" + str(os.getpid()), flush=True)
    with open(state["log_path"], "ab", buffering=0) as output:
        process = subprocess.Popen(
            state["command"], cwd=state["cwd"], stdin=subprocess.DEVNULL,
            stdout=output, stderr=subprocess.STDOUT, close_fds=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        state.update(eval_pid=process.pid, eval_pid_identity=identity(process.pid))
        save(state)
        code = process.wait()
    state.update(status="completed" if code == 0 else "failed", returncode=code)
except BaseException as error:
    traceback.print_exc()
    state.update(status="failed", error=repr(error), returncode=None)
finally:
    state["ended_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    save(state)
    print("BACKGROUND_FINISHED", state["status"], "returncode=" + str(state.get("returncode")), flush=True)
'''


def _bg_owner():
    boot = Path('/proc/sys/kernel/random/boot_id')
    return {'hostname': socket.gethostname(),
            'boot_id': boot.read_text().strip() if boot.exists() else None}


def _bg_pid_identity(pid):
    if pid is None:
        return None
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else fields[19]
    except FileNotFoundError:
        result = subprocess.run(['ps', '-p', str(pid), '-o', 'stat=', '-o', 'lstart='],
                                capture_output=True, text=True)
        parts = result.stdout.strip().split(None, 1)
        return parts[1] if len(parts) == 2 and not parts[0].startswith('Z') else None
    except (PermissionError, ProcessLookupError):
        return None


def _bg_flag(command, name, default=None):
    return command[command.index(name) + 1] if name in command else default


def _bg_atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.partial-' + uuid.uuid4().hex)
    partial.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    os.replace(partial, path)


def _bg_latest(log_path):
    folder = Path(str(Path(log_path).resolve()) + '.background')
    pointer = folder / 'latest.json'
    if not pointer.exists():
        return None
    return json.loads((folder / json.loads(pointer.read_text())['file']).read_text())


def _bg_live(state):
    _bg_reap()
    if state['owner'] != _bg_owner():
        return None
    for pid_key, identity_key in [('pid', 'pid_identity'), ('eval_pid', 'eval_pid_identity')]:
        expected = state.get(identity_key)
        if expected is not None and _bg_pid_identity(state.get(pid_key)) == expected:
            return True
    return False


def _bg_config(command, root):
    cfg = load_config(_bg_flag(command, '--config'), root=root,
                      runtime_root=_bg_flag(command, '--runtime-root'))
    return cfg.updated(batch_sizes=command_batch_overrides(command))


def _bg_configuration(cfg):
    value = cfg.effective()
    value['settings'].pop('paths')
    value['resolved_paths'].pop('selection_file')
    return value


def _bg_snapshot(command, root):
    """Persist the runner and rewrite the launch to use that immutable snapshot."""
    command = list(command)
    tree, source_dir, source_literal, script_index = None, None, None, None
    if '-c' in command:
        code_index = command.index('-c') + 1
        tree = ast.parse(command[code_index])
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Attribute)
                    and isinstance(node.func.value.value, ast.Name)
                    and node.func.value.value.id == 'sys'
                    and node.func.value.attr == 'path' and node.func.attr == 'insert'
                    and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)):
                candidate = Path(node.args[1].value)
                if (candidate / 'eval_core.py').is_file():
                    source_dir = candidate.resolve()
                    source_literal = node.args[1].value
                    break
    else:
        for index, value in enumerate(command[1:], 1):
            candidate = Path(value)
            if candidate.suffix == '.py' and (candidate.parent / 'eval_core.py').is_file():
                source_dir, script_index = candidate.parent.resolve(), index
                break
    if source_dir is None:
        raise ValueError('Cannot locate eval_core.py in this launch command.')
    cfg = _bg_config(command, root)
    configurable = (source_dir / 'eval_config.py').is_file()
    files = {p.name: p.read_bytes() for p in source_dir.glob('*.py') if p.is_file()}
    files['requirements-eval.txt'] = (source_dir / 'requirements-eval.txt').read_bytes()
    if configurable:
        files['eval_config.toml'] = cfg.source.read_bytes()
        selection = cfg.path('selection_file')
        if selection.is_file():
            files['mmlu_selection.json'] = selection.read_bytes()
    for path in (source_dir / 'vendor').rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
            files[str(path.relative_to(source_dir))] = path.read_bytes()
    manifest = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    snapshot = cfg.path('snapshots_dir') / fingerprint
    for name, data in files.items():
        target = snapshot / name
        if target.exists():
            if target.read_bytes() != data:
                raise RuntimeError('Source snapshot differs: ' + str(target))
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + '.partial-' + uuid.uuid4().hex)
            partial.write_bytes(data)
            os.replace(partial, target)
    if tree is not None:
        class Rewrite(ast.NodeTransformer):
            def visit_Constant(self, node):
                if isinstance(node.value, str) and node.value == source_literal:
                    return ast.copy_location(ast.Constant(str(snapshot)), node)
                return node
        command[code_index] = ast.unparse(Rewrite().visit(tree))
    else:
        command[script_index] = str(snapshot / Path(command[script_index]).name)
    if configurable:
        # Old, pre-config snapshots retain their original command and parser.
        for flag, value in [('--config', str(snapshot / 'eval_config.toml')),
                            ('--runtime-root', str(cfg.path('runtime_root')))]:
            if flag in command:
                command[command.index(flag) + 1] = value
            else:
                command.extend([flag, value])
    command[0] = sys.executable
    return command, str(snapshot)


def _bg_foreground_pids(root):
    """Detect existing notebook-launched evaluators on this Linux runtime."""
    found = []
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv = [part.decode() for part in path.read_bytes().split(b'\0') if part]
            if (_bg_flag(argv, '--root') == str(root)
                    and ('--full' in argv or '--limit' in argv)
                    and any('eval_' in part or 'from eval_core import main' in part for part in argv)):
                found.append(int(path.parent.name))
        except (FileNotFoundError, PermissionError, UnicodeDecodeError, IndexError):
            pass
    return found


def run_with_output(command, log_path, *, previous_runtime_gone=False):
    """Start one detached evaluator on this runtime; return without waiting for it."""
    import datetime
    import fcntl

    _bg_reap()
    command = list(map(str, command))
    requested_command = list(command)
    root_arg = _bg_flag(command, '--root')
    if root_arg is None:
        raise ValueError('Pass --root explicitly to the evaluation command.')
    root, log_path = Path(root_arg).resolve(), Path(log_path).resolve()
    cfg = _bg_config(command, root)
    configuration = _bg_configuration(cfg)
    list(root.iterdir())  # Verify that the project/Drive is actually readable.
    if Path.home() == root or root == Path('/'):
        raise ValueError('Expected the evaluation project directory.')
    old = _bg_latest(log_path)
    if old:
        live = _bg_live(old)
        if live:
            keys = ('--root', '--model', '--run-name', '--limit')
            if (any(_bg_flag(command, key) != _bg_flag(old['command'], key) for key in keys)
                    or ('--full' in command) != ('--full' in old['command'])):
                raise RuntimeError('This log belongs to an active evaluation with different launch arguments.')
            if old.get('configuration') is not None and old['configuration'] != configuration:
                raise RuntimeError('This log belongs to an active evaluation with different configuration.')
            def model_sequence(cmd):
                if '--models' not in cmd:
                    return None
                start = cmd.index('--models') + 1
                end = next((i for i in range(start, len(cmd)) if cmd[i].startswith('--')), len(cmd))
                return cmd[start:end]
            if model_sequence(command) != model_sequence(old['command']):
                raise RuntimeError('This log belongs to an active evaluation with a different model sequence.')
            print('Already running:', old.get('eval_pid', old.get('pid')), '\nLog:', log_path)
            return old
        if live is None and old['status'] in ('starting', 'running') and not previous_runtime_gone:
            raise RuntimeError('Previous runtime may still be running. Reconnect/check it first; '
                               'use previous_runtime_gone=True only after confirming it stopped.')

    runtime_dir = cfg.path('background_dir')
    runtime_dir.mkdir(parents=True, exist_ok=True)
    lock = (runtime_dir / f'gpu{cfg.inference["gpu_id"]}.lock').open('a+')
    try:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('A background evaluation is already active on this runtime.') from None
        active = _bg_foreground_pids(root)
        if active:
            raise RuntimeError(f'An existing evaluation is active: PIDs {active}. Do not start a second copy.')
        if previous_runtime_gone and '--models' in command and '--previous-runtime-gone' not in command:
            command.append('--previous-runtime-gone')
        command, snapshot = _bg_snapshot(command, root)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        folder = Path(str(log_path) + '.background')
        folder.mkdir(parents=True, exist_ok=True)
        attempt = uuid.uuid4().hex
        state_path = folder / (attempt + '.json')
        state = {
            'attempt': attempt, 'status': 'starting', 'owner': _bg_owner(),
            'command': command, 'requested_command': requested_command,
            'cwd': os.getcwd(), 'log_path': str(log_path),
            'status_path': str(state_path), 'source_snapshot': snapshot,
            'configuration': configuration,
            'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        _bg_atomic(state_path, state)
        with log_path.open('ab', buffering=0) as output:
            process = subprocess.Popen(
                [sys.executable, '-u', '-c', _BG_WORKER, str(state_path), str(lock.fileno())],
                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True, pass_fds=(lock.fileno(),),
            )
        _BG_CHILDREN[process.pid] = process
        _bg_atomic(folder / 'latest.json', {'file': state_path.name})
        print('Background supervisor PID:', process.pid)
        print('Log:', log_path)
        print('Status:', state_path)
        print('Cell returned; evaluation continues independently.')
        return {'pid': process.pid, 'status_path': str(state_path), 'log_path': str(log_path)}
    finally:
        # Close only this copy: the worker retains the inherited lifetime lock.
        lock.close()


def show_background(log_path, lines=12):
    """Read the latest status and log tail without waiting for the evaluation."""
    _bg_reap()
    log_path = Path(log_path)
    state = _bg_latest(log_path)
    if state is None:
        print('No background-launch status found for:', log_path)
        return None
    live = _bg_live(state)
    print('Saved status:', state['status'], '| returncode:', state.get('returncode'))
    print('Process check:', 'alive' if live else 'not alive' if live is False else 'different runtime; unknown')
    if state['status'] in ('starting', 'running') and live is False:
        print('Supervisor/evaluator no longer present; check saved task results before resuming.')
    with log_path.open('rb') as source:
        source.seek(0, 2)
        source.seek(max(0, source.tell() - 12000))
        tail = source.read().decode('utf-8', errors='replace')
    print('\n'.join(tail.splitlines()[-lines:]))
    return state


def resume_background(log_path, *, previous_runtime_gone=False):
    """Replay the saved command/source; the evaluator validates and resumes records."""
    state = _bg_latest(log_path)
    if state is None:
        raise ValueError('No saved background launch found for this log.')
    command = [argument for argument in state['command'] if argument != '--previous-runtime-gone']
    return run_with_output(command, log_path,
                           previous_runtime_gone=previous_runtime_gone)


if __name__ in ('__main__', '<run_path>'):
    print('Background launcher ready. Existing evaluations and runner files were not modified.')
