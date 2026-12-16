"""Read the shared TOML configuration and resolve all project/runtime directories."""

import copy
import hashlib
import json
from pathlib import Path
import tomllib

DEFAULT_CONFIG = Path(__file__).resolve().with_name('eval_config.toml')
TASKS = {'gsm8k', 'math500', 'ifeval', 'mmlu'}


class EvalConfig:
    def __init__(self, source, settings):
        self.source = Path(source).expanduser().resolve()
        self.settings = copy.deepcopy(settings)
        self.run = self.settings['run']
        self.inference = self.settings['inference']
        batches = self.inference.setdefault('batch_size', {})
        if not isinstance(batches, dict):
            raise ValueError('inference.batch_size must be a table of task=positive integer.')
        for task in sorted(TASKS):
            batches.setdefault(task, 1)
        self.datasets = self.settings['datasets']
        self.suites = self.settings['suites']
        self.download = self.settings['download']
        self.models = {name: (value['folder'], value.get('repo_id', ''), value.get('revision', ''))
                       for name, value in self.settings['models'].items()}
        self._validate()
        self.models = {name: (folder, repo.strip(), revision.strip())
                       for name, (folder, repo, revision) in self.models.items()}
        p = self.settings['paths']

        def at(base, value):
            return (Path(base) / Path(value).expanduser()).resolve()

        project = at(self.source.parent, p['project_root'])
        runtime = at(self.source.parent, p['runtime_root'])
        evaluation = at(project, p['eval_dir'])
        logs = at(evaluation, p['logs_subdir'])
        self.paths = {
            'drive_mount': at(self.source.parent, p['drive_mount']),
            'project_root': project, 'runtime_root': runtime, 'eval_dir': evaluation,
            'script_dir': at(evaluation, p['script_subdir']),
            'model_dir': at(project, p['model_dir']),
            'raw_data_dir': at(project, p['raw_data_dir']),
            'data_dir': at(project, p['data_dir']),
            'runtime_model_dir': at(runtime, p['runtime_model_subdir']),
            'dataset_cache_dir': at(runtime, p['dataset_cache_subdir']),
            'nltk_dir': at(runtime, p['nltk_subdir']),
            'background_dir': at(runtime, p['background_subdir']),
            'logs_dir': logs, 'results_dir': at(evaluation, p['results_subdir']),
            'snapshots_dir': at(logs, p['snapshots_subdir']),
            'selection_file': at(self.source.parent, p['selection_file']),
        }

    def _validate(self):
        for task, size in self.inference['batch_size'].items():
            if task not in TASKS or type(size) is not int or size <= 0:
                raise ValueError(f'Invalid batch size: {task}={size!r}; use a supported task and positive integer.')
        if not self.models or self.run['model'] not in self.models:
            raise ValueError('run.model must name a configured model.')
        if any(m not in self.models for m in self.run['prepare_models']):
            raise ValueError('run.prepare_models contains an unknown model.')
        if type(self.run['smoke_limit']) is not int or self.run['smoke_limit'] <= 0:
            raise ValueError('run.smoke_limit must be a positive integer.')
        if type(self.run['log_tail_lines']) is not int or self.run['log_tail_lines'] <= 0:
            raise ValueError('run.log_tail_lines must be a positive integer.')
        if (self.inference['dtype'] != 'float32' or self.inference['tf32'] is not False
                or self.inference['autocast'] is not False):
            raise ValueError('The current protocol requires float32, tf32=false, autocast=false.')
        if type(self.inference['gpu_id']) is not int or self.inference['gpu_id'] < 0:
            raise ValueError('inference.gpu_id must be a nonnegative integer.')
        if self.inference['attention'] not in ('sdpa', 'eager'):
            raise ValueError('FP32 attention must be sdpa or eager.')
        if type(self.inference['seed']) is not int or self.inference['seed'] < 0:
            raise ValueError('inference.seed must be a nonnegative integer.')
        for name in ('enable_thinking', 'do_sample'):
            if type(self.inference[name]) is not bool:
                raise ValueError(f'inference.{name} must be a boolean.')
        if type(self.inference['num_beams']) is not int or self.inference['num_beams'] <= 0:
            raise ValueError('inference.num_beams must be a positive integer.')
        if (self.inference['temperature'] <= 0 or not 0 < self.inference['top_p'] <= 1
                or type(self.inference['top_k']) is not int or self.inference['top_k'] < 0
                or self.inference['repetition_penalty'] <= 0):
            raise ValueError('Invalid generation sampling parameters.')
        for task in TASKS - {'mmlu'}:
            value = self.inference['max_new_tokens'][task]
            if type(value) is not int or value <= 0:
                raise ValueError(f'Invalid token budget: {task}')
        if not self.suites or any(not tasks or len(tasks) != len(set(tasks))
                                  or not set(tasks) <= TASKS for tasks in self.suites.values()):
            raise ValueError('Each suite must contain unique supported tasks.')
        if not TASKS <= self.datasets.keys():
            raise ValueError('All four dataset sources must be configured.')
        for name, (folder, repo, revision) in self.models.items():
            if (not isinstance(folder, str) or Path(folder).name != folder or folder in ('', '.', '..')
                    or not isinstance(repo, str) or not isinstance(revision, str)):
                raise ValueError(f'Invalid model source or folder: {name}')
        if self.download['max_workers'] <= 0 or self.download['resource_timeout_seconds'] <= 0:
            raise ValueError('Download workers and timeout must be positive.')

    def path(self, name):
        return self.paths[name]

    def batch_size(self, task):
        return self.inference['batch_size'][task]

    def validate_models(self, models):
        names = list(models)
        if not names or len(set(names)) != len(names):
            raise ValueError('Model sequence must contain unique model names.')
        for name in names:
            if name not in self.models:
                raise ValueError(f'Unknown configured model: {name}')
        return names

    def resolve_run_name(self, model, suite='', *, full=False, limit=None):
        phase = 'full' if full else f'smoke{self.run["smoke_limit"] if limit is None else limit}'
        group = f'{suite}_' if suite else ''
        template = self.run['run_name']
        try:
            name = (template.format(model=model, suite=suite, phase=phase) if template else
                    f'{model}_fp32_{group}{phase}')
        except (KeyError, ValueError, IndexError) as error:
            raise ValueError(f'Invalid run_name template: {template!r}') from error
        if not name or Path(name).name != name or name in ('.', '..'):
            raise ValueError('run_name must resolve to a plain directory name.')
        return name

    def sequence_layout(self, suite, models, *, full=False, limit=None):
        names = self.validate_models(models)
        runs = {name: self.resolve_run_name(name, suite, full=full, limit=limit) for name in names}
        if len(set(runs.values())) != len(runs):
            raise ValueError('Model result directories collide; include {model} in run_name.')
        identity = {'models': names, 'tasks': self.suites[suite],
                    'outputs': [str(self.path('results_dir') / runs[name]) for name in names]}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        return runs, self.path('logs_dir') / f'{suite}_sequence_{key}.json'

    def updated(self, *, paths=None, run=None, batch_sizes=None):
        settings = copy.deepcopy(self.settings)
        settings['paths'].update(paths or {})
        settings['run'].update(run or {})
        settings['inference']['batch_size'].update(batch_sizes or {})
        return EvalConfig(self.source, settings)

    def effective(self):
        return {'settings': copy.deepcopy(self.settings),
                'resolved_paths': {name: str(path) for name, path in self.paths.items()}}

    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.effective(), sort_keys=True).encode()).hexdigest()


def parse_batch_overrides(values):
    """Parse repeated CLI TASK=N values; reject ambiguous duplicate assignments."""
    overrides = {}
    for value in values:
        task, separator, raw = value.partition('=')
        task = task.strip()
        try:
            size = int(raw)
        except ValueError:
            raise ValueError(f'Invalid --batch-size {value!r}; expected TASK=positive integer.') from None
        if not separator or task not in TASKS or size <= 0:
            raise ValueError(f'Invalid --batch-size {value!r}; expected a supported TASK=positive integer.')
        if task in overrides:
            raise ValueError(f'Duplicate --batch-size for {task}.')
        overrides[task] = size
    return overrides


def command_batch_overrides(command):
    """Read the same overrides when launching/replaying a background command."""
    values = []
    for i, argument in enumerate(command):
        if argument == '--batch-size':
            if i + 1 >= len(command):
                raise ValueError('--batch-size requires TASK=N.')
            values.append(command[i + 1])
        elif argument.startswith('--batch-size='):
            values.append(argument.split('=', 1)[1])
    return parse_batch_overrides(values)


def load_config(path=None, *, root=None, runtime_root=None):
    source = Path(path or DEFAULT_CONFIG).expanduser().resolve()
    with source.open('rb') as stream:
        cfg = EvalConfig(source, tomllib.load(stream))
    overrides = {}
    if root is not None:
        overrides['project_root'] = str(Path(root).expanduser().resolve())
    if runtime_root is not None:
        overrides['runtime_root'] = str(Path(runtime_root).expanduser().resolve())
    return cfg.updated(paths=overrides) if overrides else cfg
