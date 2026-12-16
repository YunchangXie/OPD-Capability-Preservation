"""Prepare four frozen datasets, two OPD checkpoints, and the Qwen3-1.7B baseline."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download, snapshot_download

from eval_config import load_config
from eval_core import check_model_directory, model_provenance

# Compatibility views; command-line and notebook runs pass their selected config explicitly.
_DEFAULTS = load_config()
DRIVE_ROOT = _DEFAULTS.path('project_root')
MODELS = _DEFAULTS.models
MODEL_FILES = _DEFAULTS.download['model_files']
DATA_SOURCES = _DEFAULTS.datasets


def save_fixed(path, content):
    """Reuse identical files and refuse to replace a different frozen artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding='utf-8') != content:
            raise ValueError(f'Existing frozen file differs: {path}')
        return
    partial = path.with_name(path.name + '.partial')
    partial.write_text(content, encoding='utf-8')
    partial.replace(path)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + '\n'


def initialize_project(root, cfg=None):
    """Create the project on an already mounted Drive, or at an explicit local root."""
    cfg = cfg or load_config(root=root)
    root = cfg.path('project_root')
    if root.is_relative_to(cfg.path('drive_mount')):
        # Confirm the mounted Drive parent before creating project folders.
        list(root.parent.iterdir())
    root.mkdir(parents=True, exist_ok=True)
    list(root.iterdir())
    for name in ('model_dir', 'raw_data_dir', 'data_dir', 'eval_dir'):
        cfg.path(name).mkdir(parents=True, exist_ok=True)
    return root


def read_rows(path, cache_dir):
    path = Path(path)
    if path.suffix == '.jsonl':
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
                if line.strip()]
    return [dict(row) for row in load_dataset(
        'parquet', data_files={'test': str(path)}, split='test',
        cache_dir=str(cache_dir),
    )]


def prepare_datasets(root, selection, cfg=None):
    """Download source files and export stable question IDs without evaluating."""
    cfg = cfg or load_config(root=root)
    root = initialize_project(root, cfg)
    # Force a real directory read before writing anything under the Drive path.
    list(root.iterdir())
    cache_dir = cfg.path('dataset_cache_dir')
    suite_dir = cfg.path('data_dir')
    manifest = {'schema_version': 1, 'datasets': {}}
    loaded = {}
    assert selection['revision'] == cfg.datasets['mmlu']['revision']

    for task, source in cfg.datasets.items():
        source_dir = cfg.path('raw_data_dir') / task
        paths = [hf_hub_download(
            repo_id=source['repo_id'], repo_type='dataset',
            revision=source['revision'], filename=name,
            local_dir=str(source_dir), token=False,
        ) for name in source['files']]
        rows = read_rows(paths[0], cache_dir)
        original_count = len(rows)
        for i, row in enumerate(rows):
            row['source_index'] = i
            if task == 'gsm8k':
                row['id'] = f'gsm8k/main/test/{i}'
                assert isinstance(row['question'], str) and '####' in row['answer']
            elif task == 'math500':
                row['id'] = 'math500/' + row['unique_id']
                assert {'problem', 'answer', 'subject', 'level'} <= row.keys()
            elif task == 'ifeval':
                row['id'] = f"ifeval/{row['key']}"
                row['kwargs'] = [{k: v for k, v in kw.items() if v is not None}
                                 for kw in row['kwargs']]
                assert len(row['kwargs']) == len(row['instruction_id_list'])
            else:
                row['id'] = f'mmlu/all/test/{i}'
                assert len(row['choices']) == 4 and 0 <= row['answer'] < 4

        if task == 'mmlu':
            assert original_count == selection['original_count'] == 14042
            indices = selection['selected_test_indices']
            assert len(indices) == len(set(indices)) == 2000
            assert indices == sorted(indices)
            examples = defaultdict(list)
            for example in read_rows(paths[1], cache_dir):
                examples[example['subject']].append(example)
            assert len(examples) == 57 and all(len(x) == 5 for x in examples.values())
            rows = [rows[i] for i in indices]
            for row in rows:
                row['fewshot'] = examples[row['subject']]
            counts = defaultdict(int)
            for row in rows:
                counts[row['subject']] += 1
            assert dict(counts) == selection['subject_counts']
            save_fixed(suite_dir / 'mmlu_selection.json', json_text(selection))

        assert len(rows) == source['count'], (task, len(rows))
        assert len({row['id'] for row in rows}) == len(rows)
        payload = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
        save_fixed(suite_dir / f'{task}.jsonl', payload)
        info = dict(source, original_count=original_count,
                    output_file=f'{task}.jsonl',
                    sha256=hashlib.sha256(payload.encode('utf-8')).hexdigest())
        if task == 'mmlu':
            info['selection_file'] = 'mmlu_selection.json'
            info['num_fewshot'] = 5
        manifest['datasets'][task] = info
        loaded[task] = rows
        print(f'Prepared {task}: {len(rows)} questions', flush=True)

    save_fixed(suite_dir / 'manifest.json', json_text(manifest))
    print('Frozen data directory:', suite_dir)
    return loaded


def check_model_files(root, model_name, cfg=None):
    """Check the index, every referenced shard, and the inference metadata files."""
    cfg = cfg or load_config(root=root)
    folder, _, _ = cfg.models[model_name]
    model_dir = cfg.path('model_dir') / folder
    shards = check_model_directory(model_dir)
    size = sum((model_dir / name).stat().st_size for name in shards) / 1024**3
    return {'directory': str(model_dir), 'weight_shards': len(shards), 'weight_size_gib': size}


def download_model(root, model_name, cfg=None):
    """Download inference files without loading anything into GPU memory."""
    cfg = cfg or load_config(root=root)
    if model_name not in cfg.models:
        raise ValueError(f'Unknown model: {model_name}')
    folder, repo, revision = cfg.models[model_name]
    if not repo or not revision:
        raise ValueError(
            f'Model {model_name} needs downloading, but repo_id or revision is empty. '
            'Provide a download source or place the local model in its configured folder.'
        )
    root = initialize_project(root, cfg)
    model_dir = cfg.path('model_dir') / folder
    source_path = model_dir / 'download_source.json'
    expected_source = {'repo_id': repo, 'revision': revision}
    if source_path.exists() and json.loads(source_path.read_text()) != expected_source:
        raise ValueError(f'Existing model source differs; files were preserved: {source_path}')
    print(f'Downloading {model_name}: {repo} @ {revision}', flush=True)
    snapshot_download(
        repo_id=repo, revision=revision,
        local_dir=str(model_dir), token=False,
        allow_patterns=cfg.download['model_files'], max_workers=cfg.download['max_workers'],
    )
    info = check_model_files(root, model_name, cfg)
    save_fixed(source_path, json_text(expected_source))
    print(f'{model_name} ready: {model_dir}', flush=True)
    print(f"Weight shards: {info['weight_shards']}, total: {info['weight_size_gib']:.2f} GiB", flush=True)
    return model_dir


def verify_prepared_assets(root, selection, models=None, cfg=None):
    """Check the complete exported suite and model provenance without loading weights."""
    cfg = cfg or load_config(root=root)
    root = cfg.path('project_root')
    models = tuple(cfg.run['prepare_models']) if models is None else models
    suite_dir = cfg.path('data_dir')
    manifest = json.loads((suite_dir / 'manifest.json').read_text())
    counts = {}
    for task, source in cfg.datasets.items():
        info = manifest['datasets'][task]
        if any(info.get(key) != value for key, value in source.items()):
            raise ValueError(f'Dataset source differs: {task}')
        path = suite_dir / f'{task}.jsonl'
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != info['sha256']:
            raise ValueError(f'Frozen data checksum differs: {path}')
        rows = [json.loads(line) for line in payload.decode('utf-8').splitlines() if line.strip()]
        if len(rows) != source['count'] or len({r['id'] for r in rows}) != len(rows):
            raise ValueError(f'Frozen question count or IDs differ: {task}')
        if task == 'mmlu':
            actual_selection = json.loads((suite_dir / 'mmlu_selection.json').read_text())
            if (actual_selection != selection
                    or [r['source_index'] for r in rows] != selection['selected_test_indices']
                    or any(len(r['fewshot']) != 5 for r in rows)):
                raise ValueError('MMLU selection or five-shot examples differ.')
        counts[task] = len(rows)
        print(f'Data ready: {task} ({len(rows)} questions)', flush=True)
    model_info = {}
    for model_name in models:
        folder, repo, revision = cfg.models[model_name]
        model_provenance(cfg.path('model_dir') / folder, repo, revision)
        model_info[model_name] = check_model_files(root, model_name, cfg)
        print(f'Model ready: {model_name} ({model_info[model_name]["weight_shards"]} shards)', flush=True)
    print('ASSETS_READY: preparations verified; no model was loaded into GPU memory.', flush=True)
    return {'datasets': counts, 'models': model_info}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='Shared eval_config.toml; defaults to beside this script.')
    known, _ = parser.parse_known_args()
    cfg = load_config(known.config)
    parser.add_argument('--root', type=Path, help='Override paths.project_root.')
    parser.add_argument('--runtime-root', type=Path, help='Override the dataset cache runtime root.')
    parser.add_argument('--datasets-only', action='store_true')
    parser.add_argument('--model', choices=('all', 'both', *cfg.models), default='all',
                        help='all uses run.prepare_models; both retains the two OPD models.')
    args = parser.parse_args()
    cfg = load_config(args.config, root=args.root, runtime_root=args.runtime_root)
    root = cfg.path('project_root')
    selection = json.loads(cfg.path('selection_file').read_text())
    prepare_datasets(root, selection, cfg)
    if args.datasets_only:
        models = ()
    elif args.model == 'all':
        models = tuple(cfg.run['prepare_models'])
    elif args.model == 'both':
        # if running 2 model evaluation, they are frozen
        models = ('vanilla', 'prefix')
    else:
        models = (args.model,)

    for model_name in models:
        folder, _, _ = cfg.models[model_name]
        model_folder = cfg.path("model_dir")/folder

        # Use an existing local export when present.
        if model_folder.is_dir():
            print(f"Model already exists, skipping: {model_folder}", flush=True)
            continue

        download_model(root, model_name, cfg)

    verify_prepared_assets(root, selection, models, cfg)


if __name__ == '__main__':
    main()
