"""Single-GPU FP32 evaluation with frozen protocols and per-question recovery."""

import argparse
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from functools import lru_cache
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid

from eval_config import load_config, parse_batch_overrides

HERE = Path(__file__).resolve().parent
_DEFAULTS = load_config()
DEFAULT_ROOT = _DEFAULTS.path('project_root')
MODELS = _DEFAULTS.models
CAPS = _DEFAULTS.inference['max_new_tokens']

MATH_SUBJECTS = {
    'abstract_algebra', 'college_mathematics', 'elementary_mathematics',
    'high_school_mathematics', 'high_school_statistics',
}
GSM_INSTRUCTION = (
    'Solve the math problem. Show a concise calculation. End with #### followed '
    'by the numeric answer, for example: #### 42.'
)
MATH_INSTRUCTION = r'Solve the math problem. Show your reasoning and put your final answer in \boxed{}.'
NUMBER = r'[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)'


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(8 * 1024**2), b''):
            value.update(chunk)
    return value.hexdigest()


def atomic_json(path, content):
    """Publish a complete JSON file, leaving interrupted temporary writes unused."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    with temp.open('w', encoding='utf-8') as out:
        json.dump(content, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write('\n')
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp, path)


def read_rows(path):
    with Path(path).open(encoding='utf-8') as source:
        return [json.loads(line) for line in source if line.strip()]


def freeze(path, content):
    if path.exists():
        if json.loads(path.read_text()) != content:
            raise ValueError(f'Run configuration differs; choose a new --run-name: {path}')
    else:
        atomic_json(path, content)


def gsm_answer(text):
    """Require an explicit final-answer marker, never an arbitrary last number."""
    matches = re.findall(r'####\s*\$?\s*(' + NUMBER + r')(?=\s|$|[.!?])', text)
    if not matches:
        matches = re.findall(r'\\boxed\{\s*\$?\s*(' + NUMBER + r')\s*\}', text)
    if not matches:
        return None
    try:
        number = Decimal(matches[-1].replace(',', ''))
        return str(number.normalize())
    except InvalidOperation:
        return None


def mcq_text(row, include_answer=False):
    text = row['question'].strip() + '\n'
    text += '\n'.join(f'{letter}. {choice}' for letter, choice in zip('ABCD', row['choices']))
    text += '\nAnswer:'
    return text + ' ' + 'ABCD'[row['answer']] if include_answer else text


def messages(task, row):
    if task == 'gsm8k':
        return [{'role': 'system', 'content': GSM_INSTRUCTION},
                {'role': 'user', 'content': row['question']}]
    if task == 'math500':
        return [{'role': 'system', 'content': MATH_INSTRUCTION},
                {'role': 'user', 'content': row['problem']}]
    if task == 'ifeval':
        return [{'role': 'user', 'content': row['prompt']}]
    if task == 'mmlu':
        assert len(row['fewshot']) == 5
        subject = row['subject'].replace('_', ' ')
        content = f'The following are multiple choice questions (with answers) about {subject}.\n\n'
        content += '\n\n'.join(mcq_text(item, True) for item in row['fewshot'])
        content += '\n\n' + mcq_text(row)
        return [{'role': 'user', 'content': content}]
    raise ValueError(task)


def render_prompt(tokenizer, task, row, cfg=None):
    conversation = messages(task, row)
    if task == 'mmlu':
        # Score " A"/" B"/" C"/" D" directly after the final Answer:.
        # A chat template would insert an assistant boundary at that position.
        text = conversation[0]['content']
        assert text.endswith('\nAnswer:')
        return text
    cfg = cfg or load_config()
    return tokenizer.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=True,
        enable_thinking=cfg.inference['enable_thinking'],
    )


def grade(task, row, response, cfg=None):
    if task == 'gsm8k':
        predicted, gold = gsm_answer(response), gsm_answer(row['answer'])
        if gold is None:
            raise ValueError(f"Unparsed GSM8K reference: {row['id']}")
        return {'correct': predicted == gold, 'predicted': predicted, 'gold': gold,
                'extraction_failed': predicted is None}
    if task == 'math500':
        from math_verify import parse, verify, LatexExtractionConfig, ExprExtractionConfig
        latex = LatexExtractionConfig(boxed_match_priority=0)
        gold = parse(r'\boxed{' + row['answer'] + '}', extraction_config=[latex])
        if not gold:
            raise ValueError(f"Unparsed MATH reference: {row['id']}")
        predicted = parse(response, extraction_config=[latex, ExprExtractionConfig()])
        serialized = []
        for item in predicted:
            try:
                serialized.append(str(item))
            except ValueError:
                serialized.append('<integer exceeds serialization limit>')
        return {'correct': bool(verify(gold, predicted)), 'predicted': serialized,
                'gold': row['answer'], 'extraction_failed': not bool(predicted)}
    if task == 'ifeval':
        if str(HERE / 'vendor') not in sys.path:
            sys.path.insert(0, str(HERE / 'vendor'))
        import nltk
        cfg = cfg or load_config()
        nltk_dir = str(cfg.path('nltk_dir'))
        if nltk_dir not in nltk.data.path:
            nltk.data.path.insert(0, nltk_dir)
        from langdetect import DetectorFactory
        from instruction_following_eval import evaluation_lib
        DetectorFactory.seed = cfg.inference['seed']
        random.seed(cfg.inference['seed'])
        example = evaluation_lib.InputExample(
            key=row['key'], instruction_id_list=row['instruction_id_list'],
            prompt=row['prompt'], kwargs=row['kwargs'],
        )
        mapping = {row['prompt']: response}
        strict = evaluation_lib.test_instruction_following_strict(example, mapping)
        loose = evaluation_lib.test_instruction_following_loose(example, mapping)
        return {'correct': bool(strict.follow_all_instructions),
                'strict_prompt': bool(strict.follow_all_instructions),
                'loose_prompt': bool(loose.follow_all_instructions),
                'strict_instructions': list(map(bool, strict.follow_instruction_list)),
                'loose_instructions': list(map(bool, loose.follow_instruction_list))}
    raise ValueError(task)


def continuation_scores(model, tokenizer, prefix):
    """Single-question compatibility interface for the batched scorer."""
    return continuation_scores_batch(model, tokenizer, [prefix])[0]


def continuation_scores_batch(model, tokenizer, prefixes):
    """Score B questions x 4 candidates, excluding prompt and padding tokens."""
    import torch
    import torch.nn.functional as F
    if not prefixes:
        return []
    suffixes = [tokenizer.encode(' ' + letter, add_special_tokens=False) for letter in 'ABCD']
    assert all(suffixes)
    sequences = [prefix + suffix for prefix in prefixes for suffix in suffixes]
    width = max(map(len, sequences))
    # Left padding aligns candidate ends, so only the final few logits are needed
    # even when question lengths differ. Position IDs exclude the padding offset.
    ids = torch.tensor([[tokenizer.pad_token_id] * (width - len(seq)) + seq
                        for seq in sequences], device=model.device)
    masks = torch.tensor([[0] * (width - len(seq)) + [1] * len(seq)
                          for seq in sequences], device=model.device)
    positions = (masks.cumsum(-1) - 1).clamp_min(0)
    keep = max(map(len, suffixes)) + 1
    with torch.inference_mode():
        logits = model(input_ids=ids, attention_mask=masks, position_ids=positions, use_cache=False,
                       logits_to_keep=keep).logits
    scores = []
    for i in range(len(sequences)):
        suffix = suffixes[i % 4]
        start = keep - len(suffix) - 1
        scores.append(-F.cross_entropy(
            logits[i, start:start + len(suffix)].float(),
            torch.tensor(suffix, device=model.device), reduction='sum',
        ).item())
    if not all(math.isfinite(score) for score in scores):
        raise ValueError('Non-finite MMLU continuation score')
    return [scores[i:i + 4] for i in range(0, len(scores), 4)]


class Engine:
    def __init__(self, model_dir, cfg=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version
        if not torch.cuda.is_available():
            raise RuntimeError('This runner requires an allocated GPU runtime.')
        self.cfg = cfg or load_config()
        inference = self.cfg.inference
        # Preserve FP32 computation: no autocast, quantization, or TF32 matmuls.
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(inference['seed'])
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.tokenizer.padding_side = 'left'
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Transformers 4 expects torch_dtype; version 5 renamed it to dtype.
        dtype_key = 'dtype' if int(transformers_version.split('.')[0]) >= 5 else 'torch_dtype'
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), **{dtype_key: torch.float32}, device_map={'': inference['gpu_id']},
            attn_implementation=inference['attention'], local_files_only=True,
        ).requires_grad_(False).eval()
        assert all(p.dtype == torch.float32 for p in self.model.parameters())
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        self.eos = sorted(set(x for x in eos + [self.tokenizer.eos_token_id,
            self.tokenizer.convert_tokens_to_ids('<|endoftext|>')] if x is not None))
        print('Loaded model:', self.model.device, next(self.model.parameters()).dtype, flush=True)

    def infer(self, task, row):
        """Keep the single-item API on the same implementation as batch inference."""
        return self.infer_batch(task, [row])[0]

    def infer_batch(self, task, rows):
        import torch
        if not rows:
            return []
        cfg = getattr(self, 'cfg', None) or load_config()
        inference = cfg.inference
        texts = [render_prompt(self.tokenizer, task, row, cfg) for row in rows]
        context = self.model.config.max_position_embeddings
        results = []
        if task == 'mmlu':
            prefixes = self.tokenizer(texts, add_special_tokens=False)['input_ids']
            lengths = [len(prefix) for prefix in prefixes]
            budget = max(len(self.tokenizer.encode(' ' + letter, add_special_tokens=False))
                         for letter in 'ABCD')
            for row, length in zip(rows, lengths):
                if length + budget > context:
                    raise ValueError(f"Prompt plus candidate exceeds context: {row['id']}")
            started = time.monotonic()
            scores_batch = continuation_scores_batch(self.model, self.tokenizer, prefixes)
            for row, scores in zip(rows, scores_batch):
                predicted = max(range(4), key=lambda i: scores[i])
                results.append({'scores': dict(zip('ABCD', scores)),
                                'predicted': 'ABCD'[predicted], 'gold': 'ABCD'[row['answer']],
                                'correct': predicted == row['answer']})
        else:
            from transformers import GenerationConfig
            self.tokenizer.padding_side = 'left'
            inputs = self.tokenizer(texts, add_special_tokens=False, padding=True,
                                    return_tensors='pt').to(self.model.device)
            lengths = inputs['attention_mask'].sum(-1).tolist()
            budget = inference['max_new_tokens'][task]
            for row, length in zip(rows, lengths):
                if length + budget > context:
                    raise ValueError(f"Prompt plus response budget exceeds context: {row['id']}")
            config = GenerationConfig(
                do_sample=inference['do_sample'], num_beams=inference['num_beams'],
                temperature=inference['temperature'], top_p=inference['top_p'], top_k=inference['top_k'],
                repetition_penalty=inference['repetition_penalty'],
                max_new_tokens=budget, use_cache=True,
                eos_token_id=self.eos, pad_token_id=self.tokenizer.pad_token_id,
            )
            started = time.monotonic()
            with torch.inference_mode():
                output = self.model.generate(**inputs, generation_config=config)
            # All generated suffixes begin after the padded batch input width.
            generated = output[:, inputs['input_ids'].shape[1]:].tolist()
            if len(generated) != len(rows):
                raise ValueError('Generation returned a different number of answers than questions.')
            for tokens in generated:
                end = next((i for i, token in enumerate(tokens) if token in self.eos), None)
                ended = end is not None
                if ended:
                    tokens = tokens[:end + 1]  # Retain EOS, as in single-item records.
                results.append({'response': self.tokenizer.decode(tokens, skip_special_tokens=True),
                                'response_token_ids': tokens, 'response_tokens': len(tokens),
                                'truncated': not ended, 'stop_reason': 'eos' if ended else 'length'})
        elapsed = time.monotonic() - started
        if len(results) != len(rows):
            raise ValueError('Inference returned a different number of answers than questions.')
        for result, text, length in zip(results, texts, lengths):
            result.update(prompt_tokens=length, prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                          batch_generation_seconds=elapsed)
            if len(rows) == 1:
                result['generation_seconds'] = elapsed
        return results


def check_model_directory(directory):
    """Validate inference files for an indexed or single-file safetensors model."""
    directory = Path(directory)
    for name in ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json'):
        if not (directory / name).is_file() or not (directory / name).stat().st_size:
            raise ValueError(f'Missing or empty model file: {directory / name}')
    template = directory / 'chat_template.jinja'
    if template.exists():
        if not template.is_file() or not template.stat().st_size:
            raise ValueError(f'Invalid chat template: {template}')
    elif not json.loads((directory / 'tokenizer_config.json').read_text()).get('chat_template'):
        raise ValueError(f'Missing standalone or embedded chat template: {directory}')
    index = directory / 'model.safetensors.index.json'
    if index.exists() and (directory / 'model.safetensors').exists():
        raise ValueError(f'Ambiguous single-file and sharded model weights: {directory}')
    if index.exists():
        mapping = json.loads(index.read_text()).get('weight_map')
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f'Empty or invalid model weight index: {index}')
        if any(not isinstance(name, str) or Path(name).name != name for name in mapping.values()):
            raise ValueError(f'Invalid model weight filename: {index}')
        weights = sorted(set(mapping.values()))
    else:
        weights = ['model.safetensors']
    for name in weights:
        if not (directory / name).is_file() or not (directory / name).stat().st_size:
            raise ValueError(f'Missing or empty weight shard: {directory / name}')
    return weights


def model_provenance(directory, repo, revision):
    """Use existing HF receipts when present; local models need no invented repo."""
    directory = Path(directory)
    expected = {'repo_id': repo, 'revision': revision}
    receipt = directory / 'download_source.json'
    recorded = json.loads(receipt.read_text()) if receipt.exists() else None
    if receipt.exists() and not isinstance(recorded, dict):
        raise ValueError(f'Invalid model source record: {receipt}')
    if recorded is not None:
        if (not isinstance(recorded, dict)
                or any(value and recorded.get(key) != value for key, value in expected.items())):
            raise ValueError(f'Model source record does not match the configured revision: {directory}')
        if repo and revision:
            return recorded
    local = dict(expected, source_type='local', directory=str(directory.resolve()))
    if recorded is not None:
        local['recorded_source'] = recorded
    return local


def model_fingerprint(directory, weights):
    directory = Path(directory)
    names = list(weights) + ['config.json', 'generation_config.json', 'tokenizer.json',
                             'tokenizer_config.json']
    for optional in ('model.safetensors.index.json', 'chat_template.jinja'):
        if (directory / optional).is_file():
            names.append(optional)
    return {name: digest(directory / name) for name in names}


def stage_model(root, model_name, runtime_root, cfg=None):
    cfg = cfg or load_config(root=root, runtime_root=runtime_root)
    folder, repo, revision = cfg.models[model_name]
    source = cfg.path('model_dir') / folder
    weights = check_model_directory(source)
    provenance = model_provenance(source, repo, revision)
    target = cfg.path('runtime_model_dir') / folder
    target.mkdir(parents=True, exist_ok=True)
    if source.resolve() != target.resolve():
        for name in ('model.safetensors', 'model.safetensors.index.json', 'chat_template.jinja'):
            if (target / name).exists() and not (source / name).exists():
                raise ValueError(f'Stale model layout in runtime directory; use a clean runtime: {target}')
    # Do not delete existing runtime files; copy missing or changed source files.
    for path in source.iterdir():
        if not path.is_file():
            continue
        dest = target / path.name
        if dest.exists() and path.samefile(dest):
            continue
        identical = dest.exists() and dest.stat().st_size == path.stat().st_size
        if identical:
            identical = (digest(dest) == digest(path) if path.suffix == '.safetensors'
                         else dest.read_bytes() == path.read_bytes())
        if not identical:
            partial = dest.with_name(dest.name + '.partial')
            shutil.copy2(path, partial)
            partial.replace(dest)
    check_model_directory(target)
    for filename in weights:
        assert (target / filename).stat().st_size == (source / filename).stat().st_size > 0
    fingerprint = model_fingerprint(target, weights)
    return target, dict(provenance, files_sha256=fingerprint)


def code_hash(directory=None):
    here = Path(directory) if directory is not None else HERE
    paths = [here / 'eval_core.py', here / 'eval_config.py', here / 'requirements-eval.txt']
    paths += sorted((here / 'vendor/instruction_following_eval').glob('*.py'))
    paths += [here / 'vendor/mmlu_domains.json', here / 'vendor/SOURCE.json']
    return {str(path.relative_to(here)): digest(path) for path in paths}


@lru_cache(maxsize=1)
def domain_map():
    return json.loads((HERE / 'vendor/mmlu_domains.json').read_text())['subjects']


def summarize(task, records, total):
    n = len(records)
    result = {'status': 'completed' if n == total else 'partial',
              'completed': n, 'total': total,
              'accuracy': sum(r['correct'] for r in records) / n if n else None}
    if not records:
        return result
    if task == 'ifeval':
        for mode in ('strict', 'loose'):
            result[mode + '_prompt_accuracy'] = sum(r[mode + '_prompt'] for r in records) / n
            instructions = [x for r in records for x in r[mode + '_instructions']]
            result[mode + '_instruction_accuracy'] = sum(instructions) / len(instructions)
    if task in CAPS:
        result['mean_response_tokens'] = sum(r['response_tokens'] for r in records) / n
        result['truncation_rate'] = sum(r['truncated'] for r in records) / n
    if task in ('gsm8k', 'math500'):
        result['extraction_failure_rate'] = sum(r['extraction_failed'] for r in records) / n
    for key in ('subject', 'level'):
        groups = defaultdict(list)
        for row in records:
            if row.get(key) is not None:
                groups[str(row[key])].append(row)
        if groups:
            result['by_' + key] = {
                name: {'count': len(rows), 'accuracy': sum(r['correct'] for r in rows) / len(rows)}
                for name, rows in sorted(groups.items())}
    if task == 'mmlu':
        others = [r for r in records if r['subject'] not in MATH_SUBJECTS]
        result['non_math'] = {'count': len(others),
            'accuracy': sum(r['correct'] for r in others) / len(others) if others else None}
        result['excluded_math_subjects'] = sorted(MATH_SUBJECTS)
        domains = domain_map()
        grouped = defaultdict(list)
        for record in records:
            grouped[domains[record['subject']]].append(record)
        result['by_domain'] = {
            name: {'count': len(rows), 'accuracy': sum(r['correct'] for r in rows) / len(rows)}
            for name, rows in sorted(grouped.items())}
    return result


def cpu_checks(task, rows, cfg=None):
    """Fail on unusable references or missing official checker resources before inference."""
    if task in ('gsm8k', 'math500'):
        for row in rows:
            response = row['answer'] if task == 'gsm8k' else r'\boxed{' + row['answer'] + '}'
            if not grade(task, row, response, cfg)['correct']:
                raise ValueError(f"Reference failed self-check: {row['id']}")
    if task == 'ifeval':
        for row in rows:
            grade(task, row, 'A short test sentence.', cfg)
    if task == 'mmlu':
        assert all(len(row['fewshot']) == 5 and len(row['choices']) == 4 for row in rows)


def progress_line(task, value, elapsed, processed):
    """Plain newline-delimited progress for terminals, redirected logs and notebooks."""
    done, total = value['completed'], value['total']
    fraction = done / total if total else 1.0
    width = 24
    filled = int(width * fraction)
    bar = '#' * filled + '-' * (width - filled)

    def duration(seconds):
        if seconds is None:
            return '--:--:--'
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f'{hours:02d}:{minutes:02d}:{seconds:02d}'

    remaining = None
    if done == total:
        remaining = 0
    elif processed:
        remaining = elapsed * (total - done) / processed
    accuracy = '--' if value['accuracy'] is None else f"{value['accuracy']:.4f}"
    return (f'{task} {done}/{total} accuracy={accuracy} [{bar}] {fraction:6.1%} '
            f'elapsed={duration(elapsed)} eta={duration(remaining)}')


def evaluate_task(task, rows, task_dir, signature, cfg, infer_batch):
    """Validate saved items before computing, and persist a whole batch before grading."""
    saved = {}
    for i, row in enumerate(rows):
        path = task_dir / 'records' / f'{i:06d}.json'
        if path.exists():
            record = json.loads(path.read_text())
            if (record.get('id') != row['id'] or record.get('config_sha256') != signature
                    or record.get('status') not in ('generated', 'completed')):
                raise ValueError(f'Resume record does not match the frozen run: {path}')
            saved[i] = record
    completed = {i: record for i, record in saved.items() if record['status'] == 'completed'}
    previously_saved = len(saved)
    progress_started = time.monotonic()

    def progress():
        value = summarize(task, list(completed.values()), len(rows))
        atomic_json(task_dir / 'progress.json', value)
        # Previously generated/graded records must not inflate the current run's rate.
        processed = max(0, len(completed) - previously_saved)
        print(progress_line(task, value, time.monotonic() - progress_started, processed), flush=True)

    def finish(i):
        record = saved[i]
        if task != 'mmlu':
            record.update(grade(task, rows[i], record['response'], cfg))
        record['status'] = 'completed'
        atomic_json(task_dir / 'records' / f'{i:06d}.json', record)
        completed[i] = record
        progress()

    if completed:
        print(f'RESUME {task} completed={len(completed)}/{len(rows)}', flush=True)
    progress()
    for i in sorted(saved):
        if saved[i]['status'] == 'generated':
            finish(i)
    pending = [i for i in range(len(rows)) if i not in saved]
    batch_size = cfg.batch_size(task)
    for start in range(0, len(pending), batch_size):
        indices = pending[start:start + batch_size]
        batch_rows = [rows[i] for i in indices]
        batch_id = uuid.uuid4().hex
        print(f'BATCH_START {task} questions={len(indices)} completed={len(completed)}/{len(rows)}', flush=True)
        started = time.monotonic()
        generated = infer_batch(task, batch_rows)
        elapsed = time.monotonic() - started
        if len(generated) != len(indices):
            raise ValueError('Inference batch result count does not match its question count.')
        # Persist every raw answer before the first grader call can fail.
        for i, answer in zip(indices, generated):
            row = rows[i]
            record = dict(answer, id=row['id'], source_index=row['source_index'],
                          subject=row.get('subject'), level=row.get('level'),
                          config_sha256=signature, status='generated',
                          batch_id=batch_id, batch_size=len(indices))
            saved[i] = record
            atomic_json(task_dir / 'records' / f'{i:06d}.json', record)
        seconds = generated[0].get('batch_generation_seconds', elapsed)
        tokens = sum(answer.get('response_tokens', 0) for answer in generated)
        rate = f' output_tokens_per_second={tokens / seconds:.2f}' if tokens and seconds > 0 else ''
        print(f'BATCH_GENERATED {task} questions={len(indices)} seconds={seconds:.3f}{rate}', flush=True)
        for i in indices:
            finish(i)
    return [completed[i] for i in range(len(rows))]


def load_inputs(cfg, tasks, *, full, limit, check_references=True):
    list(cfg.path('project_root').iterdir())
    data_dir = cfg.path('data_dir')
    manifest = json.loads((data_dir / 'manifest.json').read_text())
    inputs = {}
    for task in tasks:
        path = data_dir / f'{task}.jsonl'
        if digest(path) != manifest['datasets'][task]['sha256']:
            raise ValueError(f'Frozen data checksum failed: {path}')
        rows = read_rows(path)
        assert len(rows) == manifest['datasets'][task]['count']
        assert len({r['id'] for r in rows}) == len(rows)
        # Check all references, including when the requested inference run is small.
        if check_references:
            cpu_checks(task, rows, cfg)
        inputs[task] = rows if full else rows[:limit]
    return manifest, inputs


def validate_model_source(cfg, model):
    """Preflight every checkpoint without importing Torch or allocating a GPU."""
    folder, repo, revision = cfg.models[model]
    source = cfg.path('model_dir') / folder
    check_model_directory(source)
    model_provenance(source, repo, revision)


def sequence_command(cfg, suite, *, models=None, model=None, full=False, limit=None, directory=None):
    """Build an explicit child/replay command; children never receive --models."""
    here = Path(directory) if directory is not None else HERE
    command = [sys.executable, '-u', str(here / f'eval_vanilla_{suite}.py'),
               '--config', str(cfg.source), '--root', str(cfg.path('project_root')),
               '--runtime-root', str(cfg.path('runtime_root'))]
    command += ['--models', *models] if models is not None else ['--model', model]
    command += ['--full'] if full else ['--limit', str(limit)]
    if cfg.run['run_name']:
        command += ['--run-name', cfg.run['run_name']]
    for task in cfg.suites[suite]:
        command += ['--batch-size', f'{task}={cfg.batch_size(task)}']
    return command


def verify_sequence_output(cfg, model, run_name, tasks, manifest, inputs, source_hashes, full):
    """An exit code of zero alone is insufficient: verify each completed task."""
    expected = cfg.updated(run={'model': model, 'run_name': run_name})
    folder, repo, revision = cfg.models[model]
    source = cfg.path('model_dir') / folder
    current = model_provenance(source, repo, revision)
    if current.get('source_type') == 'local':
        current['files_sha256'] = model_fingerprint(source, check_model_directory(source))
    for task in tasks:
        directory = cfg.path('results_dir') / run_name / task
        frozen = json.loads((directory / 'config.json').read_text())
        if (frozen.get('shared_configuration') != expected.effective()
                or frozen.get('task') != task or frozen.get('full') != full
                or frozen.get('question_ids') != [row['id'] for row in inputs[task]]
                or frozen.get('data') != manifest['datasets'][task]
                or frozen.get('code_sha256') != source_hashes
                or frozen.get('model', {}).get('repo_id') != repo
                or frozen.get('model', {}).get('revision') != revision):
            raise ValueError(f'Sequence child configuration does not match: {directory}')
        if current.get('source_type') == 'local' and frozen.get('model') != current:
            raise ValueError(f'Local model files differ from the completed sequence: {directory}')
        signature = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
        records = []
        for i, row in enumerate(inputs[task]):
            record = json.loads((directory / 'records' / f'{i:06d}.json').read_text())
            if (record.get('status') != 'completed' or record.get('id') != row['id']
                    or record.get('config_sha256') != signature):
                raise ValueError(f'Incomplete or mismatched sequence child record: {directory}, item {i}')
            records.append(record)
        summary = json.loads((directory / 'summary.json').read_text())
        if summary.get('status') != 'completed' or summary != summarize(task, records, len(inputs[task])):
            raise ValueError(f'Incomplete or inconsistent sequence child summary: {directory}')


def run_model_sequence(cfg, suite, models, *, full, limit, previous_runtime_gone=False):
    """Keep the coordinator on CPU and wait for each model process to exit."""
    import fcntl
    from background_eval_cell import _bg_snapshot, _bg_owner, _bg_pid_identity, _bg_live

    models = cfg.validate_models(models)
    runs, state_path = cfg.sequence_layout(suite, models, full=full, limit=limit)
    # Check all model files first: a missing later model must not consume GPU time.
    for model in models:
        validate_model_source(cfg, model)
    manifest, inputs = load_inputs(cfg, cfg.suites[suite], full=full, limit=limit, check_references=False)
    lock_path = cfg.path('background_dir') / f'gpu{cfg.inference["gpu_id"]}.sequence.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('A model sequence or its surviving child is already active on this runtime.') from None
        old = json.loads(state_path.read_text()) if state_path.exists() else None
        if old:
            live = _bg_live(old)
            if live:
                raise RuntimeError('The previous model sequence or its child is still running.')
            if live is None and old['status'] in ('starting', 'running') and not previous_runtime_gone:
                raise RuntimeError('Previous sequence runtime may still be running; confirm it stopped before '
                                   'using --previous-runtime-gone.')
        # Reuse the durable source/TOML snapshot mechanism for foreground queues too.
        replay, snapshot = _bg_snapshot(sequence_command(cfg, suite, models=models, full=full, limit=limit),
                                        cfg.path('project_root'))
        frozen_cfg = load_config(Path(snapshot) / 'eval_config.toml', root=cfg.path('project_root'),
                                 runtime_root=cfg.path('runtime_root')).updated(
                                     run=cfg.run, batch_sizes=cfg.inference['batch_size'])
        hashes = code_hash(snapshot)
        packages = {}
        for package in ('torch', 'transformers', 'math-verify', 'latex2sympy2-extended',
                        'nltk', 'langdetect', 'immutabledict', 'absl-py'):
            try:
                packages[package] = version(package)
            except PackageNotFoundError:
                packages[package] = None
        spec = {'schema_version': 1, 'models': models, 'suite': suite, 'full': full, 'limit': limit,
                'run_names': runs, 'configuration': frozen_cfg.effective(), 'code_sha256': hashes,
                'packages': packages, 'data': {task: manifest['datasets'][task] for task in inputs},
                'question_ids': {task: [r['id'] for r in rows] for task, rows in inputs.items()}}
        if old and old['spec'] != spec:
            raise ValueError('Sequence configuration differs; use a new --run-name or resume its saved snapshot.')
        state = {'spec': spec, 'status': 'running', 'owner': _bg_owner(), 'pid': os.getpid(),
                 'pid_identity': _bg_pid_identity(os.getpid()), 'eval_pid': None,
                 'eval_pid_identity': None, 'resume_command': replay, 'source_snapshot': snapshot,
                 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                 'models': [], 'attempt': uuid.uuid4().hex, 'returncode': None}
        for model in models:
            attempts = [] if not old else next(item['attempts'] for item in old['models'] if item['model'] == model)
            state['models'].append({'model': model, 'run_name': runs[model], 'status': 'pending',
                                    'log_path': str(cfg.path('logs_dir') / f'{runs[model]}.log'),
                                    'attempts': attempts})
        atomic_json(state_path, state)
        print('SEQUENCE_STATUS:', state_path, flush=True)
        process = None
        previous_handler = signal.getsignal(signal.SIGTERM)

        def interrupted(signum, frame):
            raise KeyboardInterrupt(f'Model sequence received signal {signum}')

        signal.signal(signal.SIGTERM, interrupted)
        try:
            for item in state['models']:
                process = None
                child_cfg = frozen_cfg.updated(run={'model': item['model'], 'run_name': item['run_name']})
                command = sequence_command(child_cfg, suite, model=item['model'], full=full,
                                           limit=limit, directory=snapshot)
                attempt = {'command': command, 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
                item['attempts'].append(attempt)
                item['status'] = 'running'
                atomic_json(state_path, state)
                print(f'SEQUENCE_MODEL_START {item["model"]} log={item["log_path"]}', flush=True)
                # Children write directly to a durable log. Inherit the lifetime
                # lock so an orphaned child prevents a second queue on this GPU.
                with Path(item['log_path']).open('ab', buffering=0) as output:
                    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output,
                                               stderr=subprocess.STDOUT, close_fds=True,
                                               pass_fds=(lock.fileno(),),
                                               env={**os.environ, 'PYTHONUNBUFFERED': '1'})
                    attempt['pid'] = process.pid
                    state.update(eval_pid=process.pid, eval_pid_identity=_bg_pid_identity(process.pid))
                    atomic_json(state_path, state)
                    returncode = process.wait()  # Reap the process before loading the next model.
                attempt['returncode'] = returncode
                attempt['ended_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
                state.update(eval_pid=None, eval_pid_identity=None)
                if returncode:
                    item['status'] = state['status'] = 'failed'
                    state['returncode'] = returncode
                    atomic_json(state_path, state)
                    raise subprocess.CalledProcessError(returncode, command)
                verify_sequence_output(frozen_cfg, item['model'], item['run_name'], cfg.suites[suite],
                                       manifest, inputs, hashes, full)
                item['status'] = 'completed'
                atomic_json(state_path, state)
                print(f'SEQUENCE_MODEL_COMPLETE {item["model"]} process_exited=True', flush=True)
            state.update(status='completed', returncode=0)
            print('SEQUENCE_COMPLETE:', state_path, flush=True)
        except BaseException as error:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            state['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
            state['error'] = repr(error)
            if state.get('returncode') is None:
                state['returncode'] = 130 if isinstance(error, KeyboardInterrupt) else 1
            for item in state['models']:
                if item['status'] == 'running':
                    item['status'] = state['status']
                    item['attempts'][-1]['returncode'] = process.returncode if process is not None else None
            state.update(eval_pid=None, eval_pid_identity=None)
            raise
        finally:
            signal.signal(signal.SIGTERM, previous_handler)
            # The coordinator may be a long-lived notebook process; its continued
            # existence does not mean the finished sequence is still active.
            state['pid_identity'] = None
            state['ended_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            atomic_json(state_path, state)
    return state_path


def main(tasks):
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument('--config', type=Path)
    bootstrap.add_argument('--resume-sequence', type=Path)
    bootstrap.add_argument('--previous-runtime-gone', action='store_true')
    known, remaining = bootstrap.parse_known_args()
    if known.resume_sequence is not None and not any(arg in ('-h', '--help') for arg in remaining):
        if known.config is not None or remaining:
            bootstrap.error('--resume-sequence replays the original command; only --previous-runtime-gone may accompany it.')
        state = json.loads(known.resume_sequence.read_text())
        command = [sys.executable, *state['resume_command'][1:]]
        if known.previous_runtime_gone:
            command.append('--previous-runtime-gone')
        os.execv(sys.executable, command)
        return
    cfg = load_config(known.config)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='Shared eval_config.toml; defaults to beside this script.')
    parser.add_argument('--root', type=Path, help='Override paths.project_root.')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--model', choices=tuple(cfg.models))
    selection.add_argument('--models', nargs='+', choices=tuple(cfg.models),
                           help='Evaluate these models sequentially in separate processes.')
    selection.add_argument('--resume-sequence', type=Path, help='Replay a saved sequence using its source/config snapshot.')
    parser.add_argument('--previous-runtime-gone', action='store_true',
                        help='Confirm an old sequence runtime stopped before resuming on a different runtime.')
    parser.add_argument('--runtime-root', type=Path, help='Override all runtime paths, including caches and NLTK.')
    parser.add_argument('--run-name')
    parser.add_argument('--batch-size', action='append', default=[], metavar='TASK=N',
                        help='Override a dataset batch size; repeat for different datasets.')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--limit', type=int, help='Override run.smoke_limit.')
    group.add_argument('--full', action='store_true', help='Evaluate every frozen question.')
    parser.add_argument('--check-only', action='store_true', help='CPU data/scorer checks only.')
    args = parser.parse_args()
    cfg = load_config(args.config, root=args.root, runtime_root=args.runtime_root)
    try:
        cfg = cfg.updated(batch_sizes=parse_batch_overrides(args.batch_size))
    except ValueError as error:
        parser.error(str(error))
    args.root, args.runtime_root = cfg.path('project_root'), cfg.path('runtime_root')
    args.model = args.model or cfg.run['model']
    args.limit = args.limit if args.limit is not None else cfg.run['smoke_limit']
    args.run_name = args.run_name or cfg.run['run_name']
    if args.limit <= 0:
        parser.error('--limit must be positive; use --full for all questions.')
    cfg = cfg.updated(run={'model': args.model, 'smoke_limit': args.limit,
                           'run_name': args.run_name or ''})
    suite = tasks if isinstance(tasks, str) else None
    tasks = tuple(cfg.suites[suite]) if suite is not None else tuple(tasks)
    if args.models:
        if suite not in ('math', 'general'):
            parser.error('--models requires the math or general entrypoint.')
        try:
            cfg.validate_models(args.models)
            cfg.sequence_layout(suite, args.models, full=args.full, limit=args.limit)
        except ValueError as error:
            parser.error(str(error))
        if not args.check_only:
            try:
                return run_model_sequence(cfg, suite, args.models, full=args.full, limit=args.limit,
                                          previous_runtime_gone=args.previous_runtime_gone)
            except subprocess.CalledProcessError as error:
                raise SystemExit(error.returncode if error.returncode > 0 else 128 - error.returncode) from error
    manifest, inputs = load_inputs(cfg, tasks, full=args.full, limit=args.limit)
    if args.check_only:
        print('CPU data and scorer checks passed:', {task: len(rows) for task, rows in inputs.items()})
        return

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Connect to a GPU runtime before starting inference.')
    model_dir, model_source = stage_model(args.root, args.model, args.runtime_root, cfg)
    packages = {}
    for package in ('torch', 'transformers', 'math-verify', 'latex2sympy2-extended',
                    'nltk', 'langdetect', 'immutabledict', 'absl-py'):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    run_name = cfg.resolve_run_name(args.model, suite or '', full=args.full, limit=args.limit)
    output = cfg.path('results_dir') / run_name
    engine = None

    def infer_batch(task, batch_rows):
        nonlocal engine
        if engine is None:
            engine = Engine(model_dir, cfg)
        return engine.infer_batch(task, batch_rows)

    for task, rows in inputs.items():
        task_dir = output / task
        config = {
            'protocol_version': 2 if task == 'mmlu' else 1,
            'task': task, 'model': model_source,
            'dtype': 'float32', 'tf32': False, 'autocast': False,
            'attention': cfg.inference['attention'], 'batch_size': cfg.batch_size(task),
            'batch_size_unit': 'questions',
            'candidate_sequences_per_question': 4 if task == 'mmlu' else None,
            'enable_thinking': None if task == 'mmlu' else cfg.inference['enable_thinking'],
            'do_sample': cfg.inference['do_sample'], 'seed': cfg.inference['seed'],
            'max_new_tokens': cfg.inference['max_new_tokens'].get(task), 'mmlu_suffixes': [' A', ' B', ' C', ' D'],
            'mmlu_scoring': 'sum continuation log-prob; no length normalization',
            'math_subjects': sorted(MATH_SUBJECTS),
            'prompt_template': GSM_INSTRUCTION if task == 'gsm8k' else
                               MATH_INSTRUCTION if task == 'math500' else
                               'original prompt' if task == 'ifeval' else
                               '5-shot subject MCQ raw completion ending with Answer:',
            'data': manifest['datasets'][task], 'question_ids': [r['id'] for r in rows],
            'packages': packages, 'cuda_version': torch.version.cuda,
            'gpu_type': torch.cuda.get_device_name(cfg.inference['gpu_id']), 'code_sha256': code_hash(),
            'shared_configuration': cfg.effective(), 'full': args.full,
        }
        if task == 'mmlu':
            config['mmlu_prompt_format'] = 'raw_completion_5shot'
        freeze(task_dir / 'config.json', config)
        signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        atomic_json(task_dir / 'runtime.json', {'hostname': socket.gethostname(),
                    'pid': os.getpid(), 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
        records = evaluate_task(task, rows, task_dir, signature, cfg, infer_batch)
        summary = summarize(task, records, len(rows))
        atomic_json(task_dir / 'summary.json', summary)
        print('TASK_COMPLETE', task, json.dumps(summary), flush=True)
    print('RESULTS:', output, flush=True)
