"""MR-Ben first-failure scoring at DeltaBench's existing section boundaries.

Keep the upstream parser, labels, metrics and JSONL/CSV schema. Only question
and section text reach the scorer; annotations are used by evaluation.py later.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import importlib.util
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys


@lru_cache(maxsize=1)
def mrben_scoring():
    """Load the shared, dependency-light adapters without importing script.utils."""
    path = Path(__file__).resolve().parents[1] / 'Mr-Ben' / 'script' / 'discriminative.py'
    if not path.is_file():
        raise FileNotFoundError(f'MR-Ben scoring adapters are required: {path}')
    name = '_deltabench_mrben_discriminative'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def add_arguments(parser):
    parser.add_argument('--eval_backend', choices=['critic', 'prm', 'transformer', 'transformer_multi_signal', 'rlhflow'], default='critic')
    parser.add_argument('--transformer_signal', choices=['logit', 'prob', 'gprob', 'entropy'], default='prob',
                        help='Multi-signal feature; prob/gprob both mean geometric probability')
    parser.add_argument('--transformer_useless_token_percent', type=float, default=0.,
                        help='Multi-signal global attention pruning percentage')
    parser.add_argument('--forward_temperature', type=float, default=1.)
    parser.add_argument('--forward_top_p', type=float, default=1.)
    parser.add_argument('--forward_top_k', type=int, default=0)
    parser.add_argument('--samples_per_subset', type=int, default=0,
                        help='Random samples per task_l1 subset, capped at subset size; 0=all')
    parser.add_argument('--sample_seed', type=int, default=42)
    parser.add_argument('--step_threshold', type=float, default=0.5,
                        help='First section with score <= threshold fails (PRM/Transformer)')
    parser.add_argument('--eval_model_name', default=None, help='Local PRM weights or RLHFlow API model; defaults to call_modelname')
    parser.add_argument('--prm_name', default='qwen2.5-math-prm-7b')
    parser.add_argument('--prm_positive_token', default=None)
    parser.add_argument('--scoring_device', default='auto', help='PRM/confidence LM device; PRM also accepts GPU groups: 0,1;2,3')
    parser.add_argument('--dtype', choices=['auto', 'float32', 'float16', 'bfloat16'], default='auto')
    parser.add_argument('--trust_remote_code', action='store_true')
    parser.add_argument('--max_scoring_length', type=int, default=16384)
    parser.add_argument('--checkpoint_path', default=None)
    parser.add_argument('--confidence_model_path', default=None)
    parser.add_argument('--training_metrics_json', default=None)
    parser.add_argument('--transformer_type', choices=['auto', 'causal', 'bidirectional'], default='auto')
    parser.add_argument('--fold_index', type=int, default=None)
    parser.add_argument('--value_device', default='auto')
    parser.add_argument('--enable_thinking', choices=['true', 'false'], default=None)
    parser.add_argument('--confidence_chunk_size', type=int, default=256)
    parser.add_argument('--legacy_script_path', default=None)
    parser.add_argument('--eval_base_url', default=None)
    parser.add_argument('--eval_api_key', default='placeholder')
    parser.add_argument('--overwrite', action='store_true', help='Ignore cached local scores')


def validate_args(args):
    if args.samples_per_subset < 0:
        raise ValueError('samples_per_subset must be nonnegative (0=all)')
    if not args.call_modelname or not args.dataset:
        raise ValueError('--call_modelname and --dataset are required')
    if args.eval_backend == 'critic':
        return
    # Keep the exact original filename pattern; weights have their own argument.
    if any(char in args.call_modelname for char in '/\\:') or args.call_modelname in ('.', '..'):
        raise ValueError('Use a filename-safe --call_modelname alias and put weights in --eval_model_name')
    args.eval_model_name = args.eval_model_name or args.call_modelname
    if not math.isfinite(args.step_threshold):
        raise ValueError('step_threshold must be finite')
    if args.max_scoring_length < 1 or args.confidence_chunk_size < 1:
        raise ValueError('Scoring length and chunk size must be positive')
    if args.eval_backend in ('transformer', 'transformer_multi_signal') and not (args.checkpoint_path and args.confidence_model_path):
        raise ValueError('transformer requires --checkpoint_path and --confidence_model_path')
    if args.eval_backend == 'transformer_multi_signal':
        if not 0 <= args.transformer_useless_token_percent <= 100:
            raise ValueError('transformer_useless_token_percent must be in [0, 100]')
        if not math.isfinite(args.forward_temperature) or args.forward_temperature <= 0:
            raise ValueError('forward_temperature must be positive and finite')
        if not 0 < args.forward_top_p <= 1 or args.forward_top_k < 0:
            raise ValueError('forward_top_p must be in (0, 1] and forward_top_k nonnegative')
    if args.eval_backend == 'rlhflow' and not args.eval_base_url:
        raise ValueError('rlhflow requires --eval_base_url')
    shared = mrben_scoring()
    if shared.scoring_gpu_groups(args.scoring_device) and args.eval_backend != 'prm':
        raise ValueError('Grouped scoring_device is only supported with --eval_backend prm')


def sample_subsets(rows, count, seed):
    """Independent task_l1 sampling without replacement, retaining source order."""
    if count < 0:
        raise ValueError('samples_per_subset must be nonnegative (0=all)')
    if not count:
        return rows
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row['task_l1']].append(index)
    chosen = set()
    for subset, indices in groups.items():
        chosen.update(random.Random(f'{seed}:{subset}').sample(indices, min(count, len(indices))))
    return [row for index, row in enumerate(rows) if index in chosen]


def section_inputs(row):
    """Use the same numbered text shown to the critic, never annotation fields.

    Embedded blank lines/code remain inside their original section. Section
    numbers come from input headers, not error labels or original step numbers.
    """
    text = row.get('sections_content', row.get('section_content'))
    if not isinstance(text, str):
        raise ValueError('Missing section text')
    matches = list(re.finditer(r'^section\s*(\d+):[ \t]?', text, re.M | re.I))
    if not matches or text[:matches[0].start()].strip():
        raise ValueError('Expected numbered section headers')
    labels = [int(match.group(1)) for match in matches]
    if labels != sorted(set(labels)) or labels[0] < 1:
        raise ValueError('Section numbers must be positive and strictly increasing')
    sections = [text[match.end():matches[i + 1].start() if i + 1 < len(matches) else len(text)].rstrip('\r\n')
                for i, match in enumerate(matches)]
    if any(not text.strip() for text in sections):
        raise ValueError('Empty section; refusing to shift section numbers')
    return sections, labels


def critic_from_scores(sections, labels, scores, args, signature):
    """Serialize one first failure to the upstream critic response protocol."""
    scores = [float(value) for value in scores]
    if args.eval_backend == 'rlhflow':
        # Exact API backend may stop on its first '-' judgment.
        if not 0 < len(scores) <= len(sections) or any(value not in (0., 1.) for value in scores):
            raise ValueError('Invalid RLHFlow section scores')
        if len(scores) < len(sections) and scores[-1] != 0.:
            raise ValueError('RLHFlow returned an incomplete prefix without a failure')
        threshold = 0.5
    else:
        if len(scores) != len(sections):
            raise ValueError(f'Expected {len(sections)} section scores, received {len(scores)}; refusing truncation')
        threshold = args.step_threshold
    index = mrben_scoring().first_error(scores, threshold)
    raw = ('DeltaBench discriminative; signature=' + signature + '; section_scores='
           + json.dumps(scores, allow_nan=False) + '\n')
    if index < 0:
        return raw + 'Conclusion: no error'
    return (raw + f'Conclusion: yes\nError Section Number: {labels[index]}\n'
            'Explanation: Not provided (discriminative model).')


def sample_key(row):
    return (row.get('id'), row['question'], row.get('sections_content', row.get('section_content')))


def run_signature(args):
    original = mrben_scoring().run_signature(args)
    if args.eval_backend != 'transformer_multi_signal':
        return original
    config = {key: getattr(args, key) for key in (
        'transformer_signal', 'transformer_useless_token_percent',
        'forward_temperature', 'forward_top_p', 'forward_top_k')}
    config['transformer_signal'] = 'prob' if args.transformer_signal == 'gprob' else args.transformer_signal
    return hashlib.sha256((original + json.dumps(config, sort_keys=True)).encode()).hexdigest()


def create_scorer(args):
    if args.eval_backend == 'transformer_multi_signal':
        if __package__:
            from .multi_signal import MultiSignalTransformerScorer
        else:
            from multi_signal import MultiSignalTransformerScorer
        return MultiSignalTransformerScorer(args)
    return mrben_scoring().create_scorer(args)


def evaluate_local(args, origin_file, new_file, process_line):
    """One persistent scorer, bounded DP windows, original output writer/parser."""
    from tqdm import tqdm
    shared = mrben_scoring()
    signature = run_signature(args)
    marker = f'DeltaBench discriminative; signature={signature};'
    with open(origin_file, encoding='utf-8') as handle:
        rows = sample_subsets([json.loads(line) for line in handle if line.strip()],
                              args.samples_per_subset, args.sample_seed)
    if not rows:
        raise ValueError('No samples selected')
    cached = {}
    if not args.overwrite and Path(new_file).is_file():
        with open(new_file, encoding='utf-8') as handle:
            for line in handle:
                row = json.loads(line)
                cached[sample_key(row)] = row
    # Validate before truncating the previous output or loading expensive models.
    for row in rows:
        section_inputs(row)
        old = cached.get(sample_key(row))
        if old and old.get('critic') and not old['critic'].startswith(marker):
            raise ValueError('Cached scoring configuration differs; use another --call_modelname or --overwrite')
    cached = {key: row for key, row in cached.items()
              if row.get('parsing_success') and row.get('critic', '').startswith(marker)}

    scorer = None
    try:
        if any(not cached.get(sample_key(row), {}).get('parsing_success') for row in rows):
            scorer = create_scorer(args)
        width = getattr(scorer, 'parallel_width', 1)
        args.new_file = new_file
        with open(new_file, 'w', encoding='utf-8'):
            pass
        with tqdm(total=len(rows), desc='Scoring sections') as progress:
            for start in range(0, len(rows), width):
                window = rows[start:start + width]
                pending = [row for row in window if not cached.get(sample_key(row), {}).get('parsing_success')]
                requests = [(row['question'], section_inputs(row)[0]) for row in pending]
                if not requests:
                    values = []
                elif hasattr(scorer, 'score_many'):
                    values = scorer.score_many(requests)
                else:
                    values = [scorer.score(question, sections) for question, sections in requests]
                if len(values) != len(pending):
                    raise ValueError('Scorer returned an incorrect number of sample results')
                predictions = {sample_key(row): scores for row, scores in zip(pending, values)}
                for row in window:
                    old = cached.get(sample_key(row), {})
                    if old.get('parsing_success'):
                        row['critic'] = old['critic']
                    else:
                        sections, labels = section_inputs(row)
                        row['critic'] = critic_from_scores(sections, labels, predictions[sample_key(row)], args, signature)
                    # Recompute metrics against the current labels even on cache hits.
                    if not process_line((row, args)):
                        raise RuntimeError(f"Failed to parse sample {row.get('id')}; see {new_file}")
                    progress.update(1)
    finally:
        if scorer is not None and hasattr(scorer, 'close'):
            scorer.close()
