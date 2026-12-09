"""ProcessBench-style first-error detection, using MR-Ben's result schema.

Only model inputs (question, options, solution) are passed to the scorers.
Ground-truth annotations must never be used to infer predictions.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace


def workspace_imports():
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)


def flatten_subject(data):
    return list(data) if isinstance(data, list) else [row for rows in data.values() for row in rows]


def sample_subject(data, count, seed):
    """Sample question-solution pairs without replacement; keep source ordering."""
    if count < 0:
        raise ValueError('samples_per_subset must be nonnegative (0 means all)')
    rows = flatten_subject(data)
    if not count or count >= len(rows):
        return data
    chosen = set(random.Random(seed).sample(range(len(rows)), count))
    if isinstance(data, list):
        return [row for i, row in enumerate(rows) if i in chosen]
    result, index = {}, 0
    for key, values in data.items():
        selected = []
        for row in values:
            if index in chosen:
                selected.append(row)
            index += 1
        if selected:
            result[key] = selected
    return result


def sample_key(row):
    fields = ('Question_UUID', 'Sampled_Model', 'Question', 'Options', 'Model_Solution_Steps')
    return json.dumps([row.get(key) for key in fields], ensure_ascii=False, sort_keys=True)


def solution_steps(row):
    source = row['Model_Solution_Steps']
    coding = row['Subject'] == 'coding'
    if coding:
        text = source if isinstance(source, str) else '\n'.join(source)
        # Skip empty lines for inference but retain original one-based line numbers.
        pairs = [(line, str(i + 1)) for i, line in enumerate(text.splitlines()) if line.strip()]
    else:
        if isinstance(source, str):
            source = re.split(r'\n(?=\s*Step\s+\d+\s*:)', source, flags=re.I)
        pairs = []
        for i, step in enumerate(source):
            if not isinstance(step, str):
                raise ValueError('Non-text solution step')
            if not step.strip():
                continue  # Dataset includes blank separators; never renumber Step n.
            match = re.match(r'\s*Step\s+(\d+)\s*:', step, re.I)
            pairs.append((step, match.group(1) if match else str(i + 1)))
    if not pairs:
        raise ValueError('Solution has no nonempty steps')
    return [p[0] for p in pairs], [p[1] for p in pairs]


def question_text(row):
    question = str(row['Question'])
    if row.get('Options'):
        question += '\n\n' + str(row['Options'])
    return question


def first_error(scores, threshold):
    """Scores above threshold are correct. Return earliest failure, never argmin."""
    if not math.isfinite(threshold):
        raise ValueError('step_threshold must be finite')
    if not scores or any(not math.isfinite(float(score)) for score in scores):
        raise ValueError('Missing or non-finite step scores')
    return next((i for i, score in enumerate(scores) if score <= threshold), -1)


def run_signature(args):
    keys = ('eval_backend', 'eval_model_name', 'prm_name', 'step_threshold',
            'checkpoint_path', 'confidence_model_path', 'training_metrics_json',
            'transformer_type', 'fold_index', 'enable_thinking', 'legacy_script_path',
            'dtype', 'max_scoring_length', 'confidence_chunk_size', 'prm_positive_token')
    config = {key: getattr(args, key, None) for key in keys}
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def evaluation_result(model_name, steps, labels, scores, threshold, signature):
    if len(scores) != len(steps):
        raise ValueError(f'Expected {len(steps)} step scores, received {len(scores)}; refusing truncation')
    index = first_error(scores, threshold)
    correctness = 'correct' if index < 0 else 'incorrect'
    location = 'N/A' if index < 0 else labels[index]
    reason = 'N/A' if index < 0 else 'Not provided (discriminative model).'
    raw = ('Solution Analysis: Discriminative scoring; signature=' + signature
           + '; step_scores=' + json.dumps([float(score) for score in scores])
           + '\nSolution Correctness: ' + correctness
           + '\nFirst Error Step: ' + location + '\nError Reason: ' + reason)
    return dict(evaluated_model=model_name, evaluation_raw_response=raw,
                solution_correctness=correctness, first_error_step=location, error_reason=reason)


def mark_reason_unavailable(results):
    """Keep original schema and weights; a classifier cannot earn explanation credit."""
    for rows in results.values():
        for row in rows:
            row['Need_Error_Reason_Review'] = False
            row['Error_Reason_Correctness_Analysis'] = dict(
                scoring_model='N/A', scoring_raw_response='Error reason not provided by discriminative model.',
                annotation_analysis='N/A', error_reason_analysis='Not provided',
                error_reason_correctness='Wrong')
    return results


class RLHFlowAPIScorer:
    """Same greedy one-token +/- protocol and early return as ProcessBench."""
    def __init__(self, client, model):
        self.client, self.model = client, model

    def score(self, question, steps):
        messages, scores = [], []
        for i, step in enumerate(steps):
            messages.append(dict(role='user', content=question + '\n\n' + step if i == 0 else step))
            completion = self.client.chat.completions.create(
                model=self.model, messages=messages, n=1, temperature=0., max_tokens=1)
            positive = completion.choices[0].message.content.strip().lower().startswith('+')
            scores.append(1. if positive else 0.)
            if not positive:
                # Not evaluated after the first failure; suffix cannot affect first_error.
                return scores  # An actually evaluated prefix, not invented suffix scores.
            messages.append(dict(role='assistant', content='+'))
        return scores


class RegistryPRMScorer:
    """Reuse all six transformer_bon PRM protocols, with exact benchmark boundaries."""
    def __init__(self, args):
        workspace_imports()
        from scripts.transformer_bon.prms import get_prm_backend
        self.backend = get_prm_backend(args.prm_name)
        self.scorer = self.backend.create_scorer(
            model_path=args.eval_model_name, device=args.scoring_device, dtype=args.dtype,
            trust_remote_code=args.trust_remote_code, max_length=args.max_scoring_length,
            positive_token=args.prm_positive_token)

    def build_input(self, question, steps):
        separator = '\n<MR_BEN_STEP_BOUNDARY>\n'
        if any(separator in step for step in steps):
            raise ValueError('Reserved step separator occurs in solution')
        value = self.backend.build_input(problem=question, prefix=separator.join(steps),
                                         separator=separator, phase_ends=list(range(1, len(steps) + 1)))
        # Restore indentation stripped by the general-purpose backend builders.
        for key in ('solution_steps', 'steps'):
            if key in value:
                value[key] = list(steps)
        if self.backend.name == 'qwen2.5-math-prm-7b':
            value['assistant'] = '<extra_0>'.join(steps) + '<extra_0>'
        elif self.backend.name == 'math-shepherd-mistral-7b-prm':
            from scripts.transformer_bon.prms.math_shepherd import STEP_TAG
            value['assistant'] = f' {STEP_TAG}\n\n'.join(steps) + f' {STEP_TAG}'
        return value

    def score(self, question, steps):
        scores = self.scorer.score_batch([self.build_input(question, steps)])[0]
        if not isinstance(scores, (list, tuple)):
            raise ValueError('PRM must return a score for each step, not one sequence score')
        return scores


def scoring_gpu_groups(device):
    """Extend scoring_device with the workspace's DP/TP syntax; old values stay valid."""
    if not any(mark in device for mark in (',', ';')) and not device.isdigit():
        return ()
    # A bare integer is a one-GPU worker; commas group model shards, semicolons replicas.
    groups = [part.split(',') for part in device.split(';')]
    groups = [[item.strip() for item in group] for group in groups]
    if any(not item.isdigit() for group in groups for item in group):
        raise ValueError('scoring_device must be auto, cpu, cuda:N, or GPU groups such as 0,1;2,3')
    ids = [item for group in groups for item in group]
    if len(ids) != len(set(ids)) or len({len(group) for group in groups}) != 1:
        raise ValueError('GPU groups must be disjoint and have the same number of GPUs')
    return tuple(','.join(group) for group in groups)


def resolve_visible_gpu_groups(groups, visible):
    """Group indices refer to the parent's CUDA_VISIBLE_DEVICES, as cuda:N does."""
    if visible is None:
        return groups
    devices = [item.strip() for item in visible.split(',')]
    if not devices or any(not item or item == '-1' for item in devices):
        raise ValueError('CUDA_VISIBLE_DEVICES exposes no usable GPUs')
    try:
        return tuple(','.join(devices[int(i)] for i in group.split(',')) for group in groups)
    except IndexError as exc:
        raise ValueError('scoring_device group index is outside CUDA_VISIBLE_DEVICES') from exc


class ParallelRegistryPRMScorer(RegistryPRMScorer):
    """Persistent workspace DP workers, each with its existing multi-GPU device map."""
    def __init__(self, args):
        import os
        workspace_imports()
        from scripts.transformer_bon.prms import get_prm_backend
        from scripts.transformer_bon.prm import _PRMDPWorkerPool
        groups = scoring_gpu_groups(args.scoring_device)
        resolved = resolve_visible_gpu_groups(groups, os.environ.get('CUDA_VISIBLE_DEVICES'))
        self.backend = get_prm_backend(args.prm_name)
        self.parallel_width = len(groups)
        config = SimpleNamespace(prm_gpus=';'.join(resolved),
            prm_tensor_parallel_size=len(groups[0].split(',')),
            prm_model_path=args.eval_model_name, prm_name=args.prm_name,
            prm_device='auto', prm_dtype=args.dtype, prm_max_length=args.max_scoring_length,
            prm_positive_token=args.prm_positive_token, prm_system_prompt=None,
            prm_trust_remote_code=args.trust_remote_code)
        # Batch size 1 preserves the original per-solution forward shape.
        self.pool = _PRMDPWorkerPool(config, batch_size=1)

    def score_many(self, requests):
        inputs = [self.build_input(question, steps) for question, steps in requests]
        result = self.pool.score([(i, -1, value) for i, value in enumerate(inputs)])
        return [[result[(i, j)] for j in range(len(steps))]
                for i, (_, steps) in enumerate(requests)]

    def score(self, question, steps):
        return self.score_many([(question, steps)])[0]

    def close(self):
        self.pool.close()


def iter_row_scores(scorer, rows, signature):
    """Bounded DP windows; return in source order and never dispatch cached rows."""
    width = getattr(scorer, 'parallel_width', 1)
    for start in range(0, len(rows), width):
        window = rows[start:start + width]
        pending = [(i, row) for i, row in enumerate(window)
                   if f'signature={signature};' not in row.get('Evaluation_Result', {}).get('evaluation_raw_response', '')]
        requests = [(question_text(row), solution_steps(row)[0]) for _, row in pending]
        if not requests:
            values = []
        elif hasattr(scorer, 'score_many'):
            values = scorer.score_many(requests)
        else:
            values = [scorer.score(question, steps) for question, steps in requests]
        if len(values) != len(pending):
            raise ValueError('PRM returned an incorrect number of solution results')
        scores_by_index = dict(zip((i for i, _ in pending), values))
        for i, row in enumerate(window):
            yield row, scores_by_index.get(i)


def step_records_from_tokens(steps, offsets, logprobs):
    """Original BoN max-character-overlap assignment, preserving MR-Ben steps."""
    if len(offsets) != len(logprobs) or any(not math.isfinite(p) for p in logprobs):
        raise ValueError('Missing or non-finite confidence token logprobs')
    spans, cursor = [], 0
    for step in steps:
        spans.append((cursor, cursor + len(step)))
        cursor += len(step) + 2  # steps are serialized with two newlines
    assigned = [[] for _ in steps]
    for token_index, ((start, end), logprob) in enumerate(zip(offsets, logprobs)):
        overlaps = [max(0, min(end, right) - max(start, left)) for left, right in spans]
        index = max(range(len(steps)), key=lambda i: overlaps[i])
        if overlaps[index] > 0:
            assigned[index].append((token_index, math.exp(logprob)))
    if any(not values for values in assigned):
        raise ValueError('A benchmark step has no aligned confidence tokens')
    return [dict(step=step, first_token_index=values[0][0],
                 token_avg_confidence=sum(p for _, p in values) / len(values))
            for step, values in zip(steps, assigned)]


def teacher_forced_logprobs(model, token_ids, prompt_length, chunk_size, torch):
    """Score existing response tokens with KV caching; never regenerate a solution."""
    device = next(model.parameters()).device
    past, values = None, []
    # At absolute position j, logits predict token j+1, including chunk boundaries.
    with torch.inference_mode():
        for start in range(0, len(token_ids) - 1, chunk_size):
            stop = min(start + chunk_size, len(token_ids) - 1)
            inputs = torch.tensor([token_ids[start:stop]], device=device)
            output = model(input_ids=inputs, past_key_values=past, use_cache=True)
            past = output.past_key_values
            first = max(start, prompt_length - 1)
            if first < stop:
                logits = output.logits[0, first - start:stop - start].float()
                targets = torch.tensor(token_ids[first + 1:stop + 1], device=logits.device)
                # Cross entropy avoids materializing a second full log-softmax tensor.
                logps = -torch.nn.functional.cross_entropy(logits, targets, reduction='none')
                values.extend(logps.cpu().tolist())
    if len(values) != len(token_ids) - prompt_length:
        raise ValueError('Teacher-forced response token count mismatch')
    return values


class TransformerScorer:
    """Use the user's original checkpoint loader, normalization, features and forward."""
    def __init__(self, args):
        workspace_imports()
        from scripts.transformer_bon.legacy import load_legacy_module
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
        self.torch, self.args = torch, args
        self.legacy = load_legacy_module(args.legacy_script_path)
        config = SimpleNamespace(checkpoint_path=args.checkpoint_path,
            training_metrics_json=args.training_metrics_json, transformer_type=args.transformer_type,
            fold_index=args.fold_index, value_device=args.value_device)
        self.model, self.normalizer, self.device, metadata = self.legacy.load_value_components(config)
        self.transformer_type = metadata['transformer_type']
        self.tokenizer = AutoTokenizer.from_pretrained(args.confidence_model_path,
            trust_remote_code=args.trust_remote_code, use_fast=True)
        kwargs = dict(trust_remote_code=args.trust_remote_code,
                      torch_dtype='auto' if args.dtype == 'auto' else getattr(torch, args.dtype))
        if args.scoring_device == 'auto':
            kwargs['device_map'] = 'auto'
        self.confidence_model = AutoModelForCausalLM.from_pretrained(args.confidence_model_path, **kwargs)
        if args.scoring_device != 'auto':
            self.confidence_model.to(args.scoring_device)
        self.confidence_model.eval()

    def score(self, question, steps):
        args, torch = self.args, self.torch
        thinking = args.enable_thinking
        if isinstance(thinking, str):
            thinking = thinking == 'true'
        kwargs = {} if thinking is None else dict(enable_thinking=thinking)
        prompt = self.tokenizer.apply_chat_template([dict(role='user', content=question)],
            tokenize=False, add_generation_prompt=True, **kwargs)
        # Existing benchmark solutions are scored as supplied, with no generation.
        prefix = self.tokenizer.encode(prompt, add_special_tokens=False)
        if not prefix:
            raise ValueError('Confidence prompt must contain at least one token')
        response = self.tokenizer('\n\n'.join(steps), add_special_tokens=False, return_offsets_mapping=True)
        ids = prefix + response['input_ids']
        if len(ids) > args.max_scoring_length:
            raise ValueError(f'Confidence input has {len(ids)} tokens, exceeds max_scoring_length; not truncated')
        logps = teacher_forced_logprobs(self.confidence_model, ids, len(prefix), args.confidence_chunk_size, torch)
        records = step_records_from_tokens(steps, response['offset_mapping'], logps)
        from scripts.transformer_bon.value_features import build_value_features
        features = self.normalizer.transform_one(build_value_features(
            self.legacy, {'steps': records}, self.transformer_type))
        tensor = torch.from_numpy(features).unsqueeze(0)
        device = getattr(self.model, 'input_device', self.device)
        with torch.inference_mode():
            predictions = self.model(tensor.to(device), attention_mask=torch.ones(
                1, len(steps), dtype=torch.bool, device=device))
        return predictions[0].detach().cpu().tolist()


def create_scorer(args):
    if args.eval_backend == 'rlhflow':
        from openai import OpenAI
        return RLHFlowAPIScorer(OpenAI(base_url=args.eval_base_url, api_key=args.eval_api_key), args.eval_model_name)
    if args.eval_backend == 'prm':
        if scoring_gpu_groups(args.scoring_device):
            return ParallelRegistryPRMScorer(args)
        return RegistryPRMScorer(args)
    if args.eval_backend == 'transformer':
        return TransformerScorer(args)
    raise ValueError(f'Unsupported discriminative backend: {args.eval_backend}')


def generate_discriminative_response(scorer, benchmark, args, save_path, eval_key):
    signature, results = run_signature(args), {}
    from script.utils import tqdm
    for subject, data in benchmark.items():
        rows = flatten_subject(data)
        for row, scores in tqdm(iter_row_scores(scorer, rows, signature), total=len(rows), desc=f'Scoring {subject}'):
            cached = row.get(eval_key, {}).get('evaluation_raw_response', '')
            if f'signature={signature};' in cached:
                continue
            steps, labels = solution_steps(row)
            threshold = 0.5 if args.eval_backend == 'rlhflow' else args.step_threshold
            if args.eval_backend == 'rlhflow' and len(scores) < len(steps):
                # Early-stop inference has only observed the prefix through the failure.
                if not scores or scores[-1] != 0.:
                    raise ValueError('RLHFlow returned an incomplete prefix without an error')
                result = evaluation_result(args.eval_model_name, steps[:len(scores)],
                    labels[:len(scores)], scores, threshold, signature)
            else:
                result = evaluation_result(args.eval_model_name, steps, labels, scores, threshold, signature)
            row[eval_key] = result
        results[subject] = rows
        with open(save_path, 'w', encoding='utf-8') as handle:
            json.dump(results, handle, indent=2, ensure_ascii=False)
    return results
