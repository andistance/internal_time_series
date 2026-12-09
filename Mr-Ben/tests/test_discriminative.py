import contextlib
import csv
import copy
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import discriminative as d
from script import evaluate as e
from script import utils


def row(uid='a', correct='incorrect'):
    return dict(Question_UUID=uid, Subject='college_math', Question='Compute 2+2', Options='A: 4',
                Sampled_Model='generator', Model_Solution_Steps=['Step 1: setup', 'Step 2: mistake'],
                Model_Solution_Correctness=correct, Model_Solution_First_Error_Step='2' if correct == 'incorrect' else 'N/A',
                Model_Solution_Error_Reason=['reference only'], Model_Solution_Rectified_First_Error_Step=['reference only'])


def args_for(folder, *extra):
    return e.build_parser().parse_args(['--eval_backend', 'prm', '--eval_model_name', 'test-model',
                                      '--dataset_path', str(folder), '--output_dir', str(Path(folder) / 'out'), *extra])


class DetectionTests(unittest.TestCase):
    def test_first_failure_not_lowest_and_threshold_equality(self):
        self.assertEqual(d.first_error([.9, .5, .1], .5), 1)
        self.assertEqual(d.first_error([.9, .8], .5), -1)
        for scores in ([], [float('nan')], [float('inf')]):
            with self.assertRaises(ValueError):
                d.first_error(scores, .5)

    def test_schema_labels_and_no_ground_truth_leak(self):
        source = row()
        steps, labels = d.solution_steps(source)
        result = d.evaluation_result('model', steps, labels, [.9, .2], .5, 'abc')
        self.assertEqual(set(result), {'evaluated_model', 'evaluation_raw_response', 'solution_correctness', 'first_error_step', 'error_reason'})
        self.assertEqual(result['first_error_step'], '2')
        self.assertEqual(utils.parse_model_response(result['evaluation_raw_response'])[1].strip(), '2')
        self.assertEqual(d.question_text(source), 'Compute 2+2\n\nA: 4')
        self.assertNotIn('reference only', result['evaluation_raw_response'])
        with self.assertRaises(ValueError):
            d.evaluation_result('model', steps, labels, [.9], .5, 'abc')

    def test_existing_step_numbers_and_coding_lines(self):
        source = row()
        source['Model_Solution_Steps'] = ['Step 4: paragraph\n\ncontinued', '', 'Step 5: next']
        self.assertEqual(d.solution_steps(source)[1], ['4', '5'])
        source.update(Subject='coding', Model_Solution_Steps='def f():\n\n    return 3\n')
        self.assertEqual(d.solution_steps(source), (['def f():', '    return 3'], ['1', '3']))

    def test_processbench_exact_api_protocol_early_stop(self):
        snapshots = []
        responses = iter(['+', '-'])
        def create(**kwargs):
            snapshots.append(copy.deepcopy(kwargs))
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=next(responses)))])
        scorer = d.RLHFlowAPIScorer(SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), 'model')
        self.assertEqual(scorer.score('question', ['first', 'second', 'third']), [1., 0.])
        self.assertEqual(len(snapshots), 2)
        self.assertEqual(snapshots[0]['messages'], [dict(role='user', content='question\n\nfirst')])
        self.assertEqual(snapshots[1]['messages'][1:], [dict(role='assistant', content='+'), dict(role='user', content='second')])
        self.assertEqual(snapshots[0]['max_tokens'], 1)
        self.assertEqual(snapshots[0]['temperature'], 0.)

    def test_confidence_overlap_matches_original_rule(self):
        records = d.step_records_from_tokens(['ab', 'cd'], [(0, 1), (1, 5), (5, 6)], [math.log(.8), math.log(.4), math.log(.6)])
        # Middle token overlaps each step by one char; first step wins the tie.
        self.assertAlmostEqual(records[0]['token_avg_confidence'], .6)
        self.assertAlmostEqual(records[1]['token_avg_confidence'], .6)
        self.assertEqual([r['first_token_index'] for r in records], [0, 2])
        with self.assertRaises(ValueError):
            d.step_records_from_tokens(['ab', 'cd'], [(0, 2)], [0.])

    def test_all_existing_backend_builders_preserve_boundaries(self):
        d.workspace_imports()
        from scripts.transformer_bon.prms import available_prm_names, get_prm_backend
        steps = ['  Step 1: paragraph\n\ncontinued', '    return 3']
        for name in available_prm_names():
            scorer = d.RegistryPRMScorer.__new__(d.RegistryPRMScorer)
            scorer.backend = get_prm_backend(name)
            values = []
            scorer.scorer = SimpleNamespace(score_batch=lambda batch: (values.extend(batch) or [[.9, .2]]))
            self.assertEqual(scorer.score('question and options', steps), [.9, .2])
            self.assertEqual(values[0]['phase_ends'], [1, 2])
            self.assertNotIn('<MR_BEN_STEP_BOUNDARY>', json.dumps(values[0]))
            if 'solution_steps' in values[0]:
                self.assertEqual(values[0]['solution_steps'], steps)
            if 'steps' in values[0]:
                self.assertEqual(values[0]['steps'], steps)


class SamplingAndIntegrationTests(unittest.TestCase):
    def test_pair_sampling_without_replacement_stable_source_order(self):
        source = {str(i): [row(f'{i}-{j}') for j in range(3)] for i in range(10)}
        sampled = d.sample_subject(source, 7, 123)
        self.assertEqual(len(d.flatten_subject(sampled)), 7)
        self.assertEqual(sampled, d.sample_subject(source, 7, 123))
        ids = [r['Question_UUID'] for r in d.flatten_subject(sampled)]
        self.assertEqual(ids, sorted(ids))
        self.assertNotEqual(sampled, d.sample_subject(source, 7, 124))
        self.assertIs(d.sample_subject(source, 0, 123), source)
        self.assertIs(d.sample_subject(source, 100, 123), source)
        self.assertEqual(len(d.sample_subject(d.flatten_subject(source), 7, 123)), 7)

    def test_full_pipeline_output_schema_score_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            data = {'one': [row('a'), row('b', 'correct')]}
            (Path(directory) / 'math.json').write_text(json.dumps(data), encoding='utf-8')
            args = args_for(directory)
            class Scorer:
                def __init__(self): self.calls = 0
                def score(self, question, steps):
                    self.calls += 1
                    return [.9, .2] if self.calls == 1 else [.9, .9]
            scorer = Scorer()
            with patch.object(e, 'create_scorer', return_value=scorer), contextlib.redirect_stdout(io.StringIO()):
                scores = e.main(args)
            self.assertAlmostEqual(scores['math'], .5)  # .2*MCC + .3*step + .5*0
            files = sorted(Path(args.output_dir).glob('*'))
            self.assertEqual([f.name for f in files], ['test-model_0shot_cot_True_eval_results.json', 'test-model_0shot_cot_True_mr_scores.csv', 'test-model_0shot_cot_True_scored_eval_results.json'])
            saved = json.loads((Path(args.output_dir) / 'test-model_0shot_cot_True_scored_eval_results.json').read_text(encoding='utf-8'))
            csv_path = Path(args.output_dir) / 'test-model_0shot_cot_True_mr_scores.csv'
            with csv_path.open(newline='', encoding='utf-8') as handle:
                self.assertEqual(list(csv.DictReader(handle)), [{'model': 'test-model', 'math': '50.0', 'average': '50.0'}])
            self.assertEqual(list(saved), ['math'])
            self.assertEqual(len(saved['math']), 2)
            for actual, original in zip(saved['math'], d.flatten_subject(data)):
                self.assertEqual(set(actual), set(original) | {'Query_Prompt', 'Evaluation_Result', 'Need_Error_Reason_Review', 'Error_Reason_Correctness_Analysis'})
                self.assertFalse(actual['Need_Error_Reason_Review'])
                self.assertEqual(actual['Error_Reason_Correctness_Analysis']['error_reason_correctness'], 'Wrong')
            with patch.object(e, 'create_scorer', return_value=scorer), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(e.main(args), scores)
            self.assertEqual(scorer.calls, 2)
            with csv_path.open(newline='', encoding='utf-8') as handle:
                self.assertEqual(len(list(csv.reader(handle))), 2)  # Resume rewrites, never appends duplicates.
            args.step_threshold = .7
            with self.assertRaisesRegex(ValueError, 'configuration differs'), contextlib.redirect_stdout(io.StringIO()):
                e.main(args)

    def test_sampling_does_not_restore_entire_cached_subject(self):
        with tempfile.TemporaryDirectory() as directory:
            args = args_for(directory)
            rows = [row(str(i)) for i in range(10)]
            for source in rows:
                steps, labels = d.solution_steps(source)
                source[e.EVAL_KEY] = d.evaluation_result('test-model', steps, labels, [.9, .2], .5, d.run_signature(args))
            cache = Path(directory) / 'cached.json'
            cache.write_text(json.dumps({'math': rows, 'biology': rows}), encoding='utf-8')
            selected = {'math': d.sample_subject([row(str(i)) for i in range(10)], 3, 42)}
            e.restore_cached_results(selected, [cache], args)
            self.assertEqual(list(selected), ['math'])
            self.assertEqual(len(selected['math']), 3)
            self.assertTrue(all(e.EVAL_KEY in r for r in selected['math']))

    def test_csv_contains_all_evaluated_subsets_and_unweighted_mean(self):
        with tempfile.TemporaryDirectory() as directory:
            scores = {subject: (i + 1) / 100 for i, subject in enumerate(e.SUBJECTS)}
            path = Path(directory) / 'scores.csv'
            e.save_mr_scores_csv(path, 'model,with-comma', scores)
            with path.open(newline='', encoding='utf-8') as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(rows[0], ['model', *e.SUBJECTS, 'average'])
            self.assertEqual(rows[1], ['model,with-comma', '1.0', '2.0', '3.0', '4.0', '5.0', '6.0', '7.0', '4.0'])

    def test_zero_denominators_from_small_random_subset(self):
        for correct in ('correct', 'incorrect'):
            source = row(correct=correct)
            steps, labels = d.solution_steps(source)
            source[e.EVAL_KEY] = d.evaluation_result('m', steps, labels, [.9, .9], .5, 'sig')
            result = e.calculate_mr_score(d.mark_reason_unavailable({'math': [source]}))
            self.assertTrue(math.isfinite(result['math']))

    def test_coding_preserves_original_explanation_judgment(self):
        source = row()
        source.update(Subject='coding', Model_Solution_Steps='return 5', Model_Solution_First_Error_Step='return 5')
        source[e.EVAL_KEY] = d.evaluation_result('m', *d.solution_steps(source), [.1], .5, 'sig')
        self.assertEqual(e.calculate_mr_score(d.mark_reason_unavailable({'coding': [source]})), {'coding': 0.})

    def test_real_data_all_steps_valid_and_sampling_sizes(self):
        counts = dict(math=918, medicine=828, biology=1035, physics=667, chemistry=848, logic=1441, coding=238)
        for subject, count in counts.items():
            source = json.loads((ROOT / 'data' / (subject + '.json')).read_text(encoding='utf-8'))
            self.assertEqual(len(d.flatten_subject(source)), count)
            self.assertEqual(len(d.flatten_subject(d.sample_subject(source, 50, 42))), 50)
            for record in d.flatten_subject(source):
                steps, labels = d.solution_steps(record)
                self.assertEqual(len(steps), len(labels))


class ParallelScoringTests(unittest.TestCase):
    def test_group_syntax_and_visible_device_remapping(self):
        self.assertEqual(d.scoring_gpu_groups('0,1;2,3'), ('0,1', '2,3'))
        self.assertEqual(d.scoring_gpu_groups('0;1'), ('0', '1'))
        for old in ('auto', 'cpu', 'cuda:0', 'cuda', 'mps'):
            self.assertEqual(d.scoring_gpu_groups(old), ())
        for bad in ('0,0', '0,1;1,2', '0;1,2', '0;', 'x,y'):
            with self.assertRaises(ValueError): d.scoring_gpu_groups(bad)
        self.assertEqual(d.resolve_visible_gpu_groups(('0,1', '2,3'), '4,5,6,7'), ('4,5', '6,7'))
        self.assertEqual(d.resolve_visible_gpu_groups(('0',), 'GPU-uuid'), ('GPU-uuid',))
        with self.assertRaises(ValueError): d.resolve_visible_gpu_groups(('2',), '4,5')

    def test_existing_worker_pool_configuration_and_result_order(self):
        import os
        d.workspace_imports()
        from scripts.transformer_bon import prm
        captured = []
        class Pool:
            def __init__(self, config, batch_size):
                captured.append((config, batch_size))
                self.closed = False
            def score(self, jobs):
                self.jobs = jobs
                # Reverse completion/insertion order, like real asynchronous workers.
                return {(i, j): .9 - i * .1 - j * .2
                        for i, _, value in reversed(jobs) for j in range(len(value['phase_ends']))}
            def close(self): self.closed = True
        with tempfile.TemporaryDirectory() as directory, patch.object(prm, '_PRMDPWorkerPool', Pool), patch.dict(os.environ, CUDA_VISIBLE_DEVICES='4,5,6,7'):
            args = args_for(directory, '--scoring_device', '0,1;2,3')
            scorer = d.create_scorer(args)
            values = scorer.score_many([('q1', ['step1', 'step2']), ('q2', ['step1'])])
            self.assertEqual(values, [[.9, .7], [.8]])
            config, batch = captured[0]
            self.assertEqual(config.prm_gpus, '4,5;6,7')
            self.assertEqual(config.prm_tensor_parallel_size, 2)
            self.assertEqual(batch, 1)
            self.assertEqual(scorer.parallel_width, 2)
            self.assertEqual([job[1] for job in scorer.pool.jobs], [-1, -1])
            scorer.close()
            self.assertTrue(scorer.pool.closed)

    def test_dp_windows_skip_cached_rows_and_preserve_all_output_fields(self):
        rows = [row(str(i)) for i in range(5)]
        steps, labels = d.solution_steps(rows[1])
        rows[1][e.EVAL_KEY] = d.evaluation_result('m', steps, labels, [.9, .9], .5, 'sig')
        class Scorer:
            parallel_width = 2
            def __init__(self): self.sizes = []
            def score_many(self, requests):
                self.sizes.append(len(requests))
                return [[.9, .2] for _ in requests]
        scorer = Scorer()
        results = list(d.iter_row_scores(scorer, rows, 'sig'))
        self.assertEqual([r['Question_UUID'] for r, _ in results], ['0', '1', '2', '3', '4'])
        self.assertIsNone(results[1][1])
        self.assertEqual(scorer.sizes, [1, 2, 1])

    def test_each_subset_gets_a_progress_bar_including_cache_hits(self):
        with tempfile.TemporaryDirectory() as directory:
            args = args_for(directory)
            rows = [row('a'), row('b')]
            for source in rows:
                source[e.EVAL_KEY] = d.evaluation_result('test-model', *d.solution_steps(source), [.9, .2], .5, d.run_signature(args))
            seen = []
            def progress(iterable, **kwargs):
                seen.append(kwargs)
                return iterable
            with patch.object(utils, 'tqdm', progress):
                d.generate_discriminative_response(None, {'math': rows, 'coding': []}, args,
                                                   str(Path(directory) / 'result.json'), e.EVAL_KEY)
            self.assertEqual(seen, [dict(total=2, desc='Scoring math'), dict(total=0, desc='Scoring coding')])

    def test_worker_closed_if_inference_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'math.json').write_text(json.dumps({'one': [row()]}), encoding='utf-8')
            scorer = SimpleNamespace(score=lambda *args: (_ for _ in ()).throw(RuntimeError('GPU failed')), close=lambda: None)
            with patch.object(e, 'create_scorer', return_value=scorer), patch.object(scorer, 'close') as close, contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, 'GPU failed'): e.main(args_for(directory))
                close.assert_called_once()


class TeacherForcingTests(unittest.TestCase):
    def test_chunk_boundaries_predict_next_response_token(self):
        # A tiny deterministic causal model, using NumPy to exercise the actual
        # chunk/prefix alignment without requiring a model download or PyTorch.
        import numpy as np
        class Tensor:
            device = 'cpu'
            def __init__(self, values): self.values = np.asarray(values)
            def __getitem__(self, index): return Tensor(self.values[index])
            def float(self): return self
            def cpu(self): return self
            def tolist(self): return self.values.tolist()
            def __neg__(self): return Tensor(-self.values)
        def cross_entropy(logits, targets, reduction):
            shifted = logits.values - logits.values.max(axis=-1, keepdims=True)
            logps = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
            return Tensor(-logps[np.arange(len(targets.values)), targets.values])
        torch = SimpleNamespace(tensor=lambda x, device: Tensor(x), inference_mode=contextlib.nullcontext,
                                nn=SimpleNamespace(functional=SimpleNamespace(cross_entropy=cross_entropy)))
        class Model:
            def parameters(self): yield SimpleNamespace(device='cpu')
            def __call__(self, input_ids, past_key_values, use_cache):
                start = past_key_values or 0
                tokens = input_ids.values[0]
                logits = np.zeros((1, len(tokens), 8))
                for i, token in enumerate(tokens): logits[0, i, (token + 1) % 8] = 2.
                return SimpleNamespace(logits=Tensor(logits), past_key_values=start + len(tokens))
        ids = [1, 2, 3, 4, 5, 6, 7, 0]
        expected = d.teacher_forced_logprobs(Model(), ids, 3, 50, torch)
        self.assertEqual(len(expected), 5)
        for chunk in (1, 2, 3, 4):
            self.assertEqual(d.teacher_forced_logprobs(Model(), ids, 3, chunk, torch), expected)


if __name__ == '__main__':
    unittest.main()
