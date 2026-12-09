import contextlib
import copy
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from DeltaBench import discriminative as d
from DeltaBench import evaluation as e


ROOT = Path(__file__).resolve().parents[1]


def row(uid='a', subset='math', gold=None):
    return dict(id=uid, question='Question ' + uid, task_l1=subset,
                sections_content='section1: first\n\ninside section\n\nsection2:     code\n    return 3\n\nsection3: last',
                reason_error_section_numbers=[2] if gold is None else gold,
                reason_unuseful_section_numbers=[], answer='DO NOT PASS ANSWERS',
                sections_labeled_info=[{'error_step': 99}])


def args_for(*extra):
    return e.build_parser().parse_args(['--dataset', 'test', '--call_modelname', 'model',
                                      '--eval_backend', 'prm', *extra])


class DetectionTests(unittest.TestCase):
    def test_first_failure_threshold_equality_and_original_parser(self):
        args = args_for()
        steps, labels = d.section_inputs(row())
        raw = d.critic_from_scores(steps, labels, [.9, .5, .1], args, 'signature')
        parsed = e.parse_output(raw, [2, 3])
        self.assertEqual(parsed['error_sections_nums'], [2])
        self.assertEqual((parsed['precision'], parsed['recall'], parsed['f1_score']), (1., .5, 2/3))
        self.assertEqual(parsed['explanation'], ['Not provided (discriminative model).'])
        self.assertEqual(e.parse_output(d.critic_from_scores(steps, labels, [.9]*3, args, 's'), [2])['judge'], 0)
        for scores in ([], [.9], [.9, .1, float('nan')], [.9, float('inf'), .1]):
            with self.assertRaises(ValueError):
                d.critic_from_scores(steps, labels, scores, args, 's')

    def test_original_gold_union_and_filter_are_preserved(self):
        # Deliberately retain upstream behavior, including label-based filtering.
        self.assertEqual(e.parse_output('Conclusion: yes\nError Section Number: 3\nExplanation: x', [2])['error_sections_nums'], [])
        source = row(gold=[3])
        source['reason_unuseful_section_numbers'] = [2]
        with tempfile.TemporaryDirectory() as directory:
            args = args_for()
            args.new_file = str(Path(directory) / 'result.jsonl')
            source['critic'] = 'Conclusion: yes\nError Section Number: 2\nExplanation: x'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(e.process_line((source, args)), 1)
            self.assertEqual((source['tp_step'], source['fn_step'], source['f1_score']), (1, 1, 2/3))

    def test_sections_use_input_numbers_preserve_code_and_ignore_annotations(self):
        source = row()
        sections, labels = d.section_inputs(source)
        self.assertEqual(sections, ['first\n\ninside section', '    code\n    return 3', 'last'])
        self.assertEqual(labels, [1, 2, 3])
        altered = copy.deepcopy(source)
        altered['sections_labeled_info'] = [{'section_number': 999}]
        altered['reason_error_section_numbers'] = [99]
        self.assertEqual(d.section_inputs(altered), (sections, labels))
        source['section_content'] = source.pop('sections_content').replace('section2:', 'section4:').replace('section3:', 'section8:')
        sections, labels = d.section_inputs(source)
        raw = d.critic_from_scores(sections, labels, [.8, .2, .1], args_for(), 's')
        self.assertIn('Error Section Number: 4', raw)
        for text in ('plain text', 'section1: \n\nsection2: x', 'section2: a\nsection1: b'):
            with self.assertRaises(ValueError):
                d.section_inputs({'sections_content': text})

    def test_real_dataset_and_each_subset_sampling(self):
        rows = [json.loads(line) for line in (ROOT / 'data/Deltabench_v1.jsonl').read_text(encoding='utf-8').splitlines()]
        for source in rows:
            sections, labels = d.section_inputs(source)
            self.assertEqual(len(sections), len(source['sections']))
            self.assertEqual(labels, list(range(1, len(sections)+1)))
        chosen = d.sample_subsets(rows, 7, 42)
        self.assertEqual(len(chosen), 28)
        self.assertEqual(chosen, d.sample_subsets(rows, 7, 42))
        self.assertNotEqual(chosen, d.sample_subsets(rows, 7, 43))
        for subset in {r['task_l1'] for r in rows}:
            self.assertEqual(sum(r['task_l1'] == subset for r in chosen), 7)
        positions = {r['id']: i for i, r in enumerate(rows)}
        self.assertEqual([positions[r['id']] for r in chosen], sorted(positions[r['id']] for r in chosen))
        self.assertIs(d.sample_subsets(rows, 0, 42), rows)
        self.assertEqual(d.sample_subsets(rows, 99999, 42), rows)
        with self.assertRaises(ValueError): d.sample_subsets(rows, -1, 42)

    def test_exact_rlhflow_prefix_and_no_invented_suffix(self):
        args = args_for('--eval_backend', 'rlhflow', '--step_threshold', '-1')
        steps, labels = d.section_inputs(row())
        raw = d.critic_from_scores(steps, labels, [1., 0.], args, 's')
        self.assertEqual(e.parse_output(raw, [2])['error_sections_nums'], [2])
        self.assertIn('section_scores=[1.0, 0.0]', raw)
        with self.assertRaises(ValueError): d.critic_from_scores(steps, labels, [1.], args, 's')

    def test_all_prm_builders_keep_whole_sections(self):
        shared = d.mrben_scoring()
        shared.workspace_imports()
        from scripts.transformer_bon.prms import available_prm_names, get_prm_backend
        from types import SimpleNamespace
        sections, labels = d.section_inputs(row())
        for name in available_prm_names():
            scorer = shared.RegistryPRMScorer.__new__(shared.RegistryPRMScorer)
            scorer.backend = get_prm_backend(name)
            seen = []
            scorer.scorer = SimpleNamespace(score_batch=lambda batch: (seen.extend(batch) or [[.9,.5,.1]]))
            self.assertEqual(scorer.score('question', sections), [.9,.5,.1])
            self.assertEqual(seen[0]['phase_ends'], [1,2,3])
            for key in ('steps', 'solution_steps'):
                if key in seen[0]: self.assertEqual(seen[0][key], sections)


class PipelineTests(unittest.TestCase):
    def run_main(self, folder, args, scorer):
        previous = Path.cwd()
        try:
            os.chdir(folder)
            with patch.object(d.mrben_scoring(), 'create_scorer', return_value=scorer) as factory, contextlib.redirect_stdout(io.StringIO()):
                path = e.main(args)
            return path, factory
        finally:
            os.chdir(previous)

    def test_full_pipeline_schema_paths_metrics_cache_and_configuration(self):
        for backend in ('prm', 'transformer'):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as directory:
                folder = Path(directory)
                (folder / 'data').mkdir()
                rows = [row('a'), row('b', 'code', [1])]
                (folder / 'data/test.jsonl').write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
                class Scorer:
                    def __init__(self): self.calls, self.closed = [], False
                    def score(self, question, sections):
                        self.calls.append((question, sections))
                        return [.9, .5, .1] if question.endswith('a') else [.1,.9,.9]
                    def close(self): self.closed = True
                scorer = Scorer()
                args = args_for('--eval_backend', backend, '--checkpoint_path', 'checkpoint', '--confidence_model_path', 'lm')
                path, _ = self.run_main(folder, args, scorer)
                self.assertEqual(path, 'evaluation/test_model.jsonl')
                self.assertEqual(sorted(p.name for p in (folder/'evaluation').iterdir()), ['test_model.csv','test_model.jsonl'])
                saved = [json.loads(line) for line in (folder/path).read_text(encoding='utf-8').splitlines()]
                expected_extra = {'messages','critic','token_info','result','error_sections_nums','explanation',
                                  'all_info','parsing_success','judge','precision','recall','f1_score','tp_step','fp_step','fn_step'}
                for original, actual in zip(rows, saved):
                    self.assertEqual(set(actual), set(original) | expected_extra)
                    self.assertEqual(actual['token_info'], {})
                    self.assertEqual(actual['f1_score'], 1.)
                    self.assertEqual(actual['messages'][0]['role'], 'user')
                    self.assertEqual(actual['all_info'], actual['critic'])
                self.assertEqual(scorer.calls, [(r['question'], d.section_inputs(r)[0]) for r in rows])
                self.assertTrue(scorer.closed)
                with (folder/'evaluation/test_model.csv').open(newline='', encoding='utf-8') as handle:
                    reader = csv.DictReader(handle)
                    self.assertEqual(reader.fieldnames, ['task_l1','recall_macro','precision_macro','f1_score_macro','recall_micro','precision_micro','f1_micro'])
                    self.assertEqual({r['task_l1'] for r in reader}, {'Overall','math','code'})
                # Fully cached run creates no scorer and recomputes original metrics.
                _, factory = self.run_main(folder, args, scorer)
                factory.assert_not_called()
                args.step_threshold = .4
                before = (folder/path).read_bytes()
                with self.assertRaisesRegex(ValueError, 'Cached scoring configuration differs'):
                    self.run_main(folder, args, scorer)
                self.assertEqual((folder/path).read_bytes(), before)
                args.overwrite = True
                self.run_main(folder, args, scorer)
                self.assertEqual(len(scorer.calls), 4)

    def test_sampled_resume_only_saves_selected_rows_and_closes_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder/'data').mkdir()
            rows = [row(str(i), 'math' if i%2 else 'code') for i in range(10)]
            (folder/'data/test.jsonl').write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
            class Scorer:
                parallel_width = 2
                closed = False
                def __init__(self): self.windows = []
                def score_many(self, requests):
                    self.windows.append(requests)
                    return [[.9,.2,.1] for _ in requests]
                def close(self): self.closed = True
            scorer = Scorer()
            args = args_for()
            path, _ = self.run_main(folder, args, scorer)
            self.assertEqual(len(scorer.windows), 5)
            args.samples_per_subset = 1
            self.run_main(folder, args, scorer)
            saved = [json.loads(l) for l in (folder/path).read_text(encoding='utf-8').splitlines()]
            self.assertEqual([r['id'] for r in saved], [r['id'] for r in d.sample_subsets(rows,1,42)])
            self.assertEqual(len(scorer.windows), 5)
            args.overwrite = True
            with patch.object(scorer, 'score_many', side_effect=RuntimeError('inference failed')):
                scorer.closed = False
                with self.assertRaisesRegex(RuntimeError, 'inference failed'): self.run_main(folder,args,scorer)
                self.assertTrue(scorer.closed)

    def test_critic_retains_default_and_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder/'data').mkdir()
            rows = [row(str(i), 'math' if i%2 else 'code') for i in range(10)]
            (folder/'data/test.jsonl').write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
            args = args_for('--eval_backend','critic','--samples_per_subset','2')
            def evaluate(args, processes):
                self.assertEqual(e.data_new, d.sample_subsets(rows,2,42))
                Path(args.new_file).write_text('', encoding='utf-8')
                return len(e.data_new)
            with patch.object(e,'evaluation',side_effect=evaluate), patch.object(e,'get_metrics') as metrics:
                path,_ = self.run_main(folder,args,None)
            metrics.assert_called_once_with(path)
            self.assertEqual(e.build_parser().parse_args([]).eval_backend,'critic')


if __name__ == '__main__':
    unittest.main()
