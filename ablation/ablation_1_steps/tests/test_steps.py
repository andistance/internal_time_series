from __future__ import annotations

import copy
import csv
import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ablation.ablation_1_tokens import storage
from ablation.ablation_1_tokens.representations import Extractor
from ablation.ablation_1_steps.model import ArraySource, InputAdapter
from ablation.ablation_1_steps.pooling import POOL_VERSION, StepExtractor, hidden_mean, text_mean, token_owners

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'tmp/ablation1_smoke'
WORK = ROOT / 'tmp/ablation1_steps_smoke'


class StepTests(unittest.TestCase):
    def fixture(self):
        path = DATA / 'hidden_native/samples.jsonl'
        if not path.exists():
            self.skipTest('Prepare the reusable token fixtures first')
        with path.open(encoding='utf-8') as handle:
            return json.loads(next(handle))

    def config(self, signal):
        path = WORK / f'train_{signal}_regression/metrics.json'
        if not path.exists():
            self.skipTest('Run tests/run_smoke.py first')
        return json.loads(path.read_text())['adapter']

    def runtime(self, signal):
        return importlib.import_module('ablation.ablation_1_steps.transformer_bon_ablation_1_steps.' + signal + '.runtime')

    def prepared(self, signal, index=0):
        sample = self.fixture()
        steps = copy.deepcopy(sample['steps'])
        for i, step in enumerate(steps):
            step['_representation_endpoint'] = i + 1 + (signal == 'text')
        return dict(status='ok', sample_idx=0, sequence_idx=index, request_id='r', problem=sample['problem'],
                    full_output=sample['full_output'], gold_answer='1', steps=steps, step_avg_confidences=[.7]*4,
                    num_steps=4, num_generated_tokens=4, phase_ranges=[[1, 1], [2, 4]],
                    prompt_token_ids=sample['prompt_token_ids'], response_token_ids=sample['response_token_ids'],
                    representation_signal=signal, state_granularity='step', step_pool_version=POOL_VERSION,
                    step_pool_runs=[[i, i+1, i] for i in range(4)], step_pool_ends=[1, 2, 3, 4])

    def test_step_ownership_excludes_delimiters_and_counts_crossing_token_once(self):
        # The third token spans both steps equally; the earlier step wins.
        pieces = [dict(char_start=a, char_end=b) for a, b in [(0,2),(2,4),(1,5),(4,6),(6,6)]]
        with patch('ablation.ablation_1_steps.pooling.pieces_for_text', return_value=(list(range(5)), pieces)):
            owners, ends = token_owners('ab\n\ncd', [{'step':'ab'}, {'step':'cd'}], None, list(range(5)))
        np.testing.assert_array_equal(owners, [0,-1,0,1,-1])
        np.testing.assert_array_equal(ends, [3,4])

    def test_missing_step_tokens_are_rejected(self):
        with patch('ablation.ablation_1_steps.pooling.pieces_for_text', return_value=([1],[dict(char_start=0,char_end=1)])):
            with self.assertRaisesRegex(ValueError, 'no aligned tokens'):
                token_owners('a\n\nb', [{'step':'a'}, {'step':'b'}], None, [1])

    def test_original_prepare_builds_step_runs_and_scoring_endpoints(self):
        class Tokenizer:
            pieces=['al','pha','\n\n','be','ta']
            def decode(self, ids, **kwargs):
                return ''.join(self.pieces[i] for i in ids)
            def __call__(self, text, **kwargs):
                return SimpleNamespace(input_ids=list(range(5)),offset_mapping=[(0,2),(2,5),(5,7),(7,9),(9,11)])
        record=dict(sample_idx=0,sequence_idx=0,problem='test',prompt_token_ids=[7],
                    response_token_ids=list(range(5)),token_logprobs=[-.2]*5)
        args=SimpleNamespace(no_save_token_entropies=False,entropy_threshold=.8,num_segments=2)
        for signal in ('text','hidden_states'):
            result=self.runtime(signal).build_prepared_record(record,Tokenizer(),[.2,.9,.2,.9,.2],args)
            self.assertEqual(result['step_pool_runs'],[[0,2,0],[3,5,1]])
            self.assertEqual(result['step_pool_ends'],[2,5])
            self.assertEqual([s['_representation_endpoint'] for s in result['steps']],
                             [2,3] if signal=='text' else [1,2])
            self.assertTrue(result['phase_ranges'])

    def test_token_checkpoint_and_prepared_cache_are_rejected(self):
        runtime=self.runtime('text')
        args=SimpleNamespace(checkpoint_path=str(DATA/'train_text_regression/best_model.pt'),training_metrics_json=None)
        with self.assertRaisesRegex(ValueError,'step-state checkpoint'):
            runtime.load_value_components(args)
        prepared=self.prepared('text')
        prepared['state_granularity']='token'
        with self.assertRaisesRegex(ValueError,'prepared cache'):
            runtime.build_value_features(prepared)

    def test_streamed_hidden_means_across_native_dtypes_and_shards(self):
        owners = np.repeat(np.arange(3), 171).astype(np.int32)
        owners[170] = -1
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            values = torch.randn(513,8).to(dtype)
            array=(values.float() if dtype==torch.bfloat16 else values).numpy()
            expected = np.stack([array[owners==i].mean(0,dtype=np.float64) for i in range(3)]).astype(np.float32)
            with tempfile.TemporaryDirectory() as directory:
                writer = storage.Writer(directory, chunk_bytes=128, shard_bytes=256, policy='balanced')
                descriptor = writer.append(values)
                writer.close()
                with patch.object(storage, 'read', side_effect=AssertionError('Full trajectory read is forbidden')):
                    actual = hidden_mean(directory, descriptor, owners, 3)
                np.testing.assert_array_equal(actual, expected)

    def test_text_pooling_precedes_trainable_adapter_and_keeps_prompt_context(self):
        weight = torch.arange(40,dtype=torch.float32).reshape(10,4)
        owners = np.array([0,0,-1,1])
        pooled = text_mean([1,2,3,4], owners, 2, weight, [6,8])
        np.testing.assert_array_equal(pooled, torch.stack([weight[[6,8]].mean(0),weight[[1,2]].mean(0),weight[4]]).numpy())

    def test_pool_cache_reuses_content_without_caching_permutation_or_position(self):
        config = self.config('hidden_states')
        with tempfile.TemporaryDirectory() as directory:
            source = ArraySource('hidden_states', [0,0,1,1], [2,4], 4, config, directory='unused',
                                 descriptor={'test':'cache'}, cache_dir=directory)
            values = np.arange(16,dtype=np.float32).reshape(2,8)
            with patch('ablation.ablation_1_steps.model.hidden_mean', return_value=values) as reader:
                first = np.asarray(source)
                second = np.asarray(source.permuted(0,3))
                source.position_mode = 'absolute'
                third = np.asarray(source)
                reader.assert_called_once()
            np.testing.assert_array_equal(first[:,-1],[.5,1.])
            np.testing.assert_allclose(third[:,-1],np.array([2,4])/8192)
            np.testing.assert_array_equal(second[:,:-1],values[np.random.default_rng(3).permutation(2)])
            self.assertEqual(len(list(Path(directory).glob('*.npy'))),1)

    def test_live_hidden_means_equal_native_saved_definition(self):
        sample = self.fixture()
        owners = np.array([0,0,1,1])
        original = Extractor(str(DATA/'backbone'),'float32')
        native = original(sample['prompt_token_ids'],sample['response_token_ids'])
        original.close()
        extractor = StepExtractor(str(DATA/'backbone'),'float32')
        pooled, dtype = extractor(sample['prompt_token_ids'],sample['response_token_ids'],owners,2)
        np.testing.assert_array_equal(pooled,np.stack([native[:2].numpy().mean(0,dtype=np.float64),native[2:].numpy().mean(0,dtype=np.float64)]).astype(np.float32))
        self.assertEqual(dtype,'float32')
        self.assertFalse(any(p.requires_grad for p in extractor.model.parameters()))
        extractor.close()

    def test_frozen_embedding_adapter_gradients_and_checkpoint_parameters(self):
        adapter = InputAdapter(self.config('text'),8)
        x = torch.randn(1,3,9)
        adapter(x).sum().backward()
        self.assertIsNone(adapter._table.grad)
        self.assertIsNotNone(adapter.project.weight.grad)
        self.assertFalse(any('table' in key for key in adapter.state_dict()))
        rng = torch.get_rng_state().clone()
        clone = copy.deepcopy(adapter)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(adapter._table.data_ptr(),clone._table.data_ptr())

    def test_sparse_phase_supervision_and_modality_split_identity(self):
        assignments=[]
        for signal in ('text','hidden_states'):
            self.config(signal)
            path = WORK/f'train_{signal}_regression'
            manifest = json.loads((path/'split_manifest.json').read_text())
            assignments.append([(r['sample_uid'],r['split'],r.get('cv_fold')) for r in manifest['samples']])
            with (path/'window_dataset.csv').open(encoding='utf-8',newline='') as handle:
                rows=list(csv.DictReader(handle))
            self.assertTrue(rows)
            for row in rows:
                self.assertIn(int(row['step_idx']),(0,3))
                self.assertEqual(int(row['state_index']),int(row['step_idx'])+(signal=='text'))
                self.assertEqual(row['has_label'],'True')
        self.assertEqual(assignments[0],assignments[1])
        old=json.loads((DATA/'train_text_regression/split_manifest.json').read_text())
        self.assertEqual(assignments[0],[(r['sample_uid'],r['split'],r.get('cv_fold')) for r in old['samples']])

    def test_train_and_live_feature_paths_are_identical(self):
        from ablation.ablation_1_steps.transformer_bon_ablation_1_steps.runtime import FeatureProvider
        sample=self.fixture()
        for signal in ('text','hidden_states'):
            config=self.config(signal)
            source=ArraySource(signal,np.arange(4),[1,2,3,4],4,config,
                ids=sample['response_token_ids'],prompt_ids=sample['prompt_token_ids'],
                directory=DATA/'hidden_native',descriptor=sample['hidden'])
            provider=FeatureProvider(config)
            np.testing.assert_array_equal(np.asarray(source),provider.array(self.prepared(signal)))
            provider.close()

    def test_six_checkpoint_loads_and_bon_scores_without_hidden_files(self):
        from scripts.transformer_bon.models import BestOfNRequest
        before=set(WORK.rglob('*.hsc'))
        for signal in ('text','hidden_states'):
            self.config(signal)
            runtime=self.runtime(signal)
            module=importlib.import_module(runtime.__name__.rsplit('.',1)[0]+'.service')
            for task in ('regression','scalar','binary'):
                config=module.TokenBestOfNConfig(model_path=str(DATA/'backbone'),checkpoint_path=str(WORK/f'train_{signal}_{task}/best_model.pt'),
                    n=2,enable_thinking=True,value_device='cpu',scoring_batch_size=2)
                service=module.TokenBestOfNService(config)
                request=BestOfNRequest('r','s',self.fixture()['problem'],raw_prompt=self.fixture()['problem'])
                candidates=service._score(runtime,request,[self.prepared(signal,i) for i in range(2)],config.legacy_args())
                result=service._result_from_candidates(request,candidates,require_valid_selection=True)
                self.assertEqual(len(candidates),2)
                self.assertEqual(result.selected_score,max(c.score for c in candidates))
                self.assertNotIn('hidden',json.dumps(candidates[0].summary_record))
                self.assertNotIn('_representation_endpoint',candidates[0].steps_record['steps'][0])
                service.close()
        self.assertEqual(before,set(WORK.rglob('*.hsc')))

    def test_math_scoring_protocol_all_six_heads(self):
        for signal in ('text','hidden_states'):
            self.config(signal)
            runtime=self.runtime(signal)
            for task in ('regression','scalar','binary'):
                args=SimpleNamespace(checkpoint_path=str(WORK/f'train_{signal}_{task}/best_model.pt'),training_metrics_json=None,
                    model_path=str(DATA/'backbone'),representation_model_path=None,embedding_path=None,value_device='cpu',fold_index=None,
                    transformer_type='auto',scoring_batch_size=2,hidden_forward_batch_size=1,project_root=None)
                runtime.load_value_components(args)
                with tempfile.TemporaryDirectory() as directory:
                    summary=str(Path(directory)/'summary.jsonl')
                    steps=str(Path(directory)/'steps.jsonl')
                    with patch.object(runtime,'import_grade_answer_verl',return_value=lambda solution,gold:True):
                        runtime.score_prepared_candidates(args,[(0,0)],{(0,0):self.prepared(signal)},summary,steps,set())
                    result=json.loads(Path(summary).read_text())
                    self.assertTrue(result['is_correct'])
                    self.assertEqual(len(result['phase_scores']),2)
                    self.assertNotIn('hidden',result)

    def test_runtime_file_imports_and_benchmark_cli_service_mapping(self):
        from scripts.transformer_bon.legacy import load_legacy_module
        for signal in ('text','hidden_states'):
            runtime=self.runtime(signal)
            self.assertIs(load_legacy_module(runtime.__file__).build_prepared_record,runtime.build_prepared_record)
            cli=importlib.import_module(runtime.__name__.rsplit('.',1)[0]+'.cli')
            args=SimpleNamespace(bon_model_path=str(DATA/'backbone'),bon_checkpoint_path=str(WORK/f'train_{signal}_regression/best_model.pt'),
                bon_N=2,bon_transformer_signal=signal,bon_enable_thinking=True,bon_representation_model_path=None,bon_embedding_path=None)
            service=cli.build_service(args,prefix='bon_',n_name='N')
            self.assertEqual(service.config.transformer_signal,signal)
            self.assertIn('ablation_1_steps',service.config.legacy_script_path)
            service.close()

    def test_checkpoint_compatible_parallel_forward(self):
        from ablation.ablation_2.attention import tp_attention_forward
        original=importlib.import_module('scripts.1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford_tp')
        for signal in ('text','hidden_states'):
            self.config(signal)
            args=SimpleNamespace(checkpoint_path=str(WORK/f'train_{signal}_regression/best_model.pt'),training_metrics_json=None,
                model_path=str(DATA/'backbone'),representation_model_path=None,embedding_path=None,value_device='cpu',fold_index=None,transformer_type='auto')
            model,_,_,_=self.runtime(signal).load_value_components(args)
            parallel=original.TensorParallelValueModel(copy.deepcopy(model),['cpu','cpu']).eval()
            for layer in parallel.layers:
                layer.attention.forward=tp_attention_forward.__get__(layer.attention)
            x=torch.randn(1,4,9)
            mask=torch.ones(1,4,dtype=torch.bool)
            torch.testing.assert_close(model(x,mask),parallel(x,mask),atol=2e-6,rtol=2e-5)
            self.assertEqual(set(model.state_dict()),set(parallel.state_dict()))


if __name__=='__main__':
    unittest.main()
