import ast
import contextlib
import copy
import math
from pathlib import Path
import types
import unittest
from unittest.mock import patch

import numpy as np

from DeltaBench import discriminative as d
from DeltaBench import evaluation as e
from DeltaBench import multi_signal as m


def args_for(*extra):
    args = e.build_parser().parse_args([
        '--dataset', 'Deltabench_v1', '--call_modelname', 'multi',
        '--eval_backend', 'transformer_multi_signal', '--checkpoint_path', 'model.pt',
        '--confidence_model_path', 'Qwen3', *extra])
    d.validate_args(args)
    return args


class SignalTests(unittest.TestCase):
    def test_aggregation_matches_reference_without_changing_sections(self):
        # Execute the actual reference reduction without importing torch/vLLM.
        path = Path(__file__).resolve().parents[2] / 'scripts/3_best_of_n_via_phases_scores_qwen_vllm_multi_signal.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        names = {'compute_step_confidences_multisignal', 'split_text_into_steps', 'token_step_overlap'}
        code = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[])
        ns = dict(math=math, STEP_SIGNAL_CHOICES=('logit','prob','entropy'))
        exec(compile('from __future__ import annotations', '<annotations>', 'exec'), ns)
        # Compile the reference with postponed annotations, as its source does.
        import __future__
        exec(compile(code, str(path), 'exec', flags=__future__.annotations.compiler_flag), ns)
        sections = ['ab', 'cd']
        offsets = [(0,1), (1,2), (4,5), (5,6)]
        pieces = [dict(token_index=i, char_start=a, char_end=b) for i,(a,b) in enumerate(offsets)]
        logits, probs, entropy, attention = [-1.,-3.,-2.,-4.], [.2,.8,.1,.9], [1.,3.,2.,4.], [.4,.2,.1,.3]
        for signal in ('logit','prob','entropy'):
            for percent in (0.,25.):
                actual = m.section_records(sections, offsets, logits, probs, entropy, attention, signal, percent)
                token_values = [math.log(p) for p in probs] if signal == 'prob' else logits
                _, expected = ns['compute_step_confidences_multisignal'](
                    'ab\n\ncd', pieces, token_values, entropy, attention, signal, percent)
                self.assertEqual(actual, expected)
        gprob = m.section_records(sections,offsets,logits,probs,entropy,attention,'gprob',0)
        self.assertAlmostEqual(gprob[0]['token_avg_confidence'], .4)
        # A blank line inside a benchmark section is not another scoring unit.
        result = m.section_records(['a\n\nb','cd'],[(0,1),(3,4),(6,7),(7,8)],logits,probs,entropy,attention,'entropy',0)
        self.assertEqual(len(result),2)
        self.assertEqual(result[0]['step'],'a\n\nb')

    def test_bad_signals_and_empty_sections_fail_explicitly(self):
        values = (['a','b'], [(0,1),(3,4)], [-1.,-2.], [.5,.2], [1.,2.], [None,None])
        with self.assertRaisesRegex(ValueError,'attention.*unavailable'):
            m.section_records(*values, 'prob', 10)
        with self.assertRaises(ValueError): m.section_records(*values, 'prob', 101)
        with self.assertRaises(ValueError): m.section_records(*values, 'other', 0)
        bad = list(values)
        bad[2] = [None,None]
        with self.assertRaises(ValueError): m.section_records(*bad,'logit',0)
        bad[2] = [float('nan'),0.]
        with self.assertRaises(ValueError): m.section_records(*bad,'logit',0)
        bad[2] = [0.]
        with self.assertRaises(ValueError): m.section_records(*bad,'logit',0)

    def test_signatures_separate_signals_settings_and_old_backend(self):
        args = args_for()
        sig = d.run_signature(args)
        args.transformer_signal = 'gprob'
        self.assertEqual(sig,d.run_signature(args))
        for key,value in [('transformer_signal','entropy'),('transformer_useless_token_percent',5.),
                          ('forward_temperature',.7),('forward_top_p',.9),('forward_top_k',10)]:
            changed = copy.copy(args)
            setattr(changed,key,value)
            self.assertNotEqual(sig,d.run_signature(changed))
        args.eval_backend = 'transformer'
        self.assertEqual(d.run_signature(args),d.mrben_scoring().run_signature(args))
        for flags in [('--forward_temperature','nan'),('--forward_top_p','0'),
                      ('--forward_top_k','-1'),('--transformer_useless_token_percent','nan')]:
            with self.assertRaises(ValueError): args_for(*flags)

    def test_new_factory_and_reference_runtime_default(self):
        helper = object()
        base = types.SimpleNamespace(legacy=types.SimpleNamespace(load_transformers_forward_reference=lambda: helper))
        args = args_for()
        with patch.object(d.mrben_scoring(),'TransformerScorer',return_value=base) as factory:
            scorer = d.create_scorer(args)
        self.assertIsInstance(scorer,m.MultiSignalTransformerScorer)
        self.assertIs(scorer.helper,helper)
        self.assertIsNone(args.legacy_script_path)
        self.assertTrue(factory.call_args.args[0].legacy_script_path.endswith('3_best_of_n_via_phases_scores_qwen_vllm_multi_signal.py'))
        args.legacy_script_path = 'custom.py'
        with patch.object(d.mrben_scoring(),'TransformerScorer',return_value=base) as factory:
            d.create_scorer(args)
        self.assertEqual(factory.call_args.args[0].legacy_script_path,'custom.py')

    def test_forward_uses_reference_all_tokens_and_restores_hooks(self):
        args = args_for()
        events = []
        class Tokenizer:
            def __call__(self,text,**kwargs):
                return types.SimpleNamespace(input_ids=[8] if text=='prompt' else [1,2,3], offset_mapping=[(0,1),(1,2),(2,3)])
            def encode(self,text,**kwargs): return [9]
        def forward(model,inputs,length,ids,settings,rows,use_compat_hooks):
            events.append((inputs.tolist(),length,ids,settings))
            return [-1.]*4,[.5]*4,[2.]*4
        helper = types.SimpleNamespace(build_prompt=lambda *args:'prompt',input_device=lambda model:'cpu',
            _install_chunked_attention=lambda *args:[],_restore_chunked_attention=lambda patches: events.append('restored'),
            _forward_signals_in_chunks=forward)
        torch = types.SimpleNamespace(tensor=lambda value,**kw:np.array(value),long='long',inference_mode=contextlib.nullcontext)
        model = types.SimpleNamespace(named_modules=lambda:[])
        arrays = m.forward_signals(helper,model,Tokenizer(),'question','a</think>tail',args,torch)
        self.assertEqual([len(a) for a in arrays],[3]*5)
        self.assertEqual(events[0][:3],([[8,1,2,3,9]],1,[1,2,3,9]))
        self.assertEqual(events[-1],'restored')
        args.max_scoring_length=4
        with self.assertRaisesRegex(ValueError,'not truncated'):
            m.forward_signals(helper,model,Tokenizer(),'q','text',args,torch)
        args.max_scoring_length=100
        with patch.object(helper,'_forward_signals_in_chunks',side_effect=RuntimeError('fail')):
            with self.assertRaises(RuntimeError): m.forward_signals(helper,model,Tokenizer(),'q','text',args,torch)
        self.assertEqual(events[-1],'restored')

    def test_pipeline_uses_unchanged_output_metrics_and_cache(self):
        # Reuse the existing end-to-end schema assertions, including sampled
        # cache restoration, first-failure threshold and original metric values.
        import importlib.util
        path = Path(__file__).with_name('test_discriminative.py')
        spec = importlib.util.spec_from_file_location('_delta_existing_tests',path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        original = module.args_for
        def multi_args(*extra):
            args = original(*extra)
            args.eval_backend = 'transformer_multi_signal'
            return args
        def dispatch(args):
            return d.mrben_scoring().create_scorer(args)
        with patch.object(module,'args_for',side_effect=multi_args), patch.object(d,'create_scorer',side_effect=dispatch):
            module.PipelineTests('test_full_pipeline_schema_paths_metrics_cache_and_configuration').test_full_pipeline_schema_paths_metrics_cache_and_configuration()

    def test_score_preserves_feature_normalization_and_value_forward(self):
        class Tensor:
            def __init__(self,array): self.array = np.array(array)
            def unsqueeze(self,axis): return Tensor(np.expand_dims(self.array,axis))
            def to(self,device): return self
            def __getitem__(self,index): return Tensor(self.array[index])
            def detach(self): return self
            def cpu(self): return self
            def tolist(self): return self.array.tolist()
        observed = {}
        def features(legacy,prepared,transformer_type):
            observed['records'] = prepared['steps']
            observed['type'] = transformer_type
            return np.array([[.4,0.,0.,.5],[.3,0.,0.,1.]],dtype=np.float32)
        def value_forward(tensor,attention_mask):
            observed['features'] = tensor.array
            observed['mask'] = attention_mask
            return Tensor([[.8,.2]])
        scorer = m.MultiSignalTransformerScorer.__new__(m.MultiSignalTransformerScorer)
        scorer.args = args_for('--transformer_signal','gprob')
        scorer.helper = object()
        scorer.base = types.SimpleNamespace(confidence_model=object(),tokenizer=object(),
            torch=types.SimpleNamespace(from_numpy=Tensor,ones=lambda *shape,**kw:np.ones(shape,dtype=bool),
                                        bool=bool,inference_mode=contextlib.nullcontext),
            normalizer=types.SimpleNamespace(transform_one=lambda values:values*2),
            legacy=object(),transformer_type='causal',model=value_forward,device='cpu')
        arrays = ([(0,1),(1,2),(4,5),(5,6)],[-1.]*4,[.2,.8,.1,.9],[1.]*4,[None]*4)
        d.mrben_scoring().workspace_imports()
        with patch.object(m,'forward_signals',return_value=arrays) as forward, patch(
                'scripts.transformer_bon.value_features.build_value_features',side_effect=features):
            self.assertEqual(scorer.score('question',['ab','cd']),[.8,.2])
        self.assertEqual(forward.call_args.args[3:5],('question','ab\n\ncd'))
        self.assertAlmostEqual(observed['records'][0]['token_avg_confidence'],.4)
        self.assertAlmostEqual(observed['records'][1]['token_avg_confidence'],.3)
        self.assertEqual(observed['type'],'causal')
        self.assertEqual(observed['mask'].shape,(1,2))
        self.assertAlmostEqual(float(observed['features'][0,0,0]),.8,places=6)


if __name__ == '__main__':
    unittest.main()
