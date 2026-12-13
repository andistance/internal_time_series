"""CPU correctness tests; no model downloads or live vLLM generation."""
from __future__ import annotations

import copy
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ablation.ablation_2 import attention
from ablation.ablation_2.schema import features, training_record, validate, step_token_ends
from ablation.ablation_2.signals import forward, reference

ROOT = Path(__file__).resolve().parents[3]


class CharacterTokenizer:
    """Small deterministic tokenizer for exact token/character boundary tests."""
    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=[ord(x) % 16 for x in text], offset_mapping=[(i, i+1) for i in range(len(text))])

    def decode(self, ids, **kwargs):
        return "".join(chr(x) for x in ids)

    def apply_chat_template(self, *args, **kwargs):
        return "prompt"


class TokenTests(unittest.TestCase):
    def test_vector_features_match_scalar_reference(self):
        original = importlib.import_module("scripts.1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford_tp")
        for n in (1, 2, 3, 17):
            a = np.random.default_rng(n).normal(size=n).tolist()
            for mode in ("causal", "bidirectional"):
                x = features(a, mode)
                for i in range(n):
                    std, slope = original.compute_local_std_and_slope(a, i, mode)
                    np.testing.assert_allclose(x[i, :3], [a[i], std, slope], atol=1e-6)
                np.testing.assert_allclose(x[:, 3], np.arange(1, n+1) / n)

    def test_sparse_labels_and_delimiters(self):
        text = "a\n\nbb\n\nccc"
        pieces = [dict(char_start=i, char_end=i+1) for i in range(len(text))]
        steps = [dict(step="a", step_prospective_correctness=0.), dict(step="bb"),
                 dict(step="ccc", step_prospective_correctness=.875)]
        self.assertEqual(step_token_ends(text, steps, pieces), [1, 5, 10])
        record = training_record({}, dict(sample_idx=0, steps=steps), "entropy", [2.] * len(text), pieces, text)
        self.assertEqual([r["token_index"] for r in record["labels"]], [0, 9])
        self.assertEqual([r["value"] for r in record["labels"]], [0., .875])
        validate(record)
        record["labels"].append(dict(token_index=0, step_idx=1, value=1.))
        with self.assertRaises(ValueError):
            validate(record)

    def test_cross_boundary_token(self):
        # A token crossing the final character of a step is included; following
        # delimiter-only tokens are excluded from supervision.
        pieces = [dict(char_start=0, char_end=2), dict(char_start=2, char_end=3), dict(char_start=3, char_end=4)]
        self.assertEqual(step_token_ends("a\n\nb", [dict(step="a"), dict(step="b")], pieces), [1, 3])

    def test_sdpa_outputs_and_gradients(self):
        original = importlib.import_module("scripts.1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford_tp")
        torch.manual_seed(10)
        for mode in ("causal", "bidirectional"):
            dense = original.SmallTransformerEncoderValueModel(d_model=8, nhead=2, num_layers=2, dim_feedforward=16, dropout=0., transformer_type=mode)
            fast = copy.deepcopy(dense)
            fast.forward = attention.regression_forward.__get__(fast)
            x = torch.randn(2, 7, 4)
            mask = torch.tensor([[1]*7, [1]*4+[0]*3], dtype=torch.bool)
            a, b = dense(x, mask), fast(x, mask)
            torch.testing.assert_close(a[mask], b[mask], atol=2e-6, rtol=2e-5)
            a[mask].sum().backward()
            b[mask].sum().backward()
            for p, q in zip(dense.parameters(), fast.parameters()):
                torch.testing.assert_close(p.grad, q.grad, atol=4e-6, rtol=5e-5)

    def test_reference_signal_values_and_one_backbone_forward(self):
        tokenizer = CharacterTokenizer()
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(16, 4)
                self.lm_head = torch.nn.Linear(4, 16)
                self.calls = 0
            def get_input_embeddings(self):
                return self.embed
        model = Model()
        def backbone(inp, **kwargs):
            model.calls += 1
            return SimpleNamespace(last_hidden_state=model.embed(inp))
        args = SimpleNamespace(enable_thinking=True, prompt_format="qwen", logit_chunk_size=2,
                               temperature=.7, top_p=1., top_k=0)
        record = dict(problem="x", full_output="abcd", prompt_token_ids=[1, 2])
        helper = reference()
        with patch.object(helper, "_backbone_and_lm_head", return_value=(backbone, model.lm_head)):
            arrays, _, ids = forward(record, tokenizer, model, args)
        self.assertEqual(model.calls, 1)
        with torch.no_grad():
            logits = model.lm_head(model.embed(torch.tensor([2]+ids[:-1])))
            lgs, _, ent = helper.sampling_signals_from_logits(logits, ids, .7, 1., 0)
            np.testing.assert_allclose(arrays["logit"], lgs, rtol=2e-6, atol=2e-6)
            np.testing.assert_allclose(arrays["entropy"], ent, rtol=2e-6, atol=2e-6)
            raw = logits.softmax(-1).gather(-1, torch.tensor(ids)[:, None]).squeeze(-1)
            np.testing.assert_allclose(arrays["prob"], raw, rtol=1e-6)

    def test_tensor_parallel_attention_without_dense_mask(self):
        original = importlib.import_module("scripts.1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford_tp")
        torch.manual_seed(11)
        dense = original.SmallTransformerEncoderValueModel(d_model=8, nhead=2, num_layers=1,
            dim_feedforward=16, dropout=0., transformer_type="causal")
        parallel = original.TensorParallelValueModel(copy.deepcopy(dense), ["cpu", "cpu"])
        for layer in parallel.layers:
            layer.attention.forward = attention.tp_attention_forward.__get__(layer.attention)
        x = torch.randn(2, 7, 4)
        mask = torch.tensor([[1]*7, [1]*4+[0]*3], dtype=torch.bool)
        a, b = dense(x, mask), parallel(x, mask)
        torch.testing.assert_close(a[mask], b[mask], atol=2e-6, rtol=2e-5)
        a[mask].sum().backward()
        b[mask].sum().backward()
        gradients = parallel.dense_tensors(gradients=True)
        for name, parameter in dense.named_parameters():
            torch.testing.assert_close(parameter.grad, gradients[name], atol=4e-6, rtol=5e-5)

    def test_runtime_phase_scores_use_token_endpoints(self):
        runtime = importlib.import_module("ablation.ablation_2.transformer_bon_ablation_2.runtime_prob")
        steps = [dict(step="a", _token_end_index=2), dict(step="b", _token_end_index=5)]
        scores, agg = runtime.attach_phase_scores_to_steps(steps, [[1,1],[2,2]], [.1,.8,.2,.3,.4])
        np.testing.assert_allclose(scores, [.8,.4])
        self.assertAlmostEqual(agg["product_score"], .32)
        self.assertEqual(steps[0]["trajectory_model_step_score"], .8)
        self.assertNotIn("_token_end_index", steps[0])
        with self.assertRaises(ValueError):
            runtime.build_value_features(dict(steps=[]), "causal")

    def test_file_path_runtime_bridges(self):
        from scripts.transformer_bon.legacy import load_legacy_module
        stub = ModuleType("vllm")
        stub.LLM = stub.SamplingParams = object
        with patch.dict(sys.modules, {"vllm": stub}):
            for name in ("prob", "multi"):
                runtime = importlib.import_module(f"ablation.ablation_2.transformer_bon_ablation_2.runtime_{name}")
                loaded = load_legacy_module(runtime.__file__)
                self.assertIs(loaded.build_value_features, runtime.build_value_features)
                self.assertIs(loaded.transformer_forward_worker if name == "multi" else loaded.entropy_tp_worker,
                              runtime.transformer_forward_worker if name == "multi" else runtime.entropy_tp_worker)

    def test_checkpoint_reload_for_three_heads(self):
        # Training smoke jobs generate these real checkpoints. The vLLM stub
        # permits importing its *offline* scoring helpers on CPU; no generation
        # or vLLM compatibility is claimed by this test.
        stub = ModuleType("vllm")
        stub.LLM = stub.SamplingParams = object
        with patch.dict(sys.modules, {"vllm": stub}):
            runtime = importlib.import_module("ablation.ablation_2.transformer_bon_ablation_2.runtime_multi")
        for task, signal in (("regression", "prob"), ("scalar", "entropy"), ("binary", "logit")):
            path = ROOT / "tmp/ablation2_smoke" / task / "best_model.pt"
            if not path.exists():
                self.skipTest("Run the three smoke training jobs first")
            args = SimpleNamespace(checkpoint_path=str(path), training_metrics_json=None, transformer_signal=signal,
                                   transformer_type="auto", fold_index=None, value_device="cpu")
            model, _, _, _ = runtime.load_value_components(args)
            with torch.no_grad():
                value = model(torch.randn(1, 12, 4), torch.ones(1,12,dtype=torch.bool))
            self.assertEqual(tuple(value.shape), (1,12))
            self.assertTrue(bool(((value>=0)&(value<=1)).all()))

    def test_three_heads_through_real_bon_scoring_service(self):
        stub = ModuleType("vllm")
        stub.LLM = stub.SamplingParams = object
        with patch.dict(sys.modules, {"vllm": stub}):
            runtime = importlib.import_module("ablation.ablation_2.transformer_bon_ablation_2.runtime_multi")
        from ablation.ablation_2.transformer_bon_ablation_2.service import TokenBestOfNConfig, TokenBestOfNService
        from scripts.transformer_bon.models import BestOfNRequest
        for task, signal in (("regression", "prob"), ("scalar", "entropy"), ("binary", "logit")):
            checkpoint = ROOT / "tmp/ablation2_smoke" / task / "best_model.pt"
            if not checkpoint.exists():
                self.skipTest("Run the smoke training jobs first")
            config = TokenBestOfNConfig(model_path="offline-test", checkpoint_path=str(checkpoint), n=2,
                transformer_signal=signal, transformer_type="auto", value_device="cpu", scoring_batch_size=2,
                enable_thinking=True)
            service = TokenBestOfNService(config)
            request = BestOfNRequest("r", "s", "question", raw_prompt="question")
            prepared = []
            for i in range(2):
                text = "a\n\nbb\n\nc"
                pieces = [dict(token_index=j, char_start=j, char_end=j+1) for j in range(len(text))]
                base = dict(record=dict(status="ok", sample_idx=0, sequence_idx=i, request_id="r"),
                            full_output=text, response_token_ids=list(range(len(text))), token_pieces=pieces,
                            token_probs=[.7 + i*.1]*len(text), token_logits=[-.3-i*.1]*len(text),
                            token_entropies=[1.5+i*.1]*len(text), token_attention_scores=[None]*len(text))
                args = SimpleNamespace(phase_partition_algorithm="original", num_segments=2, entropy_threshold=1.2,
                                       no_save_token_entropies=True)
                record = runtime.build_transformer_prepared_record(base, args, signal, 0.)
                record["request_id"] = "r"
                prepared.append(record)
            candidates = service._score(runtime, request, prepared, config.legacy_args())
            self.assertEqual(len(candidates), 2)
            self.assertEqual(len(candidates[0].steps_record["steps"]), 3)
            self.assertEqual(len(candidates[0].summary_record["phase_scores"]), 2)
            result = service._result_from_candidates(request, candidates, require_valid_selection=True)
            self.assertEqual(result.selected_score, max(c.score for c in candidates))
            self.assertNotIn("token_values", candidates[0].summary_record)
            for step in candidates[0].steps_record["steps"]:
                self.assertNotIn("_token_end_index", step)
            service.close()


if __name__ == "__main__":
    unittest.main()
