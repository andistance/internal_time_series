"""Check exact scope of the four standalone input-feature ablations.

Run in the normal training environment:
    python -m unittest discover -s tests -p test_ablation_4_feature_removal.py -v
"""
import ast
import copy
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford_dpfold.py"
NAMES = ["conf", "local_conf_std", "local_conf_slope", "normalized_position"]
VARIABLES = ["conf_i", "local_std_i", "local_slope_i", "normalized_position_i"]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sample(i):
    return {
        "sample_idx": i, "_line_idx": i, "problem": "problem " + str(i),
        "gold_answer": "1", "difficulty": 2., "is_correct": True,
        "_source_name": "source_1", "_source_file": "fixture.jsonl",
        "_source_line_idx": i, "_sample_uid": "uid" + str(i),
        "steps": [
            {"step": "step text", "first_token_index": j * 10,
             "token_avg_confidence": c,
             **({"step_prospective_correctness": ((i + j) % 9) / 8}
                if j != 1 else {})}
            for j, c in enumerate([.8, .2, .75, .6, .9])
        ],
    }


class StripDocs(ast.NodeTransformer):
    def visit_Constant(self, node):
        if isinstance(node.value, str):
            # Only dimensionality text is expected to change outside docstrings.
            node.value = node.value.replace("3D", "4D").replace("[num_steps, 3]", "[num_steps, 4]")
        return node

    def generic_visit(self, node):
        super().generic_visit(node)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                value = node.body[0].value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    node.body.pop(0)
        return node


class ExpectedAblation(ast.NodeTransformer):
    def __init__(self, index):
        self.index = index

    def visit_List(self, node):
        if all(isinstance(v, ast.Name) for v in node.elts) and [v.id for v in node.elts] == VARIABLES:
            del node.elts[self.index]
        elif all(isinstance(v, ast.Constant) for v in node.elts) and [v.value for v in node.elts] == NAMES:
            del node.elts[self.index]
        elif (len(node.elts) == 4 and isinstance(node.elts[0], ast.Constant)
              and node.elts[0].value == "conf_t"):
            del node.elts[self.index]
        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        defaults = dict(zip([a.arg for a in node.args.args[-len(node.args.defaults):]], node.args.defaults))
        if "input_dim" in defaults:
            assert defaults["input_dim"].value == 4
            defaults["input_dim"].value = 3
        return self.generic_visit(node)

    def visit_keyword(self, node):
        if node.arg == "input_dim":
            assert node.value.value == 4
            node.value.value = 3
        return self.generic_visit(node)

    def visit_Dict(self, node):
        for key, value in zip(node.keys, node.values):
            if isinstance(key, ast.Constant) and key.value == "input_dim":
                assert value.value == 4
                value.value = 3
        return self.generic_visit(node)


class FeatureRemovalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.base = load(SOURCE, "ablation4_reference")
        cls.variants = [
            load(ROOT / "ablation/ablation_4" / ("1_train_transformer_without_" + name + ".py"),
                 "ablation4_without_" + name)
            for name in NAMES
        ]

    def test_entire_program_changes_only_allowed_input_features_and_dimensions(self):
        original = ast.parse(SOURCE.read_text(encoding="utf8"))
        for index, module in enumerate(self.variants):
            with self.subTest(feature=NAMES[index]):
                expected = StripDocs().visit(ExpectedAblation(index).visit(copy.deepcopy(original)))
                actual = StripDocs().visit(ast.parse(Path(module.__file__).read_text(encoding="utf8")))
                self.assertEqual(ast.dump(expected), ast.dump(actual))

    def test_features_labels_metadata_and_rebuilt_filtered_sequences(self):
        for mode in ["causal", "bidirectional"]:
            for position in ["relative", "absolute"]:
                records = [sample(i) for i in range(3)]
                baseline, frame = self.base.build_trajectory_sequences(records, "problem", position, mode)
                for index, module in enumerate(self.variants):
                    with self.subTest(feature=NAMES[index], mode=mode, position=position):
                        sequences, actual_frame = module.build_trajectory_sequences(records, "problem", position, mode)
                        self.assertTrue(frame.equals(actual_frame))
                        keep = [j for j in range(4) if j != index]
                        for full, reduced in zip(baseline, sequences):
                            np.testing.assert_array_equal(reduced["x"], full["x"][:, keep])
                            np.testing.assert_array_equal(reduced["y"], full["y"])
                            np.testing.assert_array_equal(reduced["label_mask"], full["label_mask"])
                            self.assertEqual(reduced["step_meta"], full["step_meta"])
                            args = dict(confidence_gap_threshold=.3, short_step_token_threshold=11,
                                        position_mode=position, transformer_type=mode)
                            rebuilt_full, count = self.base.remove_short_low_confidence_steps_from_sequence(full, **args)
                            rebuilt, actual_count = module.remove_short_low_confidence_steps_from_sequence(reduced, **args)
                            self.assertEqual(count, 1)
                            self.assertEqual(actual_count, count)
                            np.testing.assert_array_equal(rebuilt["x"], rebuilt_full["x"][:, keep])
                            np.testing.assert_array_equal(rebuilt["y"], rebuilt_full["y"])
                            np.testing.assert_array_equal(rebuilt["label_mask"], rebuilt_full["label_mask"])
                            self.assertEqual(rebuilt["step_meta"], rebuilt_full["step_meta"])
                        normalizer = module.FeatureNormalizer()
                        full_normalizer = self.base.FeatureNormalizer()
                        normalizer.fit(sequences)
                        full_normalizer.fit(baseline)
                        self.assertEqual(normalizer.to_dict()["feature_names"], [NAMES[j] for j in keep])
                        np.testing.assert_array_equal(normalizer.mean, full_normalizer.mean[keep])
                        np.testing.assert_array_equal(normalizer.std, full_normalizer.std[keep])
                        for full, reduced in zip(baseline, sequences):
                            np.testing.assert_array_equal(normalizer.transform_one(reduced["x"]),
                                                          full_normalizer.transform_one(full["x"])[:, keep])

    def test_forward_backward_and_permutation_use_three_channels(self):
        for index, module in enumerate(self.variants):
            for mode in ["causal", "bidirectional"]:
                with self.subTest(feature=NAMES[index], mode=mode):
                    torch.manual_seed(42)
                    full = self.base.SmallTransformerEncoderValueModel(d_model=8, nhead=2, num_layers=1,
                                                                        dim_feedforward=16, dropout=0., transformer_type=mode)
                    reduced = module.SmallTransformerEncoderValueModel(d_model=8, nhead=2, num_layers=1,
                                                                        dim_feedforward=16, dropout=0., transformer_type=mode)
                    keep = [j for j in range(4) if j != index]
                    with torch.no_grad():
                        full.input_proj.weight[:, index] = 0
                    state = copy.deepcopy(full.state_dict())
                    state["input_proj.weight"] = state["input_proj.weight"][:, keep]
                    reduced.load_state_dict(state)
                    self.assertEqual(reduced.input_proj.in_features, 3)
                    self.assertEqual(self.base.count_parameters(full) - module.count_parameters(reduced), 8)
                    x = torch.randn(2, 5, 4)
                    mask = torch.tensor([[True] * 5, [True, True, True, False, False]])
                    full_prediction = full(x, mask)
                    prediction = reduced(x[:, :, keep], mask)
                    torch.testing.assert_close(prediction, full_prediction, rtol=1e-6, atol=1e-7)
                    prediction[mask].square().mean().backward()
                    self.assertTrue(torch.isfinite(reduced.input_proj.weight.grad).all())
                    sequences, _ = module.build_trajectory_sequences([sample(i) for i in range(3)], "problem", "relative", mode)
                    importance = module.compute_permutation_feature_importance(
                        reduced, sequences, torch.device("cpu"), 2, 0, 1, 42)
                    self.assertEqual(set(importance["feature"]), {NAMES[j] for j in keep})


if __name__ == "__main__":
    unittest.main(verbosity=2)
