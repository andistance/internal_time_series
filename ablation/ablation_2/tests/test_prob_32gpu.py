"""Plans, original multi-signal data construction and prob benchmark checks."""
import argparse
import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ablation.ablation_2.run_prob_32gpu import (
    configuration, evaluation_commands, train_command, forward_commands, merge_forward_outputs, merged_signal_paths,
)
from ablation.ablation_2.signals import token_pieces_from_ids, step_confidences_fast


class ParsingComplete(Exception):
    pass


class PlanTests(unittest.TestCase):
    def test_all_32_gpus_once_and_batch_one(self):
        args = configuration(["--dry_run"])
        jobs = evaluation_commands(args)
        self.assertEqual([int(gpu) for job in jobs for gpu in job["gpus"]], list(range(32)))
        self.assertEqual(len(jobs), 7)
        for job in jobs:
            command = job["command"]
            prefix = "bon_" if job["dataset"] not in ("aime","math","calendar","meeting") else ""
            self.assertEqual(command[command.index("--"+prefix+"tensor_parallel_size")+1], "1")
            self.assertEqual(command[command.index("--"+prefix+"num_segments")+1], "12")
            self.assertEqual(command[command.index("--"+prefix+"max_tokens")+1], "40960")
        command = train_command(args)
        self.assertEqual(command[command.index("--batch_size")+1], "1")
        self.assertEqual(command[command.index("--max_len")+1], "40960")

    def test_benchmark_command_lines_parse(self):
        args = configuration(["--dry_run"])
        from ablation.ablation_2.transformer_bon_ablation_2.cli import add_multi_signal_arguments
        original_parse = argparse.ArgumentParser.parse_args
        def capture(parser, argv=None, namespace=None):
            original_parse(parser, argv, namespace)
            raise ParsingComplete()
        for job in evaluation_commands(args):
            argv = job["command"][3:]
            if job["dataset"] in ("aime", "math"):
                runtime = importlib.import_module("ablation.ablation_2.transformer_bon_ablation_2.runtime_prob")
                with patch("sys.argv", ["test", *argv]), patch.object(argparse.ArgumentParser, "parse_args", capture):
                    with self.assertRaises(ParsingComplete):
                        runtime.parse_args()
            elif job["dataset"] in ("calendar", "meeting"):
                wrapper = importlib.import_module("NaturalPlan.run_transformer_bon_ablation_2_multi_signal")
                options, remaining = wrapper._parse_launcher_args(argv)
                runtime = importlib.import_module("NaturalPlan.bon_runner_"+job["dataset"])
                with patch.object(argparse.ArgumentParser, "parse_args", capture):
                    with self.assertRaises(ParsingComplete):
                        runtime.run_bon(options.benchmark, "unused", argv=remaining)
            else:
                name = "GPQA.baselines.run_transformer_bon" if job["dataset"] == "gpqa_diamond" else "BBH.run_transformer_bon"
                parser = importlib.import_module(name).build_parser()
                add_multi_signal_arguments(parser, prefix="bon_")
                parser.parse_args(argv)

    def test_all_three_signals_merge_in_source_shard_order(self):
        import gzip
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for shard in range(5):
                folder = root / f"shard{shard}_total40"
                folder.mkdir()
                for signal in ("prob", "logit", "entropy"):
                    with gzip.open(folder / f"tokens_labeled_{signal}.jsonl.gz", "wt", encoding="utf-8") as handle:
                        for local in range(2):
                            handle.write(json.dumps(dict(schema="token_phase_v1", signal=signal,
                                source_row=local, sample_idx=shard*2+local, token_values=[.2,.3]))+"\n")
            args = SimpleNamespace(token_data=root / "tokens_labeled_1-5040_prob.jsonl.gz")
            merge_forward_outputs(args, expected_per_shard=2)
            for signal, path in merged_signal_paths(args).items():
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    records = [json.loads(line) for line in handle]
                self.assertEqual([row["sample_idx"] for row in records], list(range(10)))
                self.assertEqual({row["signal"] for row in records}, {signal})

    def test_forward_uses_original_script_on_all_gpus(self):
        args = configuration(["--dry_run"])
        jobs = forward_commands(args)
        self.assertEqual(len(jobs), 5)
        self.assertEqual([int(gpu) for job in jobs for gpu in job["gpus"]], list(range(32)))
        original = importlib.import_module("ablation.ablation_2.1_forward_token_multi_signal")
        parse = argparse.ArgumentParser.parse_args
        for job in jobs:
            command = job["command"]
            self.assertTrue(command[2].endswith("1_forward_token_multi_signal.py"))
            self.assertEqual(command[command.index("--tensor_parallel_size")+1], "1")
            self.assertIn("--gzip", command)
            def capture(parser, argv=None, namespace=None):
                parse(parser, argv, namespace)
                raise ParsingComplete()
            with patch("sys.argv", ["test", *command[3:]]), patch.object(argparse.ArgumentParser, "parse_args", capture):
                with self.assertRaises(ParsingComplete):
                    original.main()

    def test_prob_service_uses_original_entropy_cache_path(self):
        from ablation.ablation_2.transformer_bon_ablation_2.service import TokenBestOfNConfig, make_token_service, TokenProbBestOfNService
        from scripts.transformer_bon.engine import BestOfNService
        config = TokenBestOfNConfig(model_path="unused", checkpoint_path="unused", n=8, enable_thinking=True)
        service = make_token_service(config)
        self.assertIsInstance(service, TokenProbBestOfNService)
        self.assertIs(service._prepare_with_entropy_model, BestOfNService._prepare_with_entropy_model)
        self.assertTrue(service.config.legacy_script_path.endswith("legacy_prob.py"))
        service.close()

    def test_linear_decoder_and_step_confidences_match_original(self):
        from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
        from transformers import PreTrainedTokenizerFast
        tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.train_from_iterator(["a proof\n\n计算 π and ∑ x_i\n\n\\boxed{42}"],
            trainers.BpeTrainer(vocab_size=260, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                special_tokens=["[UNK]", "<eos>"]))
        wrapper = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", eos_token="<eos>")
        text = "a proof\n\n计算 π and ∑ x_i\n\n\\boxed{42}"
        ids = wrapper.encode(text, add_special_tokens=False) + [wrapper.eos_token_id]
        original = importlib.import_module("scripts.3_best_of_n_via_phases_scores_qwen")
        old_text, old_pieces = original.build_token_pieces_with_char_spans(ids, wrapper)
        new_text, new_pieces = token_pieces_from_ids(ids, wrapper)
        self.assertEqual(old_text, new_text)
        self.assertEqual([(p["char_start"],p["char_end"]) for p in old_pieces],
                         [(p["char_start"],p["char_end"]) for p in new_pieces])
        logprobs = [-.1*(i%3+1) for i in range(len(ids))]
        self.assertEqual(original.compute_step_confidences(old_text, old_pieces, logprobs),
                         step_confidences_fast(new_text, new_pieces, logprobs))

    def test_native_prob_cache_to_token_prepared_without_model_forward(self):
        from ablation.ablation_2.transformer_bon_ablation_2.service import TokenBestOfNConfig, make_token_service
        from scripts.transformer_bon.entropy_cache import build_token_entropy_record
        from scripts.transformer_bon.models import BestOfNRequest
        from scripts.transformer_bon.prepared_index import PreparedIndex
        runtime = importlib.import_module("ablation.ablation_2.transformer_bon_ablation_2.runtime_prob")
        class IdentityTokenizer:
            def decode(self, ids, **kw):
                return "".join(chr(x) for x in ids)
        config = TokenBestOfNConfig(model_path="offline-cache", checkpoint_path="unused", n=1,
            enable_thinking=True, value_device="cpu", num_segments=2, entropy_threshold=.8)
        service = make_token_service(config)
        request = BestOfNRequest("r", "s", "question", raw_prompt="question")
        args = service.config.legacy_args()
        text = "a\n\nbb"
        row = dict(status="ok", request_id="r", sample_idx=0, sequence_idx=0, problem="question",
            full_output=text, prompt_token_ids=[1], response_token_ids=list(map(ord,text)),
            token_logprobs=[-.2]*len(text), finish_reason="stop")
        cache = build_token_entropy_record(row, [.1]*len(text), args)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / ".bon_token_entropies.jsonl").write_text(json.dumps(cache)+"\n", encoding="utf-8")
            index = PreparedIndex()
            with patch.object(runtime, "load_tokenizer_without_vllm", return_value=IdentityTokenizer()), \
                    patch.object(runtime, "load_entropy_model", side_effect=AssertionError("unnecessary model forward")):
                service._run_cached_phase_stages(runtime, args, {"r":{0:row}}, directory / ".bon_prepared.jsonl",
                    [request], set(), None, None, prepared_index=index)
            prepared = index["r"][0]
            self.assertEqual(prepared["state_granularity"], "token")
            self.assertEqual([step["_token_end_index"] for step in prepared["steps"]], [1,5])
            np.testing.assert_allclose(prepared["token_values"], np.exp(-.2))
            self.assertEqual(runtime.build_value_features(prepared, "causal").shape, (5,4))
        service.close()


if __name__ == "__main__":
    unittest.main()
