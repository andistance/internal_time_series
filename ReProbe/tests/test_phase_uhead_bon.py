import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from bestofn_optimized.phase_uhead_bon import (
    build_nested_candidate_order,
    choose_by_score,
)
from bestofn_optimized.phase_uhead_distributed import resolve_gpu_groups
from bestofn_optimized.phase_uhead_io import (
    PROMPT_SUFFIX,
    aggregate_phase_scores,
    build_prompt,
    load_rollout_jobs,
    save_score_cache,
)


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


class DummyTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return "PROMPT"


class PhaseUHeadTests(unittest.TestCase):
    def make_files(self, root):
        summary = [
            {
                "sample_idx": 0,
                "sequence_idx": 0,
                "problem": "p",
                "full_output": "a\n\nb\n\nc",
                "gold_answer": "c",
                "is_correct": True,
                # The middle single-step range deliberately has no frontier 2.
                "phase_ranges": [[1, 1], [2, 2], [3, 3]],
                "metadata": {"calendar": True},
            }
        ]
        steps = [
            {
                "sample_idx": 0,
                "sequence_idx": 0,
                "problem": "p",
                "steps": [
                    {"step": "a", "first_token_index": 0, "phase_frontier": 2},
                    {"step": "b", "first_token_index": 1, "phase_frontier": 0},
                    {"step": "c", "first_token_index": 2, "phase_frontier": 2},
                ],
                "metadata": {"calendar": True},
            }
        ]
        summary_path = root / "summary.jsonl"
        steps_path = root / "steps.jsonl"
        write_jsonl(summary_path, summary)
        write_jsonl(steps_path, steps)
        return summary_path, steps_path

    def test_prompt_matches_confirmed_qwen_mode(self):
        tokenizer = DummyTokenizer()
        self.assertEqual(build_prompt("question", tokenizer), "PROMPT")
        messages, kwargs = tokenizer.calls[0]
        self.assertEqual(messages[0]["content"], "question" + PROMPT_SUFFIX)
        self.assertTrue(kwargs["enable_thinking"])
        self.assertTrue(kwargs["add_generation_prompt"])

    def test_frontier_two_is_authoritative_and_metadata_survives(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            summary, steps = self.make_files(Path(directory))
            jobs = load_rollout_jobs(summary, steps)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].phase_end_indices, [0, 2])
        self.assertEqual(jobs[0].phase_ranges, [[1, 1], [3, 3]])
        self.assertTrue(jobs[0].summary_record["metadata"]["calendar"])

    def test_all_four_aggregations(self):
        result = aggregate_phase_scores([0.5, 0.25, 0.75])
        self.assertAlmostEqual(result["product_score"], 0.09375)
        self.assertAlmostEqual(result["min_score"], 0.25)
        self.assertAlmostEqual(result["mean_score"], 0.5)
        self.assertAlmostEqual(result["last_score"], 0.75)

    def test_nested_candidate_subsets(self):
        records = {0: {i: {"sequence_idx": i} for i in range(8)}}
        order = build_nested_candidate_order(records, [0], 8, random.Random(42))[0]
        one = {idx for idx, _ in order[:1]}
        two = {idx for idx, _ in order[:2]}
        four = {idx for idx, _ in order[:4]}
        eight = {idx for idx, _ in order[:8]}
        self.assertTrue(one < two < four < eight)

    def test_higher_quality_is_selected(self):
        candidates = [
            (0, {"valid_for_selection": True, "mean_score": 0.2}),
            (1, {"valid_for_selection": True, "mean_score": 0.8}),
        ]
        self.assertEqual(choose_by_score(candidates, "mean_score")[0], 1)

    def test_gpu_group_validation(self):
        self.assertEqual(resolve_gpu_groups("0,1;2,3", 2), ["0,1", "2,3"])
        with self.assertRaises(ValueError):
            resolve_gpu_groups("0,1;1,2", 2)

    def test_rollout_cache_is_keyed_independently(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            summary, steps = self.make_files(root)
            records = [json.loads(summary.read_text(encoding="utf-8").strip())]
            step_records = [json.loads(steps.read_text(encoding="utf-8").strip())]
            for sequence_idx in range(1, 6):
                new_summary = dict(records[0], sequence_idx=sequence_idx)
                new_steps = dict(step_records[0], sequence_idx=sequence_idx)
                records.append(new_summary)
                step_records.append(new_steps)
            write_jsonl(summary, records)
            write_jsonl(steps, step_records)
            jobs = load_rollout_jobs(summary, steps)
            args = SimpleNamespace(
                output_dir=str(root / "out"),
                model_path="model",
                uhead_path="uhead",
                dtype="auto",
                cache_dtype="float16",
                max_length=100,
                attention_query_chunk_size=8,
                logit_chunk_size=4,
            )
            # Save only rollout 5.  Presence of that cache must not imply that
            # rollouts 0..4 are complete.
            save_score_cache(
                args.output_dir,
                jobs[5],
                args,
                {
                    "status": "success",
                    "step_logits": [0.0, 0.0, 0.0],
                    "step_uncertainties": [0.5, 0.5, 0.5],
                    "step_quality_scores": [0.5, 0.5, 0.5],
                    "phase_scores": [0.5, 0.5],
                },
            )
            cached_files = list((root / "out" / "_reprobe_cache" / "scores").glob("*.json"))
            self.assertEqual([path.stem for path in cached_files], [jobs[5].cache_stem])


if __name__ == "__main__":
    unittest.main()

