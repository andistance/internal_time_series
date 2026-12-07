from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any, Callable


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.transformer_bon.models import BestOfNRequest

from lcb_runner.lm_styles import LMStyle


class LiveCodeBenchCodeGenerationAdapter:
    """Normalize official CodeGeneration problems without owning chat templates."""

    benchmark_name = "livecodebench"

    def __init__(self, release_version: str, *, raw_prompt: bool = False) -> None:
        self.release_version = release_version
        self.raw_prompt = raw_prompt

    @staticmethod
    def _stable_sample_index(question_id: str) -> int:
        digest = hashlib.sha256(question_id.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], byteorder="big", signed=False)

    @staticmethod
    def _raw_from_messages(messages: list[dict[str, str]]) -> str:
        transcript = "\n\n".join(
            f"[{message['role'].upper()}]\n{message['content']}"
            for message in messages
        )
        return transcript + "\n\n[ASSISTANT]\n"

    def build_request(
        self,
        problem: Any,
        format_prompt: Callable,
    ) -> BestOfNRequest:
        messages = format_prompt(problem, LMStyle.OpenAIChat)
        if not isinstance(messages, list) or not all(
            isinstance(message, dict) for message in messages
        ):
            raise TypeError(
                "LiveCodeBench BoN requires the official semantic chat messages"
            )

        question_id = str(problem.question_id)
        metadata = {
            "benchmark": self.benchmark_name,
            "scenario": "codegeneration",
            "sample_idx": self._stable_sample_index(question_id),
            "question_id": question_id,
            "question_title": problem.question_title,
            "platform": problem.platform.value,
            "contest_id": problem.contest_id,
            "contest_date": problem.contest_date.isoformat(),
            "difficulty": problem.difficulty.value,
            "release_version": self.release_version,
            "starter_code": problem.starter_code,
        }
        prompt_kwargs = (
            {"raw_prompt": self._raw_from_messages(messages)}
            if self.raw_prompt
            else {"messages": messages}
        )
        return BestOfNRequest(
            request_id=f"livecodebench:codegeneration:{question_id}",
            sample_id=question_id,
            task_text=problem.question_content,
            gold_answer=None,
            metadata=metadata,
            **prompt_kwargs,
        )
