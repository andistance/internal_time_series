from __future__ import annotations

import json
import os
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from scripts.transformer_bon.engine import (
    BestOfNService,
    _IncrementalStageWriter,
    _stage_records_index,
)
from scripts.transformer_bon.models import BestOfNRequest

from .config import MultiSignalBestOfNConfig


def _label(percent: float) -> str:
    value = float(percent)
    if value.is_integer():
        return str(int(value))
    return str(value).replace(".", "p")


def combo_suffix(signal: str, percent: float) -> str:
    return f"_{signal}" if float(percent) == 0.0 else f"_{signal}_{_label(percent)}pt"


class MultiSignalBestOfNService(BestOfNService):
    """Best-of-N service using all three token signals in one forward pass.

    The inherited service still owns request scheduling, durable generation
    staging, scoring-model loading, and result construction.  This subclass
    changes only the generation record and entropy stage: the reference
    Transformers forward helper computes logit/probability/entropy and the
    attention row once, then all requested signal/percentage prepared files are
    emitted.  The selected combination is passed to the inherited value-model
    scorer.
    """

    def __init__(self, config: MultiSignalBestOfNConfig) -> None:
        super().__init__(config)
        self.config = config
        self._active_staging_dir: Optional[Path] = None
        self._active_expected_keys: set[tuple[str, int]] = set()

    def _request_sample(self, request: BestOfNRequest) -> Dict[str, Any]:
        return {
            "problem": request.task_text,
            "answer": request.gold_answer,
            "difficulty": request.metadata.get("difficulty"),
            "unique_id": request.sample_id,
        }

    def _generation_record(
        self,
        legacy: Any,
        request_output: Any,
        output: Any,
        tokenizer: Any,
        prompt: str,
        request: BestOfNRequest,
        sequence_idx: int,
    ) -> Dict[str, Any]:
        """Use the multi-signal script's entropy-aware vLLM record builder."""
        return legacy.build_generation_record(
            request_output=request_output,
            output=output,
            tokenizer=tokenizer,
            prompt=prompt,
            sample_idx=int(request.metadata.get("sample_idx", 0)),
            sequence_idx=int(sequence_idx),
            sample=self._request_sample(request),
        ) | {"request_id": request.request_id}

    def _generate_jobs_with_llm(
        self,
        legacy: Any,
        llm: Any,
        tokenizer: Any,
        jobs: Sequence[Any],
        args: Any,
        prompt_cache: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        # The sampler patch adds exact full-vocabulary entropy to each vLLM
        # logprob row before generation starts.  It is installed per worker and
        # is harmless when the worker has already installed it.
        installer = getattr(legacy, "install_vllm084_multi_signal_patch", None)
        if callable(installer):
            installer()
        return super()._generate_jobs_with_llm(
            legacy, llm, tokenizer, jobs, args, prompt_cache
        )

    def _combo_path(self, combo: tuple[str, float]) -> Optional[Path]:
        if self._active_staging_dir is None:
            return None
        signal, percent = combo
        return self._active_staging_dir / f".prepared_tmp{combo_suffix(signal, percent)}.jsonl"

    @staticmethod
    def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    @staticmethod
    def _existing_combo_keys(path: Optional[Path]) -> set[tuple[str, int]]:
        if path is None or not path.exists():
            return set()
        keys: set[tuple[str, int]] = set()
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                keys.add((str(record.get("request_id", "")), int(record["sequence_idx"])))
        return keys

    def _selected_combo_records(
        self,
        path: Path,
        generation_index: Dict[str, Dict[int, Dict[str, Any]]],
    ) -> Dict[tuple[str, int], Dict[str, Any]]:
        """Index the selected plain prepared file by request/rollout.

        Older interrupted multi-signal files can lack ``request_id`` because
        the legacy DP worker originally keyed records by ``sample_idx``.  Use
        the completed generation stage to recover that link without running a
        model forward again.
        """

        by_sample_key: Dict[tuple[int, int], str] = {}
        for request_id, records_by_index in generation_index.items():
            for sequence_idx, generation_record in records_by_index.items():
                sample_idx = generation_record.get("sample_idx")
                if sample_idx is None:
                    continue
                by_sample_key[(int(sample_idx), int(sequence_idx))] = request_id

        selected_signal = self.config.transformer_signal
        selected_percent = float(self.config.transformer_useless_token_percent)
        indexed: Dict[tuple[str, int], Dict[str, Any]] = {}
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid selected prepared JSONL at {path}:{line_number}"
                    ) from error
                if not isinstance(entry, dict):
                    raise ValueError(
                        f"Invalid selected prepared record at {path}:{line_number}"
                    )
                record = entry.get("record", entry)
                if not isinstance(record, dict) or "sequence_idx" not in record:
                    raise ValueError(
                        f"Invalid selected prepared record at {path}:{line_number}"
                    )
                sequence_idx = int(record["sequence_idx"])
                request_id_value = record.get("request_id", entry.get("request_id"))
                request_id = str(request_id_value) if request_id_value is not None else ""
                if (request_id, sequence_idx) not in self._active_expected_keys:
                    sample_idx = record.get("sample_idx")
                    if sample_idx is not None:
                        request_id = by_sample_key.get(
                            (int(sample_idx), sequence_idx), request_id
                        )
                key = (request_id, sequence_idx)
                if key not in self._active_expected_keys:
                    continue
                normalized = dict(record)
                normalized["request_id"] = request_id
                normalized.setdefault("confidence_signal", selected_signal)
                normalized.setdefault("useless_token_percent", selected_percent)
                indexed[key] = normalized
        return indexed

    def _restore_selected_prepared_stage(
        self,
        generation_path: Path,
        prepared_path: Path,
    ) -> bool:
        """Make a complete selected combo immediately usable by stage three.

        Multi-signal forward writes one plain ``.prepared_tmp_*`` file per
        combination, while the shared scorer consumes a namespaced
        ``.bon_prepared_*`` stage file.  If generation and the selected plain
        file are complete for every active rollout, copy only missing selected
        records into the scorer stage.  Missing unselected combinations must
        not force another Transformers forward in this case.
        """

        expected = self._active_expected_keys
        if not expected or not generation_path.exists():
            return False
        generation_index = _stage_records_index(generation_path)
        completed_generation = {
            (request_id, int(sequence_idx))
            for request_id, records_by_index in generation_index.items()
            for sequence_idx in records_by_index
            if 0 <= int(sequence_idx) < self.config.n
        }
        if not expected.issubset(completed_generation):
            return False

        selected_combo = (
            self.config.transformer_signal,
            float(self.config.transformer_useless_token_percent),
        )
        selected_path = self._combo_path(selected_combo)
        if selected_path is None or not selected_path.exists():
            return False
        selected_records = self._selected_combo_records(
            selected_path, generation_index
        )
        if not expected.issubset(selected_records):
            return False

        prepared_index = _stage_records_index(prepared_path)
        completed_prepared = {
            (request_id, int(sequence_idx))
            for request_id, records_by_index in prepared_index.items()
            for sequence_idx in records_by_index
            if 0 <= int(sequence_idx) < self.config.n
        }
        missing = sorted(expected.difference(completed_prepared))
        if missing:
            with _IncrementalStageWriter(
                prepared_path, self.config.staging_flush_records
            ) as writer:
                for key in missing:
                    writer.write_record(selected_records[key])
        print(
            "[resume] Selected multi-signal preparation is complete "
            f"({selected_path.name}); skip entropy/forward and continue scoring."
        )
        return True

    def _initialize_batch_staging(
        self,
        staging_dir: str | Path,
        *,
        resume: bool,
        overwrite: bool,
    ) -> Tuple[Path, Path]:
        """Use a selected-signal prepared stage while sharing generation data.

        The legacy service uses one fixed ``.bon_prepared.jsonl`` file.  That
        would make resuming a run with a different signal/percentage silently
        reuse the previous transformer's input.  Generation remains shared,
        while the selected prepared stage is namespaced by its combination.
        """
        directory = Path(staging_dir).expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=True)
        generation_path = directory / ".bon_generation.jsonl"
        prepared_path = directory / (
            f".bon_prepared{combo_suffix(self.config.transformer_signal, self.config.transformer_useless_token_percent)}.jsonl"
        )
        if resume and overwrite:
            raise ValueError("resume and overwrite are mutually exclusive")
        if overwrite:
            for path in (generation_path, prepared_path):
                if path.exists():
                    path.unlink()
        elif not resume and any(path.exists() for path in (generation_path, prepared_path)):
            raise FileExistsError(
                f"BoN staging data already exists in {directory}; use resume or overwrite"
            )
        elif resume:
            self._restore_selected_prepared_stage(generation_path, prepared_path)
        return generation_path, prepared_path

    def _prepare_with_entropy_model(
        self,
        legacy: Any,
        generation_records: Sequence[Dict[str, Any]],
        args: Any,
        tokenizer: Any,
        entropy_model: Any,
        on_record: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> List[Dict[str, Any]]:
        """Forward each rollout once and emit every signal/percentage combo."""
        helper = legacy.load_transformers_forward_reference()
        forward_args = legacy.make_transformers_forward_args(
            args, int(self.config.tensor_parallel_size)
        )
        selected_combo = (
            self.config.transformer_signal,
            float(self.config.transformer_useless_token_percent),
        )
        selected: List[Dict[str, Any]] = []
        existing = {
            combo: self._existing_combo_keys(self._combo_path(combo))
            for combo in self.config.signal_combinations
        }
        for generation_record in generation_records:
            key = (
                str(generation_record.get("request_id", "")),
                int(generation_record["sequence_idx"]),
            )
            bundle: Dict[tuple[str, float], Dict[str, Any]] = {}
            if generation_record.get("status") != "ok":
                for combo in self.config.signal_combinations:
                    prepared = legacy.build_prepared_error(
                        generation_record,
                        generation_record.get("error", "Generation failed"),
                    )
                    prepared["request_id"] = generation_record.get("request_id")
                    prepared["confidence_signal"] = combo[0]
                    prepared["useless_token_percent"] = float(combo[1])
                    bundle[combo] = prepared
            else:
                try:
                    bundle = legacy.build_transformer_prepared_bundle(
                        generation_record,
                        tokenizer,
                        entropy_model,
                        helper,
                        forward_args,
                        args,
                        self.config.signal_combinations,
                    )
                    for prepared in bundle.values():
                        prepared["request_id"] = generation_record.get("request_id")
                except Exception:
                    error = traceback.format_exc()
                    for combo in self.config.signal_combinations:
                        prepared = legacy.build_prepared_error(generation_record, error)
                        prepared["request_id"] = generation_record.get("request_id")
                        prepared["confidence_signal"] = combo[0]
                        prepared["useless_token_percent"] = float(combo[1])
                        bundle[combo] = prepared

            for combo in self.config.signal_combinations:
                prepared = bundle[combo]
                path = self._combo_path(combo)
                if key not in existing[combo] and path is not None:
                    self._append_jsonl(path, prepared)
                    existing[combo].add(key)
                if combo == selected_combo:
                    selected.append(prepared)
            if on_record is not None and selected and selected[-1]["sequence_idx"] == key[1]:
                on_record(selected[-1])
        return selected

    def generate_and_select_many(self, requests: Sequence[BestOfNRequest], *, staging_dir: str | Path,
                                 **kwargs: Any):
        request_list = list(requests)
        skipped = {
            str(value) for value in (kwargs.get("skip_request_ids") or set())
        }
        self._active_staging_dir = Path(staging_dir).expanduser().resolve()
        self._active_expected_keys = {
            (request.request_id, sequence_idx)
            for request in request_list
            if request.request_id not in skipped
            for sequence_idx in range(self.config.n)
        }
        # The base service knows only about ``.bon_prepared.jsonl``.  Remove
        # the additional signal files on an explicit overwrite as well, so a
        # previous run cannot leak records into a new combination.
        if kwargs.get("overwrite"):
            for path in self._active_staging_dir.glob(".prepared_tmp*.jsonl"):
                path.unlink()

        # ``BestOfNService`` uses a separate process pool for entropy whenever
        # GPU groups are configured.  That worker intentionally calls the
        # legacy single-signal function, so temporarily replace the scheduling
        # hook with a multi-signal equivalent.  Generation still uses the
        # configured DP workers; the forward model is loaded once in the
        # parent, which is both correct and safer than silently writing a
        # single-signal prepared file.
        import scripts.transformer_bon.engine as engine_module

        original_parallel_entropy = engine_module.run_parallel_entropy

        def multi_signal_entropy(args, records, gpu_groups, on_record=None):
            legacy = engine_module.load_legacy_module(self.config.legacy_script_path)
            # Reuse the reference script's DP/TP Transformers workers.  They
            # perform one forward pass per rollout and return the complete
            # three-signal bundle, rather than falling back to the base
            # service's single-signal entropy worker.
            generation_by_key = {
                (int(record["sample_idx"]), int(record["sequence_idx"])): record
                for record in records
            }
            prepared_by_combo = {}
            prepared_paths = {}
            for combo in self.config.signal_combinations:
                path = self._combo_path(combo)
                prepared_paths[combo] = str(path) if path is not None else ""
                prepared_by_combo[combo] = {}
                if path is not None and path.exists():
                    with path.open("r", encoding="utf-8") as handle:
                        for line in handle:
                            if not line.strip():
                                continue
                            item = json.loads(line)
                            prepared_by_combo[combo][
                                (int(item["sample_idx"]), int(item["sequence_idx"]))
                            ] = item
            args.gpus = ";".join(str(group) for group in gpu_groups)
            legacy.run_transformers_signal_preparation(
                args,
                generation_by_key,
                prepared_paths,
                prepared_by_combo,
            )
            # The legacy parallel worker keys records by ``sample_idx`` and
            # therefore does not copy the dataset request id.  Add it before
            # the files become the source of truth for a later resume.
            for combo, path_string in prepared_paths.items():
                path = Path(path_string)
                if not path.exists():
                    continue
                normalized: List[Dict[str, Any]] = []
                changed = False
                with path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        if not line.strip():
                            continue
                        item = json.loads(line)
                        key = (int(item["sample_idx"]), int(item["sequence_idx"]))
                        request_id = generation_by_key[key].get("request_id")
                        if item.get("request_id") != request_id:
                            item["request_id"] = request_id
                            changed = True
                        if item.get("confidence_signal") != combo[0]:
                            item["confidence_signal"] = combo[0]
                            changed = True
                        if float(item.get("useless_token_percent", combo[1])) != float(combo[1]):
                            item["useless_token_percent"] = float(combo[1])
                            changed = True
                        normalized.append(item)
                if changed:
                    temporary = path.with_name(path.name + ".rewrite_tmp")
                    with temporary.open("w", encoding="utf-8") as handle:
                        for item in normalized:
                            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(temporary, path)
            selected_combo = (
                self.config.transformer_signal,
                float(self.config.transformer_useless_token_percent),
            )
            selected: List[Dict[str, Any]] = []
            for record in records:
                key = (int(record["sample_idx"]), int(record["sequence_idx"]))
                prepared = dict(prepared_by_combo[selected_combo][key])
                prepared["request_id"] = record.get("request_id")
                prepared.setdefault("confidence_signal", selected_combo[0])
                prepared.setdefault("useless_token_percent", selected_combo[1])
                selected.append(prepared)
                if on_record is not None:
                    on_record(prepared)
            return selected

        engine_module.run_parallel_entropy = multi_signal_entropy
        try:
            yield from super().generate_and_select_many(
                request_list, staging_dir=staging_dir, **kwargs
            )
        finally:
            engine_module.run_parallel_entropy = original_parallel_entropy
            self._active_staging_dir = None
            self._active_expected_keys = set()

