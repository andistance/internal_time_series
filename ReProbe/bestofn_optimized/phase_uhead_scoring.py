"""Apply a ReProbe UHead to rollout-level cached token features."""

from __future__ import annotations

import argparse
import gc
import math
import os
from types import SimpleNamespace
from typing import Any, List, Mapping

from bestofn_optimized.phase_uhead_io import (
    RolloutJob,
    aggregate_phase_scores,
    load_forward_cache,
    save_score_cache,
)


def _load_uhead_without_base_weights(args: Any):
    """Construct the head with a config-only base-model adapter.

    Feature extractors need the base model's dimensions while the UHead is
    being constructed, but scoring cached features does not need base-model
    parameters or an lm_head.
    """
    from transformers import AutoConfig
    from luh import AutoUncertaintyHead

    config = AutoConfig.from_pretrained(
        args.model_path, trust_remote_code=bool(args.trust_remote_code)
    )
    adapter = SimpleNamespace(config=config, lm_head=None)
    head = AutoUncertaintyHead.from_pretrained(args.uhead_path, adapter)
    head.eval()
    return head


def _head_logits(
    head,
    features,
    attention_mask,
    claims,
    claim_batch_size: int,
    attention_query_chunk_size: int,
):
    import torch

    class_name = head.__class__.__name__
    if class_name == "UncertaintyHeadStepReasoning":
        with torch.inference_mode():
            output = head.forward_from_features(features, attention_mask, [claims])
        return output[0, : claims.shape[0]].reshape(-1)

    values: List[Any] = []
    for start in range(0, claims.shape[0], claim_batch_size):
        stop = min(start + claim_batch_size, claims.shape[0])
        with torch.inference_mode():
            if class_name == "UncertaintyHeadClaim" and hasattr(
                head, "forward_from_features_memory_efficient"
            ):
                output = head.forward_from_features_memory_efficient(
                    features,
                    attention_mask,
                    [claims[start:stop]],
                    attention_query_chunk_size,
                )
            else:
                output = head.forward_from_features(
                    features, attention_mask, [claims[start:stop]]
                )
        current = output[0, : stop - start].reshape(-1)
        values.append(current)
    return torch.cat(values) if values else features.new_empty((0,))


def score_rollout(job: RolloutJob, head, device, args: Any):
    import torch

    tensors, metadata = load_forward_cache(
        args.output_dir,
        job,
        args,
        check_fingerprint=not bool(getattr(args, "resume", False)),
    )
    features = tensors["features"]
    attention_mask = tensors["attention_mask"]
    claims = tensors["claim_masks"]
    if features.ndim != 3 or features.shape[0] != 1:
        raise ValueError(f"Invalid cached feature shape {tuple(features.shape)}")
    if attention_mask.shape != features.shape[:2]:
        raise ValueError("Cached attention mask does not match features")
    if claims.ndim != 2 or claims.shape[1] != features.shape[1]:
        raise ValueError("Cached claim masks do not match features")
    if claims.shape[0] != len(job.steps):
        raise ValueError("Cached claim count does not match steps")

    head_class = head.__class__.__name__
    supported_heads = {
        "UncertaintyHeadClaim",
        "UncertaintyHeadStepReasoning",
        "LinearHeadClaim",
    }
    if head_class not in supported_heads:
        raise NotImplementedError(
            "Phase scoring requires a claim/step UHead; unsupported head class "
            f"{head_class}. Supported classes: {sorted(supported_heads)}"
        )

    # LinearHeadClaim explicitly casts its input features to float32 inside
    # _compute_tensors.  Keep that head in float32 too, otherwise a fp16
    # classifier would receive fp32 activations and fail with a dtype mismatch.
    if device.type == "cpu" or head_class == "LinearHeadClaim":
        compute_dtype = torch.float32
    else:
        compute_dtype = features.dtype
        if compute_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            compute_dtype = torch.float32
    head.to(device=device, dtype=compute_dtype)
    features = features.to(device=device, dtype=compute_dtype)
    attention_mask = attention_mask.to(device=device)
    claims = claims.to(device=device, dtype=torch.long)

    logits = _head_logits(
        head,
        features,
        attention_mask,
        claims,
        max(1, int(args.uhead_claim_batch_size)),
        max(1, int(args.uhead_attention_query_chunk_size)),
    )
    if logits.numel() != len(job.steps):
        raise RuntimeError(
            f"UHead returned {logits.numel()} step logits for {len(job.steps)} steps"
        )
    if torch.any(logits == -100):
        raise RuntimeError("UHead returned an ignored (-100) logit for a non-empty step")
    uncertainties = torch.sigmoid(logits.float())
    qualities = 1.0 - uncertainties
    logits_list = [float(value) for value in logits.detach().float().cpu().tolist()]
    uncertainty_list = [float(value) for value in uncertainties.detach().cpu().tolist()]
    quality_list = [float(value) for value in qualities.detach().cpu().tolist()]
    if any(not math.isfinite(value) for value in logits_list + uncertainty_list + quality_list):
        raise RuntimeError("UHead produced non-finite scores")

    phase_scores = [quality_list[index] for index in job.phase_end_indices]
    aggregates = aggregate_phase_scores(phase_scores)
    return {
        "status": "success",
        "step_logits": logits_list,
        "step_uncertainties": uncertainty_list,
        "step_quality_scores": quality_list,
        "phase_end_indices": list(job.phase_end_indices),
        "phase_scores": phase_scores,
        **aggregates,
        "feature_dim": int(metadata["feature_dim"]),
        "uhead_class": head_class,
    }


def scoring_worker(
    gpu_id: str,
    args_dict: Mapping[str, Any],
    input_queue,
    result_queue,
) -> None:
    if gpu_id.lower() == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = argparse.Namespace(**dict(args_dict))
    try:
        import torch

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        head = _load_uhead_without_base_weights(args)
        result_queue.put(("worker_ready", gpu_id, head.__class__.__name__))
    except Exception as exc:
        result_queue.put(("worker_init_error", gpu_id, repr(exc)))
        return

    while True:
        job = input_queue.get()
        if job is None:
            break
        try:
            result = score_rollout(job, head, device, args)
            save_score_cache(args.output_dir, job, args, result)
            result_queue.put(("success", job.key, None))
        except Exception as exc:
            result_queue.put(("error", job.key, repr(exc)))
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

