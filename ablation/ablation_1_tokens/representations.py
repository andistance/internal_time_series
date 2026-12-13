"""Prompt/token alignment, frozen backbone extraction and embedding transfer."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import torch

from ablation.ablation_2.signals import pieces_for_text, reference
from ablation.ablation_2.schema import step_token_ends


def model_identity(path):
    return _model_identity(str(Path(path).resolve()))


@lru_cache(maxsize=4)
def _model_identity(path):
    directory = Path(path)
    config = directory / "config.json"
    if not config.is_file():
        raise ValueError("Use a local, version-pinned representation model directory")
    weights=sorted(directory.glob("*.safetensors")) or sorted(directory.glob("pytorch_model*.bin"))
    descriptions=[]
    for weight in weights:
        digest=hashlib.sha256()
        with weight.open("rb") as handle:
            for chunk in iter(lambda:handle.read(8*2**20),b""): digest.update(chunk)
        descriptions.append(dict(name=weight.name,size=weight.stat().st_size,sha256=digest.hexdigest()))
    if not descriptions: raise ValueError("No local model weight files found")
    tokenizer_files=set(directory.glob("tokenizer*"))|set(directory.glob("chat_template*"))|set(directory.glob("special_tokens_map.json"))
    return dict(config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),weights=descriptions,
                tokenizer=[dict(name=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(tokenizer_files) if p.is_file()])


def align(record, tokenizer, enable_thinking=True, prompt_format="qwen"):
    text = record.get("full_output")
    if text is None:
        text = "\n\n".join(step["step"] for step in record["steps"])
    ids, pieces = pieces_for_text(tokenizer, text, record.get("response_token_ids"))
    prompt_ids = record.get("prompt_token_ids")
    if prompt_ids is None:
        prompt = reference().build_prompt(record["problem"], tokenizer, enable_thinking, prompt_format)
        prompt_ids = tokenizer(prompt, add_special_tokens=prompt_format == "plain").input_ids
    if not ids or not prompt_ids:
        raise ValueError("Empty prompt or response")
    ends = step_token_ends(text, record["steps"], pieces) if "steps" in record else None
    return dict(full_output=text, prompt_token_ids=list(prompt_ids), response_token_ids=ids, step_token_ends=ends)


class Extractor:
    def __init__(self, path, dtype="auto", device_map="auto", trust_remote_code=False):
        from transformers import AutoModel
        kwargs = dict(torch_dtype=reference().dtype(dtype, torch), attn_implementation="sdpa",
                      trust_remote_code=trust_remote_code)
        if torch.cuda.is_available():
            kwargs["device_map"] = device_map
        self.model = AutoModel.from_pretrained(path, **kwargs).eval().requires_grad_(False)

    def __call__(self, prompt_ids, response_ids):
        device = self.model.get_input_embeddings().weight.device
        ids = torch.tensor([prompt_ids + response_ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            result = self.model(input_ids=ids, use_cache=False, output_attentions=False,
                                output_hidden_states=False, return_dict=True)
            # AFTER each response token, not the previous row predicting it.
            hidden = result.last_hidden_state[0, len(prompt_ids):len(prompt_ids)+len(response_ids)].contiguous().cpu()
        return hidden

    def close(self):
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@lru_cache(maxsize=2)
def embedding_weight(model_path, embedding_path=None):
    """Load only the pretrained embedding tensor, never instantiate the full LLM."""
    from safetensors import safe_open
    if embedding_path:
        path = Path(embedding_path)
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            key = "weight" if "weight" in handle.keys() else next(iter(handle.keys()))
            return handle.get_tensor(key)
    directory = Path(model_path)
    candidates = ("model.embed_tokens.weight", "embed_tokens.weight", "transformer.wte.weight", "model.decoder.embed_tokens.weight")
    index = directory / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        for key in candidates:
            if key in mapping:
                with safe_open(str(directory / mapping[key]), framework="pt", device="cpu") as handle:
                    return handle.get_tensor(key)
    for path in sorted(directory.glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in candidates:
                if key in handle.keys():
                    return handle.get_tensor(key)
    raise ValueError("Frozen embedding not found in safetensors; supply --embedding_path with a weight tensor")


@lru_cache(maxsize=2)
def embedding_fingerprint(model_path,embedding_path=None):
    weight=embedding_weight(model_path,embedding_path).contiguous().view(torch.uint8).reshape(-1)
    digest=hashlib.sha256()
    for start in range(0,len(weight),8*2**20):
        digest.update(weight[start:start+8*2**20].numpy().tobytes())
    return digest.hexdigest()
