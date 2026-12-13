"""Step-mean input variants, reusing the three original training/CV/loss programs."""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from ablation.ablation_2.training import SOURCES
from ablation.ablation_2.schema import records
from ablation.ablation_2 import attention
from .model import ArraySource, IdentityNormalizer, InputAdapter
from .representations import align, embedding_weight, embedding_fingerprint, model_identity
from .pooling import token_owners,POOL_VERSION

ROOT = Path(__file__).resolve().parents[2]


class Metadata:
    def __init__(self,sample,common,source,classification):
        self.common,self.source,self.classification=common,source,classification
        self.labels={row["token_index"]:row for row in sample["labels"]}
        self.texts=sample["_step_texts"]
    def __len__(self):return len(self.source)
    def __getitem__(self,i):
        if not 0<=i<len(self):raise IndexError(i)
        label=self.labels.get(i);step=i-self.source.prompt_len
        end=int(self.source.ends[step]) if step>=0 else 0
        scale=max(self.source.total_tokens,1) if self.source.position_mode=="relative" else 8192
        y=label["value"] if label else float("nan")
        row={**self.common,"state_index":i,"step_idx":step,"token_index":end-1,"num_steps":len(self.texts),
             "original_step_idx":step,"step_text":self.texts[step] if step>=0 else "",
             "has_label":label is not None,"y_true":y,"conf":float("nan"),"local_conf_std":float("nan"),
             "local_conf_slope":float("nan"),"normalized_position":min(1.,end/scale),
             "first_token_index":int(np.flatnonzero(self.source.owners==step)[0]) if step>=0 else 0,"end_token_index":end}
        if self.classification:row["y_true_hard"]=float(y>1e-12) if label else float("nan")
        return row
    def labeled_items(self):
        for i in sorted(self.labels):yield i,self[i]


class LazyDataset(torch.utils.data.Dataset):
    def __init__(self, sequences, split_name):
        self.sequences, self.split_name = sequences, split_name
        self.label_counts = [int(seq["label_mask"].sum()) for seq in sequences]
        self.loss_pair_flags = [{} for _ in sequences]
    def __len__(self):
        return len(self.sequences)
    def __getitem__(self, index):
        seq = self.sequences[index]
        result = {key: seq[key] for key in ("sequence_id", "sample_idx", "line_idx", "problem", "gold_answer",
                  "difficulty", "is_correct", "group_id", "source_name", "step_meta")}
        result.update(x=torch.from_numpy(np.asarray(seq["x"], dtype=np.float32)),
                      y=torch.from_numpy(seq["y"]), label_mask=torch.from_numpy(seq["label_mask"]),
                      split=self.split_name, _dataset_index=index, _label_count=self.label_counts[index])
        if "y_soft" in seq:
            result["y_soft"] = torch.from_numpy(seq["y_soft"])
        return result


def initialize(g, task, signal):
    source_path = ROOT / "scripts" / SOURCES[task]
    text = source_path.read_text(encoding="utf-8").replace("enumerate(step_meta):", "step_meta.labeled_items():")
    tree = ast.parse(text, filename=str(source_path))
    tree.body = [n for n in tree.body if not (isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
                 and isinstance(n.test.left, ast.Name) and n.test.left.id == "__name__")]
    # Scalar confidence-channel permutation does not describe vector/token
    # inputs. Retain the reporting function and change only its feature groups.
    importance = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compute_permutation_feature_importance")
    for node in ast.walk(importance):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "feature_names" for t in node.targets):
            node.value = ast.List(elts=[ast.Constant("content"), ast.Constant("normalized_position")], ctx=ast.Load())
    ast.fix_missing_locations(tree)
    exec(compile(tree, str(source_path), "exec"), g)
    adapter, options = {}, {}

    def read_jsonl(default_path):
        samples, occurrences = [], collections.defaultdict(int)
        files = g["SOURCE_CONTEXT"]["files"] or [default_path]
        names = g["SOURCE_CONTEXT"]["names"] or ["source_1"]
        tokenizer = None
        if signal == "text":
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(options["model_path"], trust_remote_code=options["trust_remote_code"])
            weight = embedding_weight(options["model_path"], options["embedding_path"])
            if max(tokenizer.get_vocab().values(),default=-1)>=weight.shape[0]:
                raise ValueError("Frozen embedding does not cover the tokenizer vocabulary")
            adapter.update(signal=signal, model_path=options["model_path"], embedding_path=options["embedding_path"],
                           hidden_dim=weight.shape[1], vocab_size=weight.shape[0], embedding_residency=options["embedding_residency"],
                           enable_thinking=options["enable_thinking"], prompt_format=options["prompt_format"],
                           trust_remote_code=options["trust_remote_code"], dtype=options["dtype"], model_identity=model_identity(options["model_path"]))
            adapter["embedding_sha256"]=embedding_fingerprint(options["model_path"],options["embedding_path"])
        for name, filename in zip(names, files):
            path = Path(filename)
            if path.is_dir():
                path = path / "samples.jsonl"
            manifest = None
            if signal == "hidden_states":
                manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
                if options["model_path"] and model_identity(options["model_path"])!=manifest["model_identity"]:
                    raise ValueError("Representation model override differs from the extraction checkpoint")
                config = dict(signal=signal, model_path=str(Path(options["model_path"] or manifest["model_path"]).resolve()),
                              model_identity=manifest["model_identity"], dtype=manifest["dtype"],
                              trust_remote_code=manifest["trust_remote_code"], enable_thinking=manifest["enable_thinking"],
                              prompt_format=manifest["prompt_format"], hidden_definition=manifest["hidden_definition"])
                if tokenizer is None:
                    from transformers import AutoTokenizer
                    tokenizer=AutoTokenizer.from_pretrained(config["model_path"],trust_remote_code=config["trust_remote_code"])
            count = 0
            for record in records(path):
                if signal == "text":
                    digest = hashlib.sha256(json.dumps({k:v for k,v in record.items() if not k.startswith("_")},
                        ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                    aligned = align(record, tokenizer, options["enable_thinking"], options["prompt_format"])
                    p = len(aligned["prompt_token_ids"])
                    ids = np.asarray(aligned["prompt_token_ids"] + aligned["response_token_ids"], dtype=np.uint32)
                    if len(ids) and ids.max() >= adapter["vocab_size"]:
                        raise ValueError("Tokenizer IDs exceed frozen embedding vocabulary")
                    labels = [dict(token_index=p+aligned["step_token_ends"][i]-1, step_idx=i, value=float(step["step_prospective_correctness"]))
                              for i, step in enumerate(record["steps"]) if "step_prospective_correctness" in step]
                    owners,ends=token_owners(aligned["full_output"],record["steps"],tokenizer,aligned["response_token_ids"])
                    record["labels"]=[{**row,"token_index":row["step_idx"]+1} for row in labels]
                    record["_array"]=ArraySource(signal,owners,ends,len(aligned["response_token_ids"]),adapter,
                        prompt_ids=np.asarray(aligned["prompt_token_ids"],dtype=np.uint32),ids=np.asarray(aligned["response_token_ids"],dtype=np.uint32),cache_dir=options["pool_cache_dir"])
                else:
                    descriptor = record["hidden"]
                    if descriptor["tokens"]!=len(record["response_token_ids"]) or descriptor["dim"]<1:
                        raise ValueError("Hidden descriptor is not aligned to the saved response tokens")
                    current = {**config, "hidden_dim": descriptor["dim"], "hidden_dtype": descriptor["dtype"]}
                    if adapter and adapter != current:
                        raise ValueError("Hidden datasets must use the same frozen feature model/definition")
                    adapter.update(current)
                    digest = record["original_record_sha256"]
                    owners,ends=token_owners(record["full_output"],record["steps"],tokenizer,record["response_token_ids"])
                    for row in record["labels"]:
                        if not 0<=row["token_index"]<descriptor["tokens"]:raise ValueError("Invalid original token label")
                    record["labels"]=[{**row,"token_index":row["step_idx"]} for row in record["labels"]]
                    record["_array"]=ArraySource(signal,owners,ends,descriptor["tokens"],adapter,
                        directory=str(path.parent),descriptor=descriptor,cache_dir=options["pool_cache_dir"])
                labels = record["labels"]
                if any(not 0 <= r["token_index"] < len(record["_array"]) or not 0 <= r["value"] <= 1 for r in labels):
                    raise ValueError("Invalid sparse endpoint")
                if len({r["token_index"] for r in labels}) != len(labels):
                    raise ValueError("Duplicate endpoint token")
                record["_step_texts"]=[step.get("step","") for step in record["steps"]]
                if any(not 0<=r["step_idx"]<len(record["_step_texts"]) for r in labels):
                    raise ValueError("Invalid original step index")
                # Keep the source digest, compact IDs/descriptors and endpoint
                # text only. Discard millions of redundant Python token ints
                # before accumulating the full corpus metadata in RAM.
                for key in ("steps","full_output","prompt_token_ids","response_token_ids","step_token_ends","phase_ranges"):
                    record.pop(key,None)
                occurrence = occurrences[(name,digest)]
                occurrences[(name,digest)] += 1
                record.update(_source_name=name, _source_file=str(path), _source_line_idx=record["_line_idx"],
                              _sample_uid=f"{name}::{digest}::{occurrence}")
                record["_line_idx"] = len(samples) if len(files)>1 else record["_source_line_idx"]
                samples.append(record)
                count += 1
            g["SOURCE_CONTEXT"]["raw_counts"][name] = count
        return samples

    def build_sequences(samples, group_by, transformer_type, position_mode="relative", build_frame=True):
        adapter.update(position_mode=position_mode,pooling=POOL_VERSION,text_prompt_state="mean" if signal=="text" else None)
        sequences = []
        for sample in samples:
            if not sample["labels"]:
                continue
            array = sample["_array"]
            array.position_mode=position_mode
            common = dict(sample_idx=sample.get("sample_idx"), line_idx=sample["_line_idx"], problem=sample.get("problem", ""),
                gold_answer=sample.get("gold_answer", ""), difficulty=g["safe_float"](sample.get("difficulty")), is_correct=sample.get("is_correct"),
                group_id=g["get_group_id"](sample, group_by), source_name=sample["_source_name"], source_file=sample["_source_file"],
                source_line_idx=sample["_source_line_idx"], sample_uid=sample["_sample_uid"])
            soft = np.zeros(len(array), dtype=np.float32)
            mask = np.zeros(len(array), dtype=bool)
            for row in sample["labels"]:
                soft[row["token_index"]] = row["value"]
                mask[row["token_index"]] = True
            seq = {**common, "sequence_id":len(sequences), "x":array, "y":soft if task=="regression" else (soft>1e-12).astype(np.float32),
                   "label_mask":mask, "step_meta":Metadata(sample,common,array,task!="regression")}
            if task != "regression":
                seq["y_soft"] = soft
            sequences.append(seq)
        return sequences, pd.DataFrame()

    original_attach = g["attach_source_outputs"]
    def attach(metrics, args, sequences, *rest, **kwargs):
        original_attach(metrics,args,sequences,*rest,**kwargs)
        metrics.update(state_granularity="step", signal=signal, adapter=dict(adapter), transformer_type=args.transformer_type,
                       position_mode=adapter["position_mode"])
        metrics["model"]["input_dim"] = sequences[0]["x"].shape[1]
        frozen = adapter.get("vocab_size",0)*adapter["hidden_dim"] if signal=="text" else 0
        metrics["model"].update(frozen_embedding_parameters=frozen,
            total_prm_parameters_including_external_embedding=metrics["model"]["num_trainable_parameters"]+frozen)
        metrics["feature_description"] = dict(input_shape_per_sample="[prompt_context+response steps,D+1]" if signal=="text" else "[response steps,D+1]",
            features=[signal,"normalized_response_position"], note="Frozen pretrained input source; mean-pooled step states, sparse original phase labels. CSV diagnostics contain labeled endpoints only.")

    def frame(sequences, sequence_id_to_split):
        return pd.DataFrame([{**row,"sequence_id":seq["sequence_id"],"split":sequence_id_to_split[seq["sequence_id"]]}
            for seq in sequences for _,row in seq["step_meta"].labeled_items()])

    original_filter = g["apply_optional_sequence_filters"]
    def filters(sequences,args,split_name,**kwargs):
        if args.remove_short_low_confidence_steps:
            raise ValueError("Confidence-specific step removal has no definition for text/hidden input")
        return original_filter(sequences=sequences,args=args,split_name=split_name,**kwargs)

    def permuted(sequences,channel_idx,seed):
        return [{**seq,"x":seq["x"].permuted(channel_idx,seed+i*100003)} for i,seq in enumerate(sequences)]

    g.update(read_jsonl=read_jsonl,build_trajectory_sequences=build_sequences,FeatureNormalizer=IdentityNormalizer,
             TrajectoryDataset=LazyDataset,build_window_dataset_df=frame,attach_source_outputs=attach,
             apply_optional_sequence_filters=filters,make_permuted_sequences=permuted)
    name = "SmallTransformerEncoderValueModel" if task=="regression" else "SmallTransformerEncoderBinaryClassifier"
    base = g[name]
    class Adapted(base):
        def __init__(self,*args,**kwargs):
            kwargs["input_dim"] = 4
            super().__init__(*args,**kwargs)
            self.input_proj = InputAdapter(adapter,self.output_head[1].in_features)
        forward = {"regression":attention.regression_forward,"scalar":attention.scalar_forward,"binary":attention.binary_forward}[task]
    g[name] = Adapted
    if task == "regression":
        g["TensorParallelAttention"].forward = attention.tp_attention_forward
    original_main = g["main"]
    def main():
        parser=argparse.ArgumentParser(add_help=False)
        parser.add_argument("--representation_model_path", required=signal=="text")
        parser.add_argument("--pool_cache_dir",default=None)
        parser.add_argument("--no_pool_cache",action="store_true")
        parser.add_argument("--embedding_path")
        parser.add_argument("--embedding_residency", choices=("cpu","gpu"),default="cpu")
        parser.add_argument("--representation_dtype",default="auto")
        parser.add_argument("--representation_trust_remote_code",action="store_true")
        parser.add_argument("--prompt_format",choices=("qwen","plain"),default="qwen")
        from ablation.ablation_2.signals import reference
        parser.add_argument("--enable_thinking",type=reference().parse_bool,default=True)
        if "--help" in sys.argv or "-h" in sys.argv:
            parser.print_help()
            original_main()
            return
        extra,remaining=parser.parse_known_args()
        output_parser=argparse.ArgumentParser(add_help=False)
        output_parser.add_argument("--output_dir",default="./small_transformer_value_output")
        output_args,_=output_parser.parse_known_args(remaining)
        options["pool_cache_dir"]=None if extra.no_pool_cache else str(Path(extra.pool_cache_dir or (Path(output_args.output_dir)/".step_pool_cache")).resolve())
        options.update(model_path=str(Path(extra.representation_model_path).resolve()) if extra.representation_model_path else None,
            embedding_path=str(Path(extra.embedding_path).resolve()) if extra.embedding_path else None,
            embedding_residency=extra.embedding_residency,dtype=extra.representation_dtype,
            trust_remote_code=extra.representation_trust_remote_code,prompt_format=extra.prompt_format,enable_thinking=extra.enable_thinking)
        sys.argv=[sys.argv[0],*remaining]
        if not any(a=="--max_len" or a.startswith("--max_len=") for a in remaining):
            sys.argv += ["--max_len","65536"]
        original_main()
    g["main"]=main
