"""Importable scoped runtime; disk caches contain tokens/phase data, never hidden arrays."""
from __future__ import annotations

import argparse
import ast
import copy
from pathlib import Path
import sys

import numpy as np
import torch

from ablation.ablation_2 import attention
from ablation.ablation_1_steps.model import IdentityNormalizer, InputAdapter
from ablation.ablation_1_steps.representations import model_identity,embedding_weight
from ablation.ablation_1_steps.pooling import StepExtractor,token_owners,text_mean,POOL_VERSION

ROOT = Path(__file__).resolve().parents[3]


class FeatureProvider:
    def __init__(self, config):
        self.config, self.extractor = dict(config), None
    def close(self):
        if self.extractor is not None:
            self.extractor.close()
            self.extractor = None
    def array(self,prepared):
        pids,rids=prepared["prompt_token_ids"],prepared["response_token_ids"]
        owners=np.full(len(rids),-1,dtype=np.int32)
        for a,b,step in prepared["step_pool_runs"]:owners[a:b]=step
        count=len(prepared["steps"])
        if self.config["signal"]=="text":
            pooled=text_mean(rids,owners,count,embedding_weight(self.config["model_path"],self.config.get("embedding_path")),pids)
            prefix=1
        else:
            if self.extractor is None:self.extractor=StepExtractor(self.config["model_path"],self.config["dtype"],"auto",self.config["trust_remote_code"])
            pooled,native_dtype=self.extractor(pids,rids,owners,count)
            if self.config.get("hidden_dtype") and native_dtype!=self.config["hidden_dtype"]:raise ValueError("Live hidden dtype differs from training")
            prefix=0
        result=np.empty((count+prefix,self.config["hidden_dim"]+1),dtype=np.float32)
        result[:,:-1]=pooled
        scale=len(rids) if self.config.get("position_mode","relative")=="relative" else 8192
        result[:,-1]=np.concatenate([np.zeros(prefix),np.clip(np.asarray(prepared["step_pool_ends"])/scale,0.,1.)])
        return result


class LazyFeatures:
    def __init__(self, prepared, provider):
        self.prepared,self.provider=prepared,provider
        length=len(prepared["steps"])+(1 if provider.config["signal"]=="text" else 0)
        self.shape=(length,provider.config["hidden_dim"]+1)
    def __array__(self,dtype=None,copy=None):
        array=self.provider.array(self.prepared)
        return array if dtype is None else array.astype(dtype,copy=False)


def initialize(g,signal):
    source=ROOT/"scripts/3_best_of_n_via_phases_scores_qwen.py"
    tree=ast.parse(source.read_text(encoding="utf-8"),filename=str(source))
    tree.body=[n for n in tree.body if not (isinstance(n,ast.If) and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name) and n.test.left.id=="__name__")]
    own=g["__file__"]
    g["__file__"]=str(source)
    # Hidden features materialize only inside this bounded scoring window.
    if signal=="hidden_states":
        for node in ast.walk(tree):
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="batch_size" for t in node.targets):
                if isinstance(node.value,ast.BinOp) and isinstance(node.value.left,ast.Attribute) and node.value.left.attr=="scoring_batch_size":
                    node.value=ast.Call(func=ast.Name(id="min",ctx=ast.Load()),args=[node.value,ast.Call(func=ast.Name(id="getattr",ctx=ast.Load()),args=[ast.Name(id="args",ctx=ast.Load()),ast.Constant("hidden_forward_batch_size"),ast.Constant(1)],keywords=[])],keywords=[])
    ast.fix_missing_locations(tree)
    exec(compile(tree,str(source),"exec"),g)
    g["__file__"]=str(Path(own).with_name("legacy.py"))
    g["SmallTransformerEncoderValueModel"].forward=attention.regression_forward
    original_prepare=g["build_prepared_record"]
    original_attach=g["attach_phase_scores_to_steps"]
    original_parse=g["parse_args"]
    original_score=g["score_prepared_candidates"]
    state={"provider":None,"adapter":None}

    def configure(args):
        checkpoint=Path(args.checkpoint_path).resolve()
        metrics_path=Path(args.training_metrics_json) if args.training_metrics_json else Path(g["infer_training_metrics_path"](checkpoint))
        metadata=g["load_json"](metrics_path)
        if metadata.get("signal")!=signal or metadata.get("state_granularity")!="step":
            raise ValueError(f"Expected a {signal} step-state checkpoint with its training metrics")
        adapter=dict(metadata["adapter"])
        if adapter.get("pooling")!=POOL_VERSION:
            raise ValueError("Checkpoint uses a different step pooling definition")
        override=getattr(args,"representation_model_path",None)
        if override:
            adapter["model_path"]=override
        embedding_override=getattr(args,"embedding_path",None)
        if embedding_override:
            adapter["embedding_path"]=embedding_override
        if model_identity(adapter["model_path"])!=adapter["model_identity"]:
            raise ValueError("Representation model config/weight-file identity differs from training")
        # Original prompt/response IDs are reused, so token vocabularies/model
        # identities must agree instead of silently retokenizing a generation.
        if hasattr(args,"model_path") and model_identity(args.model_path)!=adapter["model_identity"]:
            raise ValueError("Use the same generation/representation model as the training extraction")
        if state["adapter"]!=adapter:
            if state["provider"] is not None:
                state["provider"].close()
            state.update(adapter=adapter,provider=FeatureProvider(adapter))
        return metadata,adapter

    def build_prepared_record(generation_record,tokenizer,response_entropies,args):
        prepared=original_prepare(generation_record,tokenizer,response_entropies,args)
        owners,ends=token_owners(prepared["full_output"],prepared["steps"],tokenizer,generation_record["response_token_ids"])
        changes=np.flatnonzero(np.r_[True,owners[1:]!=owners[:-1],True])
        runs=[[int(a),int(b),int(owners[a])] for a,b in zip(changes[:-1],changes[1:]) if owners[a]>=0]
        for i,step in enumerate(prepared["steps"]):step["_representation_endpoint"]=i+1+(1 if signal=="text" else 0)
        prepared.update(prompt_token_ids=list(generation_record["prompt_token_ids"]),response_token_ids=list(generation_record["response_token_ids"]),
                        state_granularity="step",representation_signal=signal,step_pool_version=POOL_VERSION,
                        step_pool_runs=runs,step_pool_ends=ends.tolist())
        return prepared

    def build_value_features(prepared,transformer_type="causal"):
        if prepared.get("representation_signal")!=signal or prepared.get("state_granularity")!="step" or prepared.get("step_pool_version")!=POOL_VERSION or "response_token_ids" not in prepared:
            raise ValueError("Use a new representation prepared cache; step/confidence caches are incompatible")
        if len(prepared["response_token_ids"])!=prepared["num_generated_tokens"]:
            raise ValueError("Prepared representation belongs to a different response budget")
        if state["provider"] is None:
            raise RuntimeError("Load representation checkpoint metadata before scoring")
        return LazyFeatures(prepared,state["provider"])

    def attach_phase_scores_to_steps(steps,phase_ranges,all_step_predictions):
        predictions=[]
        for step in steps:
            end=step.pop("_representation_endpoint",None)
            if end is None or not 0<end<=len(all_step_predictions):
                raise ValueError("Missing aligned representation endpoint")
            value=float(all_step_predictions[end-1])
            step["trajectory_model_step_score"]=value
            predictions.append(value)
        return original_attach(steps,phase_ranges,predictions)

    def load_value_components(args):
        metadata,adapter=configure(args)
        groups=g["parse_value_devices"](args.value_device)
        if groups:
            return g["load_parallel_value_components"](sys.modules[g["__name__"]],args,groups)
        checkpoint=Path(args.checkpoint_path).resolve()
        normalizer_info,fold,normalizer_source=g["select_normalization_metadata"](metadata,checkpoint,args.fold_index)
        model_config=metadata["model"]
        device=g["resolve_device"](args.value_device)
        transformer_type=g["resolve_transformer_type"](args.transformer_type,metadata)
        model=g["SmallTransformerEncoderValueModel"](input_dim=4,d_model=model_config["d_model"],nhead=model_config["nhead"],
            num_layers=model_config["num_layers"],dim_feedforward=model_config["dim_feedforward"],dropout=model_config["dropout"],
            max_len=model_config["max_len"],transformer_type=transformer_type)
        model.input_proj=InputAdapter(adapter,model_config["d_model"])
        weights=g["load_checkpoint_state_dict"](checkpoint,"cpu")
        if weights["output_head.4.weight"].shape[0]==2:
            weights["output_head.4.weight"]=weights["output_head.4.weight"][1:2]-weights["output_head.4.weight"][:1]
            weights["output_head.4.bias"]=weights["output_head.4.bias"][1:2]-weights["output_head.4.bias"][:1]
        model.load_state_dict(weights,strict=True)
        model.to(device).eval()
        return model,IdentityNormalizer(),device,dict(transformer_type=transformer_type,fold_index=fold,normalization_source=normalizer_source)

    def parse_args():
        parser=argparse.ArgumentParser(add_help=False)
        parser.add_argument("--representation_model_path")
        parser.add_argument("--embedding_path")
        parser.add_argument("--hidden_forward_batch_size",type=int,default=1)
        extra,remaining=parser.parse_known_args()
        if "--help" in remaining or "-h" in remaining:
            parser.print_help()
        sys.argv=[sys.argv[0],*remaining]
        args=original_parse()
        for name,value in vars(extra).items(): setattr(args,name,value)
        if args.hidden_forward_batch_size<1: parser.error("hidden_forward_batch_size must be positive")
        configure(args)
        return args

    def close_features():
        if state["provider"] is not None: state["provider"].close()

    def score_prepared_candidates(*args,**kwargs):
        try: return original_score(*args,**kwargs)
        finally: close_features()

    g.update(build_prepared_record=build_prepared_record,build_value_features=build_value_features,
             attach_phase_scores_to_steps=attach_phase_scores_to_steps,load_value_components=load_value_components,
             parse_args=parse_args,score_prepared_candidates=score_prepared_candidates,close_features=close_features)
