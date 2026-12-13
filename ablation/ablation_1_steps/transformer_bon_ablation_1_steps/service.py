"""Shared benchmark scheduling with bounded, ephemeral hidden extraction."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from scripts.transformer_bon.engine import BestOfNConfig, BestOfNService


@dataclass
class RepresentationConfig(BestOfNConfig):
    transformer_signal: str = "text"
    useless_token_percent: object = (0.,)
    transformer_useless_token_percent: float = 0.
    representation_model_path: str | None = None
    embedding_path: str | None = None

    def __post_init__(self):
        if self.transformer_signal not in ("text","hidden_states"):
            raise ValueError("Representation must be text or hidden_states")
        if not self.legacy_script_path:
            self.legacy_script_path=str(Path(__file__).parent/self.transformer_signal/"legacy.py")
        super().__post_init__()
        percentages=self.useless_token_percent
        if isinstance(percentages,str): percentages=percentages.split(",")
        if any(float(x)!=0 for x in percentages) or self.transformer_useless_token_percent!=0:
            raise ValueError("Information-source ablation retains all token positions")

    def legacy_args(self):
        args=super().legacy_args()
        args.representation_model_path=self.representation_model_path
        args.embedding_path=self.embedding_path
        return args


class RepresentationService(BestOfNService):
    def _batch_manifest(self):
        return {**super()._batch_manifest(),"state_granularity":"step","representation_signal":self.config.transformer_signal,
                "representation_model_path":self.config.representation_model_path,"embedding_path":self.config.embedding_path}

    @staticmethod
    def _prepare_with_entropy_model(legacy,generation_records,args,tokenizer,entropy_model,on_record=None):
        # Mark this as custom preparation so the shared structure-only shortcut
        # cannot discard prompt IDs and exact response endpoint offsets.
        return BestOfNService._prepare_with_entropy_model(legacy,generation_records,args,tokenizer,entropy_model,on_record)

    def _initialize_batch_staging(self,staging_dir,*,resume,overwrite):
        directory=Path(staging_dir).resolve()
        directory.mkdir(parents=True,exist_ok=True)
        generation=directory/".bon_generation.jsonl"
        prepared=directory/f".bon_prepared_steps_{self.config.transformer_signal}.jsonl"
        if resume and overwrite: raise ValueError("resume and overwrite are mutually exclusive")
        if overwrite:
            for p in (generation,prepared):
                if p.exists(): p.unlink()
        elif not resume and (generation.exists() or prepared.exists()):
            raise FileExistsError("Use --resume or --overwrite")
        if resume and prepared.exists():
            with prepared.open(encoding="utf-8") as handle:
                first=next((json.loads(line) for line in handle if line.strip()),{})
            if first.get("record",first).get("representation_signal")!=self.config.transformer_signal or first.get("record",first).get("state_granularity")!="step":
                raise ValueError("Prepared cache belongs to a different information source")
        return generation,prepared

    def _score(self,legacy,request,prepared_records,args,on_rollout=None,*,_value_items=None):
        self._representation_runtime=legacy
        self._get_value_components(legacy,args)
        if self.config.transformer_signal=="text":
            return super()._score(legacy,request,prepared_records,args,on_rollout,_value_items=_value_items)
        candidates=[]
        # One candidate's D-dimensional array at a time; neither the stage
        # writer nor result stores ever receive this transient array.
        for prepared in prepared_records:
            array=np.asarray(legacy.build_value_features(prepared,self._value_transformer_type),dtype=np.float32)
            candidates.extend(super()._score(legacy,request,[prepared],args,on_rollout,
                              _value_items=[(prepared,array)]))
            del array
        return candidates

    def _score_prepared_entries(self,legacy,*args,**kwargs):
        try:
            yield from super()._score_prepared_entries(legacy,*args,**kwargs)
        finally:
            legacy.close_features()

    def close(self):
        runtime=getattr(self,"_representation_runtime",None)
        if runtime is not None: runtime.close_features()
        super().close()

    def generate_and_select(self,*args,**kwargs):
        try:
            return super().generate_and_select(*args,**kwargs)
        finally:
            runtime=getattr(self,"_representation_runtime",None)
            if runtime is not None: runtime.close_features()
