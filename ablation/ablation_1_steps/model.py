"""Same trainable adapter parameters as tokens; pool before norm/projection."""
from __future__ import annotations
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from ablation.ablation_1_tokens.model import IdentityNormalizer,InputAdapter as TokenAdapter
from .representations import embedding_weight
from .pooling import POOL_VERSION,text_mean,hidden_mean


class InputAdapter(TokenAdapter):
    def __init__(self,config,d_model):
        super().__init__(config,d_model)
        self.in_features=config['hidden_dim']+1
    def forward(self,x):
        vectors=x[...,:-1].to(dtype=self.project.weight.dtype)
        return self.project(self.norm(vectors))+self.progress(x[...,-1:].to(self.project.weight.dtype))


class ArraySource:
    def __init__(self,signal,owners,ends,total_tokens,config,prompt_ids=None,ids=None,directory=None,descriptor=None,cache_dir=None):
        self.signal=signal;self.owners=np.asarray(owners,dtype=np.int32);self.ends=np.asarray(ends)
        self.total_tokens=total_tokens;self.config=dict(config);self.ids=ids;self.prompt_ids=prompt_ids
        self.directory=directory;self.descriptor=descriptor;self.cache_dir=cache_dir
        self.prompt_len=1 if signal=='text' else 0;self.position_mode='relative';self.permutation=None
        self.shape=(len(ends)+self.prompt_len,config['hidden_dim']+1)
        identity=dict(version=POOL_VERSION,signal=signal,descriptor=descriptor,directory=str(Path(directory).resolve()) if directory else None,
                      model=config['model_identity'],embedding=config.get('embedding_sha256'))
        digest=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode())
        for array in (self.owners,self.ends,ids,prompt_ids):
            if array is not None:digest.update(np.asarray(array,dtype=np.int64).tobytes())
        self.cache_key=digest.hexdigest()
    def __len__(self):return self.shape[0]
    def means(self):
        path=Path(self.cache_dir)/(self.cache_key+'.npy') if self.cache_dir else None
        if path is not None and path.exists():
            result=np.load(path,allow_pickle=False)
            if result.shape!=(len(self),self.shape[1]-1) or result.dtype!=np.float32:raise ValueError("Invalid step pool cache")
            return result
        if self.signal=='text':result=text_mean(self.ids,self.owners,len(self.ends),embedding_weight(self.config['model_path'],self.config.get('embedding_path')),self.prompt_ids)
        else:result=hidden_mean(self.directory,self.descriptor,self.owners,len(self.ends))
        if path is not None:
            path.parent.mkdir(parents=True,exist_ok=True)
            fd,name=tempfile.mkstemp(prefix='.pool_',suffix='.npy',dir=path.parent)
            try:
                with os.fdopen(fd,'wb') as handle:np.save(handle,result,allow_pickle=False)
                os.replace(name,path)
            finally:
                if os.path.exists(name):os.unlink(name)
        return result
    def __array__(self,dtype=None,copy=None):
        result=np.empty(self.shape,dtype=np.float32);result[:,:-1]=self.means()
        scale=max(self.total_tokens,1) if self.position_mode=='relative' else 8192
        result[:,-1]=np.concatenate([np.zeros(self.prompt_len),np.clip(self.ends/scale,0.,1.)])
        if self.permutation is not None:
            channel,seed=self.permutation
            order=np.random.default_rng(seed).permutation(len(self.ends))+self.prompt_len
            if channel==0:result[self.prompt_len:,:-1]=result[order,:-1]
            else:result[self.prompt_len:,-1]=result[order,-1]
        return result if dtype is None else result.astype(dtype,copy=False)
    def permuted(self,channel,seed):
        result=copy.copy(self);result.permutation=(channel,seed);return result
