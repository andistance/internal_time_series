"""Exact token ownership and bounded-memory step means for train and evaluation."""
from __future__ import annotations

import bisect
import hashlib
from pathlib import Path
import zlib
import lzma
import contextlib

import numpy as np
import torch

from ablation.ablation_1_tokens import storage
from ablation.ablation_1_tokens.representations import Extractor
from .representations import pieces_for_text

POOL_VERSION="step_mean_overlap_v1"


def token_owners(text,steps,tokenizer,ids):
    """Match the original confidence convention: maximal character overlap.

    Double-newline-only/zero-width tokens are excluded. A crossing token is
    assigned once, to its greatest overlap (earlier step wins a tie).
    """
    _,pieces=pieces_for_text(tokenizer,text,ids)
    starts=[];ends=[];cursor=0
    for step in steps:
        word=step['step']
        start=text.find(word,cursor)
        if start<0 or not word:raise ValueError("Steps do not match the saved response")
        cursor=start+len(word);starts.append(start);ends.append(cursor)
    owners=np.full(len(ids),-1,dtype=np.int32)
    token_ends=np.zeros(len(steps),dtype=np.int64)
    for i,piece in enumerate(pieces):
        a,b=int(piece['char_start']),int(piece['char_end'])
        if b<=a:continue
        j=bisect.bisect_right(ends,a)
        best=-1;overlap=0
        while j<len(starts) and starts[j]<b:
            value=min(b,ends[j])-max(a,starts[j])
            if value>overlap:best,overlap=j,value
            j+=1
        if best>=0:
            owners[i]=best;token_ends[best]=i+1
    counts=np.bincount(owners[owners>=0],minlength=len(steps))
    if not len(steps) or (counts==0).any():raise ValueError("An original step has no aligned tokens; refusing to remove it silently")
    return owners,token_ends


class Accumulator:
    def __init__(self,owners,steps,dim):
        self.owners=np.asarray(owners);self.sums=np.zeros((steps,dim),dtype=np.float64);self.counts=np.zeros(steps,dtype=np.int64)
    def add(self,start,values):
        array=(values.float() if values.dtype==torch.bfloat16 else values).numpy() if isinstance(values,torch.Tensor) else np.asarray(values)
        owners=self.owners[start:start+len(array)]
        for step in np.unique(owners[owners>=0]):
            selected=array[owners==step]
            self.sums[step]+=selected.sum(axis=0,dtype=np.float64)
            self.counts[step]+=len(selected)
    def finish(self):
        if (self.counts==0).any():raise ValueError("Missing tokens while calculating a step mean")
        return (self.sums/self.counts[:,None]).astype(np.float32)


def hidden_mean(directory,descriptor,owners,steps):
    """Read one compressed token block at a time, never a full [T,D] array."""
    if descriptor.get('schema')!='hidden_native_chunks_v1':raise ValueError("Unsupported hidden storage schema")
    accumulator=Accumulator(owners,steps,descriptor['dim']);cursor=0
    dtype=storage.DTYPES[descriptor['dtype']];size=torch.empty((),dtype=dtype).element_size()
    with contextlib.ExitStack() as stack:
        handles={}
        for ref in descriptor['chunks']:
            path=(Path(directory)/ref['file']).resolve()
            if path.parent!=Path(directory).resolve():raise ValueError("Invalid hidden shard path")
            if path not in handles:handles[path]=stack.enter_context(path.open('rb'))
            handle=handles[path];handle.seek(ref['offset']);payload=handle.read(ref['length'])
            if len(payload)!=ref['length']:raise ValueError("Truncated hidden chunk")
            if ref['codec']=='zlib':data=zlib.decompress(payload)
            elif ref['codec']=='lzma':data=lzma.decompress(payload)
            elif ref['codec']=='zstd':
                import zstandard
                data=zstandard.ZstdDecompressor().decompress(payload,max_output_size=ref['rows']*descriptor['dim']*size)
            elif ref['codec']=='none':data=payload
            else:raise ValueError("Unsupported hidden codec")
            if len(data)!=ref['rows']*descriptor['dim']*size:raise ValueError("Invalid hidden chunk size")
            raw=storage.transform(data,size,descriptor['dim'],ref['transform'],inverse=True)
            if hashlib.sha256(raw).hexdigest()!=ref['sha256']:raise ValueError("Hidden chunk checksum mismatch")
            values=torch.frombuffer(bytearray(raw),dtype=dtype).reshape(ref['rows'],descriptor['dim'])
            accumulator.add(cursor,values);cursor+=len(values)
    if cursor!=descriptor['tokens'] or cursor!=len(owners):raise ValueError("Hidden/token length mismatch")
    return accumulator.finish()


def text_mean(ids,owners,steps,weight,prompt_ids):
    accumulator=Accumulator(owners,steps,weight.shape[1])
    for start in range(0,len(ids),256):
        values=weight[torch.as_tensor(np.asarray(ids[start:start+256],dtype=np.int64))]
        accumulator.add(start,values)
    # One pooled prompt context state preserves access to the question without
    # adding parameters or repeating question vectors at every response step.
    prompt=np.zeros(weight.shape[1],dtype=np.float64)
    if not len(prompt_ids):raise ValueError("Empty text prompt")
    for start in range(0,len(prompt_ids),256):
        prompt+=weight[torch.as_tensor(np.asarray(prompt_ids[start:start+256],dtype=np.int64))].float().numpy().sum(0,dtype=np.float64)
    return np.concatenate([(prompt/len(prompt_ids)).astype(np.float32)[None],accumulator.finish()],axis=0)


class StepExtractor(Extractor):
    def __call__(self,prompt_ids,response_ids,owners,steps):
        device=self.model.get_input_embeddings().weight.device
        ids=torch.tensor([prompt_ids+response_ids],dtype=torch.long,device=device)
        with torch.inference_mode():
            result=self.model(input_ids=ids,use_cache=False,output_attentions=False,output_hidden_states=False,return_dict=True)
            hidden=result.last_hidden_state[0,len(prompt_ids):len(prompt_ids)+len(response_ids)]
            dtype=str(hidden.dtype).split('.')[-1]
            accumulator=Accumulator(owners,steps,hidden.shape[1])
            for start in range(0,len(hidden),256):accumulator.add(start,hidden[start:start+256].cpu())
            pooled=accumulator.finish()
            del hidden,result,ids
        return pooled,dtype
