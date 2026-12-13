from __future__ import annotations

import copy
import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ablation.ablation_1_tokens import storage
from ablation.ablation_1_tokens.model import ArraySource,InputAdapter
from ablation.ablation_1_tokens.representations import Extractor,align,model_identity

ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/"tmp/ablation1_smoke"


class RepresentationTests(unittest.TestCase):
    def test_native_float_bits_round_trip(self):
        torch.manual_seed(7)
        for dtype in (torch.float16,torch.bfloat16,torch.float32,torch.float64):
            hidden=torch.randn(17,8).to(dtype)
            hidden[0,:4]=torch.tensor([float("nan"),float("inf"),-0.,-float("inf")],dtype=dtype)
            for policy in ("balanced","smallest"):
                with tempfile.TemporaryDirectory() as directory:
                    writer=storage.Writer(directory,chunk_bytes=128,shard_bytes=600,policy=policy)
                    descriptor=writer.append(hidden)
                    writer.close()
                    restored=storage.read(directory,descriptor)
                    self.assertTrue(torch.equal(hidden.view(torch.uint8),restored.view(torch.uint8)))

    def test_all_reversible_transforms(self):
        for itemsize in (2,4,8):
            raw=np.random.default_rng(itemsize).integers(0,256,17*8*itemsize,dtype=np.uint8).tobytes()
            for mode in ("none","shuffle","bitshuffle","xor_shuffle"):
                encoded=storage.transform(raw,itemsize,8,mode)
                self.assertEqual(storage.transform(encoded,itemsize,8,mode,True),raw)

    def fixture(self):
        if not (WORK/"hidden_native/samples.jsonl").exists():self.skipTest("Run tests/run_smoke.py first")
        with (WORK/"hidden_native/samples.jsonl").open(encoding="utf-8") as handle:
            return json.loads(next(handle))

    def test_hidden_arrays_are_lazy(self):
        sample=self.fixture()
        array=ArraySource("hidden_states",sample["hidden"]["tokens"],directory=str(WORK/"hidden_native"),descriptor=sample["hidden"])
        with patch("ablation.ablation_1_tokens.model.read",wraps=storage.read) as reader:
            self.assertEqual(array.shape,(4,9))
            reader.assert_not_called()
            actual=np.asarray(array)
            reader.assert_called_once()
            self.assertEqual(actual.shape,(4,9))

    def test_hidden_matches_after_current_token(self):
        sample=self.fixture()
        extractor=Extractor(str(WORK/"backbone"),"float32")
        actual=extractor(sample["prompt_token_ids"],sample["response_token_ids"])
        ids=torch.tensor([sample["prompt_token_ids"]+sample["response_token_ids"]])
        with torch.inference_mode():expected=extractor.model(ids,use_cache=False,return_dict=True).last_hidden_state[0,len(sample["prompt_token_ids"]):]
        torch.testing.assert_close(actual,expected)
        stored=storage.read(WORK/"hidden_native",sample["hidden"])
        self.assertTrue(torch.equal(stored.view(torch.uint8),actual.view(torch.uint8)))
        self.assertFalse(any(p.requires_grad for p in extractor.model.parameters()))
        extractor.close()

    def test_frozen_embedding_is_not_duplicated_or_trained(self):
        path=WORK/"train_text_regression/metrics.json"
        if not path.exists():self.skipTest("Run smoke training first")
        config=json.loads(path.read_text())["adapter"]
        adapter=InputAdapter(config,8)
        x=torch.tensor([[[3.,.25],[4.,.5],[5.,.75],[6.,1.]]])
        adapter(x).sum().backward()
        self.assertIsNone(adapter._table.grad)
        self.assertIsNotNone(adapter.project.weight.grad)
        self.assertFalse(any("table" in name for name in adapter.state_dict()))
        rng=torch.get_rng_state().clone()
        clone=copy.deepcopy(adapter)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(adapter._table.data_ptr(),clone._table.data_ptr())

    def test_six_checkpoint_loads_and_bon_scores(self):
        sample=self.fixture()
        from scripts.transformer_bon.models import BestOfNRequest
        before=set(WORK.rglob("*.hsc"))
        for signal in ("text","hidden_states"):
            package="ablation.ablation_1_tokens.transformer_bon_ablation_1_tokens."+signal
            runtime=importlib.import_module(package+".runtime")
            service_module=importlib.import_module(package+".service")
            request=BestOfNRequest("r","s",sample["problem"],raw_prompt=sample["problem"])
            for task in ("regression","scalar","binary"):
                checkpoint=WORK/f"train_{signal}_{task}/best_model.pt"
                if not checkpoint.exists():self.skipTest("Run all six smoke trainers first")
                config=service_module.TokenBestOfNConfig(model_path=str(WORK/"backbone"),checkpoint_path=str(checkpoint),
                    n=2,enable_thinking=True,value_device="cpu",scoring_batch_size=2)
                service=service_module.TokenBestOfNService(config)
                prepared=[]
                for i in range(2):
                    steps=copy.deepcopy(sample["steps"])
                    for step,end in zip(steps,sample["step_token_ends"]):
                        step["_representation_endpoint"]=end+(len(sample["prompt_token_ids"]) if signal=="text" else 0)
                    prepared.append(dict(status="ok",sample_idx=0,sequence_idx=i,request_id="r",problem=sample["problem"],
                        full_output=sample["full_output"],gold_answer="1",steps=steps,step_avg_confidences=[.7]*4,num_steps=4,
                        num_generated_tokens=4,phase_ranges=[[1,1],[2,4]],prompt_token_ids=sample["prompt_token_ids"],
                        response_token_ids=sample["response_token_ids"],representation_signal=signal,state_granularity="token"))
                candidates=service._score(runtime,request,prepared,config.legacy_args())
                result=service._result_from_candidates(request,candidates,require_valid_selection=True)
                self.assertEqual(len(candidates),2)
                self.assertEqual(result.selected_score,max(c.score for c in candidates))
                self.assertNotIn("hidden",json.dumps(candidates[0].summary_record))
                self.assertNotIn("_representation_endpoint",candidates[0].steps_record["steps"][0])
                service.close()
        self.assertEqual(set(WORK.rglob("*.hsc")),before)

    def test_modality_split_identity_is_preserved(self):
        paths=[WORK/f"train_{signal}_regression/split_manifest.json" for signal in ("text","hidden_states")]
        if not all(p.exists() for p in paths):self.skipTest("Run smoke training first")
        assignments=[]
        for path in paths:
            manifest=json.loads(path.read_text())
            assignments.append([(r["sample_uid"],r["split"],r.get("cv_fold")) for r in manifest["samples"]])
        self.assertEqual(assignments[0],assignments[1])

    def test_runtime_file_path_imports(self):
        from scripts.transformer_bon.legacy import load_legacy_module
        for signal in ("text","hidden_states"):
            runtime=importlib.import_module("ablation.ablation_1_tokens.transformer_bon_ablation_1_tokens."+signal+".runtime")
            loaded=load_legacy_module(runtime.__file__)
            self.assertIs(loaded.build_prepared_record,runtime.build_prepared_record)

    def test_benchmark_cli_service_mapping(self):
        from scripts.transformer_bon.models import BestOfNRequest
        for signal in ("text","hidden_states"):
            package="ablation.ablation_1_tokens.transformer_bon_ablation_1_tokens."+signal
            cli=importlib.import_module(package+".cli")
            args=SimpleNamespace(bon_model_path=str(WORK/"backbone"),bon_checkpoint_path=str(WORK/f"train_{signal}_regression/best_model.pt"),
                bon_N=2,bon_transformer_signal=signal,bon_enable_thinking=True,bon_representation_model_path=None,bon_embedding_path=None)
            service=cli.build_service(args,prefix="bon_",n_name="N")
            self.assertEqual(service.config.transformer_signal,signal)
            self.assertIn("ablation_1",service.config.legacy_script_path)
            service.close()

    def test_math_original_scoring_protocol(self):
        sample=self.fixture()
        for signal in ("text","hidden_states"):
            runtime=importlib.import_module("ablation.ablation_1_tokens.transformer_bon_ablation_1_tokens."+signal+".runtime")
            for task in ("regression","scalar","binary"):
                checkpoint=WORK/f"train_{signal}_{task}/best_model.pt"
                if not checkpoint.exists():self.skipTest("Run smoke training")
                args=SimpleNamespace(checkpoint_path=str(checkpoint),training_metrics_json=None,model_path=str(WORK/"backbone"),
                    representation_model_path=None,embedding_path=None,value_device="cpu",fold_index=None,transformer_type="auto",
                    scoring_batch_size=2,hidden_forward_batch_size=1,project_root=None)
                runtime.load_value_components(args) # initialize the lazy feature provider as parse_args does
                steps=copy.deepcopy(sample["steps"])
                for step,end in zip(steps,sample["step_token_ends"]):
                    step["_representation_endpoint"]=end+(len(sample["prompt_token_ids"]) if signal=="text" else 0)
                prepared=dict(status="ok",sample_idx=0,sequence_idx=0,problem=sample["problem"],gold_answer="1",steps=steps,
                    full_output=sample["full_output"],step_avg_confidences=[.7]*4,num_steps=4,num_generated_tokens=4,
                    phase_ranges=[[1,1],[2,4]],prompt_token_ids=sample["prompt_token_ids"],response_token_ids=sample["response_token_ids"],
                    representation_signal=signal,state_granularity="token")
                with tempfile.TemporaryDirectory() as directory:
                    summary_path=str(Path(directory)/"summary.jsonl")
                    steps_path=str(Path(directory)/"steps.jsonl")
                    with patch.object(runtime,"import_grade_answer_verl",return_value=lambda solution,gold:True):
                        runtime.score_prepared_candidates(args,[(0,0)],{(0,0):prepared},summary_path,steps_path,set())
                    result=json.loads(Path(summary_path).read_text())
                    self.assertTrue(result["is_correct"])
                    self.assertEqual(len(result["phase_scores"]),2)
                    self.assertNotIn("hidden",result)

    def test_adapters_with_checkpoint_compatible_tensor_parallelism(self):
        from ablation.ablation_2.attention import tp_attention_forward
        original=importlib.import_module("scripts.1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford_tp")
        for signal in ("text","hidden_states"):
            checkpoint=WORK/f"train_{signal}_regression/best_model.pt"
            if not checkpoint.exists():self.skipTest("Run smoke training first")
            runtime=importlib.import_module("ablation.ablation_1_tokens.transformer_bon_ablation_1_tokens."+signal+".runtime")
            args=SimpleNamespace(checkpoint_path=str(checkpoint),training_metrics_json=None,model_path=str(WORK/"backbone"),
                representation_model_path=None,embedding_path=None,value_device="cpu",fold_index=None,transformer_type="auto")
            model,_,_,_=runtime.load_value_components(args)
            parallel=original.TensorParallelValueModel(copy.deepcopy(model),["cpu","cpu"]).eval()
            for layer in parallel.layers:layer.attention.forward=tp_attention_forward.__get__(layer.attention)
            if signal=="text":x=torch.tensor([[[3.,.25],[4.,.5],[5.,.75],[6.,1.]]])
            else:x=torch.randn(1,4,9)
            mask=torch.ones(1,4,dtype=torch.bool)
            torch.testing.assert_close(model(x,mask),parallel(x,mask),atol=2e-6,rtol=2e-5)
            self.assertEqual(set(model.state_dict()),set(parallel.state_dict()))


if __name__=="__main__":unittest.main()
