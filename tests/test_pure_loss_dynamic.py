"""Pure losses, fold refactor parity, shared leases and dynamic command plans."""
import ast
import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import gpu_task_pool as gpu
from scripts import run_loss_only_with_ablation4 as runner


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class PoolTests(unittest.TestCase):
    def setUp(self):
        gpu.CANCELLED.clear()
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "tmp", prefix="gp_")
        self.addCleanup(self.temp.cleanup)

    def state(self):
        return {str(i):dict(uuid="uuid"+str(i), memory=0, utilization=0, pids=[]) for i in range(32)}

    def test_preference_exclusivity_busy_process_and_release(self):
        state = self.state()
        state["20"]["pids"] = [1234]  # Even 0% utilization does not make an owned GPU free.
        pool = gpu.Pool(self.temp.name, list(map(str,range(32))), monitor=lambda:state, poll=.001)
        with pool.acquire("first", ["20","21"]) as first:
            self.assertEqual(first,["21"])
            with pool.acquire("second", ["21","22"]) as second:
                self.assertEqual(second,["22"])
        self.assertFalse(list(Path(self.temp.name).glob("gpu_*.json")))

    def test_wait_for_whole_tp_group_and_use_fewer_than_upper_limit(self):
        state = self.state()
        for i in range(1,32):
            state[str(i)]["pids"]=[123]
        calls = []
        def monitor():
            calls.append(1)
            if len(calls)==2:
                state["1"]["pids"]=[]
            return state
        pool=gpu.Pool(self.temp.name,["0","1","2"],monitor=monitor,poll=.001)
        with pool.acquire("tp2",minimum=2,maximum=32,tp=2) as cards:
            self.assertEqual(cards,["0","1"])
            self.assertEqual(len(calls),2)

    def test_parallel_claims_are_disjoint_and_cancellation_releases(self):
        pool=gpu.Pool(self.temp.name,["0","1"],monitor=self.state,poll=.001)
        barrier=threading.Barrier(2)
        claimed=[]
        def claim():
            with pool.acquire("parallel") as cards:
                claimed.extend(cards); barrier.wait(timeout=5)
        threads=[threading.Thread(target=claim) for _ in range(2)]
        for thread in threads: thread.start()
        for thread in threads: thread.join(timeout=10)
        self.assertEqual(set(claimed),{"0","1"})
        with pool.acquire("cancel"):
            gpu.CANCELLED.set()
        self.assertFalse(list(Path(self.temp.name).glob("gpu_*.json")))
        gpu.CANCELLED.clear()

    def test_live_query_failure_does_not_assume_free(self):
        pool=gpu.Pool(self.temp.name,["0"],monitor=lambda:(_ for _ in ()).throw(RuntimeError("nvidia-smi failed")))
        with self.assertRaisesRegex(RuntimeError,"nvidia-smi failed"):
            with pool.acquire("must not start"):
                self.fail()

    def test_monitor_keeps_live_status_while_no_new_task_is_claiming(self):
        import time
        pool=gpu.Pool(self.temp.name,["0","1"],monitor=self.state,poll=.01)
        monitor=gpu.Monitor(pool)
        monitor.start()
        try:
            path=Path(self.temp.name)/"monitor_status.json"
            deadline=time.monotonic()+3
            while not path.exists() and time.monotonic()<deadline:time.sleep(.01)
            state=json.loads(path.read_text(encoding="utf8"))
            self.assertTrue(state["ok"])
            self.assertEqual(set(state["gpus"]),{"0","1"})
        finally:monitor.close()

    def test_external_job_stops_only_our_child_and_releases_lease(self):
        # A real child process must be terminated; the external PID is this test
        # process and must remain alive throughout the retry handoff.
        state = self.state()
        pool = gpu.Pool(self.temp.name, ["20"], monitor=lambda:state, poll=.03)
        with self.assertRaises(gpu.YieldGPU):
            with pool.acquire("opportunistic") as cards:
                state["20"]["pids"] = [os.getpid()]
                gpu.execute([sys.executable,"-c","import time; time.sleep(10)"], dict(os.environ),
                            pool=pool, cards=cards)
        self.assertFalse(list(Path(self.temp.name).glob("gpu_*.json")))
        self.assertFalse(gpu.ACTIVE)
        self.assertTrue(gpu.pid_alive(os.getpid()))

    def test_own_worker_group_is_allowed_but_foreign_group_is_detected(self):
        state = {"20":dict(pids=[100,101,202])}
        process = Mock(pid=100)
        with patch.object(gpu.os,"name","posix"), patch.object(gpu.os,"getpgid",create=True,
                side_effect=lambda pid:{101:100,202:202}[pid]):
            self.assertEqual(gpu.foreign_processes(state,["20"],process,100),{"20":[202]})

    def test_status_write_failure_does_not_kill_the_monitor(self):
        import time
        pool=gpu.Pool(self.temp.name,["20"],monitor=self.state,poll=.01)
        replace=gpu.os.replace
        calls=[]
        def first_write_fails(source,target):
            calls.append(1)
            if len(calls)==1:raise PermissionError("reader briefly holds status file")
            return replace(source,target)
        monitor=gpu.Monitor(pool)
        with patch.object(gpu.os,"replace",side_effect=first_write_fails):
            monitor.start()
            try:
                path=Path(self.temp.name)/"monitor_status.json"
                deadline=time.monotonic()+3
                while not path.exists() and time.monotonic()<deadline:time.sleep(.01)
                self.assertTrue(path.exists())
                self.assertGreaterEqual(len(calls),2)
                self.assertTrue(monitor.thread.is_alive())
            finally:monitor.close()


class PlanTests(unittest.TestCase):
    def test_real_parsers_accept_all_eleven_commands(self):
        import argparse
        import importlib
        from scripts.transformer_bon import cache_only_runtime
        from GPQA.baselines import run_transformer_bon as gpqa
        from BBH import run_transformer_bon as bbh
        args=runner.configuration([])
        class Parsed(Exception):pass
        original=argparse.ArgumentParser.parse_args
        def parse_and_stop(parser,*a,**kw):
            original(parser,*a,**kw);raise Parsed()
        for task in runner.TASKS:
            command=runner.loss_eval_job(args,runner.LOSSES[0],task)["command"][3:]
            if task in ("aime","math"):
                with patch.object(sys,"argv",["math"]+command):cache_only_runtime.parse_args()
            elif task=="gpqa_diamond":
                with tempfile.TemporaryDirectory(dir=ROOT/"tmp") as folder:
                    dataset=Path(folder)/"gpqa.json";dataset.write_text("[]")
                    command[command.index("--local_dataset_path")+1]=str(dataset)
                    gpqa.parse_args(command)
            elif task in ("calendar","meeting","trip"):
                module=importlib.import_module("NaturalPlan.bon_runner_"+task)
                with patch.object(argparse.ArgumentParser,"parse_args",parse_and_stop),self.assertRaises(Parsed):
                    module.run_bon(task,"unused.json",command)
            else:bbh.parse_args(command)

    def test_trip_and_other_cache_layouts_prepare_resume_and_report(self):
        import csv
        from scripts.run_phase_count_ablation import digest
        with tempfile.TemporaryDirectory(dir=ROOT/"tmp",prefix="pl_") as folder:
            args=runner.configuration(["--cache_root",str(Path(folder)/"cache"),"--eval_root",str(Path(folder)/"eval"),
                "--tasks","aime","gpqa_diamond","trip","--losses","scalar_pure_bce"])
            expected={}; source_root=args.cache_root
            for task in args.tasks:
                request=None if task=="aime" else task+":0"
                expected[task]=[("question","answer",request)]
                generation=[];entropy=[]
                for i in range(8):
                    row=dict(status="ok",sample_idx=0,sequence_idx=i,problem="question",gold_answer="answer",
                        prompt_token_ids=[1],response_token_ids=[2,3],token_logprobs=[-.2,-.3],full_output="answer")
                    if request:row["request_id"]=request
                    generation.append(row if not request else dict(request_id=request,record=row))
                    entropy.append(dict(row,schema_version=1,token_fingerprint=digest([[1],[2,3]]),token_entropies=[.5,.6]))
                directory=source_root/(task+"_12_0.8")/runner.a4.REFERENCE
                for name,rows in zip(runner.layout(task),(generation,entropy)):
                    path=directory/name;path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf8")
            with patch.object(runner,"inputs",side_effect=lambda task:expected[task]):cached=runner.sources(args,args.tasks)
            runner.prepare_losses(args,cached);runner.prepare_losses(args,cached)
            for task in args.tasks:
                directory=args.eval_root/(task+"_12_0.8")/runner.loss_name("scalar_pure_bce")
                self.assertTrue((directory/runner.layout(task)[0]).exists())
                for target in (directory,source_root/(task+"_12_0.8")/"Qwen3-8B_5000_12_0.8_8192_transformer_prob_scalar_head_l8_h12_d384_dffn1536_r0.25_1e-6_b1"):
                    target.mkdir(parents=True,exist_ok=True)
                    if target!=directory:
                        for name in runner.layout(task):
                            (target/name).parent.mkdir(parents=True,exist_ok=True)
                            (target/name).write_bytes((cached[task]["directory"]/name).read_bytes())
                    with (target/"metrics.csv").open("w",newline="",encoding="utf8") as handle:
                        writer=csv.DictWriter(handle,fieldnames=["n","aggregation","accuracy"]);writer.writeheader()
                        writer.writerows(dict(n=n,aggregation=m,accuracy=.5) for n in (1,2,4,8) for m in runner.a4.METHODS)
            runner.report_losses(args,cached)
            status=json.loads((args.eval_root/"pure_loss_comparison/status.json").read_text())
            self.assertTrue(status["complete"]);self.assertEqual(status["rows"],48)

    def test_two_new_training_commands_and_22_eval_templates(self):
        args=runner.configuration([])
        for index,loss in enumerate(runner.LOSSES):
            train=runner.loss_train_job(args,loss)
            self.assertEqual(train["preferred"][:5],[str(i) for i in range(20+index*5,25+index*5)])
            self.assertNotIn("<<PY",train["command"])
            self.assertIn("--split_manifest",train["command"])
            self.assertTrue(Path(train["command"][2]).is_file())
            for task in runner.TASKS:
                job=runner.loss_eval_job(args,loss,task)
                self.assertEqual(job["tp"],1)
                self.assertIn("--ns",job["command"])
                self.assertTrue("pure_loss.py" in job["command"][2] or any("cache_only_runtime.py" in v for v in job["command"]))
        output=io.StringIO()
        with contextlib.redirect_stdout(output):runner.main(["--dry_run"])
        self.assertEqual(sum(line.startswith("TRAIN ") for line in output.getvalue().splitlines()),2)
        self.assertEqual(sum(line.startswith("EVAL ") for line in output.getvalue().splitlines()),22)
        self.assertNotIn("1_train_transformer_without_",output.getvalue())
        for section in ("both","ablation4"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.configuration(["--sections",section])

    def test_dynamic_eval_rewrites_both_physical_and_relative_gpu_flags(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"tmp") as folder:
            args=runner.configuration(["--pool_dir",folder,"--gpus","20,25","--eval_max_gpus","32"])
            state={g:dict(uuid=g,memory=0,utilization=0,pids=[]) for g in args.gpu_ids}
            pool=gpu.Pool(folder,args.gpu_ids,monitor=lambda:state)
            job=runner.loss_eval_job(args,runner.LOSSES[0],"gpqa_diamond")
            with patch.object(runner,"execute") as execute:
                runner.evaluate_job(args,pool,job,Path(folder))
            command=execute.call_args.args[0]
            self.assertEqual(command[command.index("--bon_gpus")+1],"20;25")
            self.assertEqual(command[command.index("--bon_value_device")+1],"0;1")
            self.assertEqual(command[command.index("--bon_tensor_parallel_size")+1],"1")

    def test_eval_yields_then_reacquires_without_starting_another_dataset(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"tmp") as folder:
            args=runner.configuration(["--pool_dir",folder,"--gpus","20,25"])
            pool=gpu.Pool(folder,args.gpu_ids,monitor=lambda:{g:dict(memory=0,utilization=0,pids=[])
                                                          for g in args.gpu_ids})
            job=runner.loss_eval_job(args,runner.LOSSES[0],"aime")
            with patch.object(runner,"execute",side_effect=[gpu.YieldGPU("3.3"),None]) as execute:
                runner.evaluate_job(args,pool,job,Path(folder))
            self.assertEqual(execute.call_count,2)
            self.assertEqual(execute.call_args_list[0].args[0],execute.call_args_list[1].args[0])
            self.assertEqual(execute.call_args.kwargs["cards"],["20","25"])
            self.assertFalse(list(Path(folder).glob("gpu_*.json")))


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)
        cls.bce=load("pure_bce_test",ROOT/"scripts/1_train_transformer_scalar_pure_bce.py")
        cls.mse=load("pure_mse_test",ROOT/"scripts/1_train_transformer_regress_pure_mse.py")

    def test_losses_and_gradients_equal_single_term_formulas(self):
        import torch
        logits=torch.tensor([[.2,-.3,.5]],requires_grad=True)
        y=torch.tensor([[1.,0.,1.]])
        mask=torch.tensor([[True,True,False]])
        loss=self.bce.compute_hybrid_loss(logits,logits.sigmoid(),y,mask)
        expected=torch.nn.functional.binary_cross_entropy_with_logits(logits[mask],y[mask])
        torch.testing.assert_close(loss,expected,rtol=0,atol=0)
        torch.testing.assert_close(torch.autograd.grad(loss,logits,retain_graph=True)[0],torch.autograd.grad(expected,logits)[0],rtol=0,atol=0)
        prediction=torch.tensor([[.2,.3,.5]],requires_grad=True)
        soft=torch.tensor([[.125,.75,.5]])
        loss=self.mse.compute_hybrid_loss(prediction,soft,mask)
        expected=torch.nn.functional.mse_loss(prediction[mask],soft[mask])
        torch.testing.assert_close(loss,expected,rtol=0,atol=0)
        torch.testing.assert_close(torch.autograd.grad(loss,prediction,retain_graph=True)[0],torch.autograd.grad(expected,prediction)[0],rtol=0,atol=0)

    def test_scalar_fold_refactor_matches_original_loop_exactly(self):
        import numpy as np
        import torch
        old=load("scalar_original_parity",ROOT/"scripts/1_train_transformer_predict_hard_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford_scalar_value_head.py")
        old.HYBRID_BCE_WEIGHT=1.;old.HYBRID_PAIRWISE_WEIGHT=0.
        from test_ablation_4_feature_removal import sample
        records=[sample(i) for i in range(12)]
        sequences,_=old.build_trajectory_sequences(records,"problem","causal")
        args=type("Args",(),dict(d_model=8,nhead=2,num_layers=1,dim_feedforward=16,max_len=32,
            transformer_type="causal",dropout=0.,lr=1e-3,weight_decay=1e-3,batch_size=1,num_workers=0,
            max_epochs=1,patience=1,min_delta=1e-5,grad_clip=1.,use_warmup=False,warmup_ratio=.05,random_state=42,num_folds=5))()
        tree=ast.parse(Path(old.__file__).read_text(encoding="utf8"))
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="main")
        loop=next(n for n in ast.walk(main) if isinstance(n,ast.For) and isinstance(n.target,ast.Tuple)
            and any(isinstance(v,ast.Name) and v.id=="fold_idx" for v in n.target.elts))
        with tempfile.TemporaryDirectory(dir=ROOT/"tmp") as folder,contextlib.redirect_stdout(io.StringIO()):
            values=dict(old.__dict__,args=args,device=torch.device("cpu"),fold_idx=1,fold_train_pos=np.arange(8),fold_valid_pos=np.arange(8,12),
                train_valid_sequences_raw=sequences,output_dir=Path(folder)/"old",fold_prediction_frames=[],fold_metrics=[],fold_histories=[],fold_best_epochs=[])
            exec(compile(ast.Module(body=loop.body,type_ignores=[]),str(old.__file__),"exec"),values)
            actual=self.bce.train_cv_fold(args,sequences,1,np.arange(8),np.arange(8,12),Path(folder)/"new",torch.device("cpu"))
            self.assertEqual(actual[1],values["fold_histories"][0])
            self.assertTrue(actual[2].equals(values["fold_prediction_frames"][0]))
            self.assertEqual(actual[3],values["fold_best_epochs"][0])

    def test_scheduled_cache_identity_and_replay_order(self):
        import numpy as np
        from scripts import gpu_training_dispatch as dispatch
        from argparse import Namespace
        with tempfile.TemporaryDirectory(dir=ROOT/"tmp") as folder:
            folder=Path(folder)
            data=folder/"input.jsonl";data.write_text("{}\n")
            args=Namespace(input_files=[str(data)],input_file="steps.jsonl",lr=1e-6)
            seq=[dict(sample_uid="1",group_id="g")]
            splits=[(np.array([0]),np.array([],dtype=int)),(np.array([],dtype=int),np.array([0]))]
            identity=dispatch.signature(self.mse,args,seq,splits)
            for fold in (1,2):
                self.mse.torch.save(dict(signature=identity,result=(fold,)),dispatch.cache_path(folder,fold))
            original=self.mse.iter_cv_fold_results
            try:
                dispatch.install(self.mse,replay=True)
                self.assertEqual(list(self.mse.iter_cv_fold_results(args,seq,iter(splits),folder,None)),[(1,),(2,)])
                args.split_manifest=str(folder/"same_splits_new_location.json")
                self.assertEqual(list(self.mse.iter_cv_fold_results(args,seq,iter(splits),folder,None)),[(1,),(2,)])
                args.lr=2e-6
                with self.assertRaisesRegex(ValueError,"changed"):
                    list(self.mse.iter_cv_fold_results(args,seq,iter(splits),folder,None))
            finally:
                self.mse.iter_cv_fold_results=original

    def test_fold_yields_and_retries_then_replays_the_completed_result(self):
        import numpy as np
        from argparse import Namespace
        from scripts import gpu_training_dispatch as dispatch
        with tempfile.TemporaryDirectory(dir=ROOT/"tmp") as folder:
            folder=Path(folder)
            data=folder/"data.jsonl";data.write_text("{}\n")
            args=Namespace(input_files=[str(data)],lr=1e-6)
            seq=[dict(sample_uid="a",group_id="g")]
            splits=[(np.array([0]),np.array([],dtype=int))]
            pool=gpu.Pool(folder/"pool",["20"],monitor=lambda:{"20":dict(memory=0,utilization=0,pids=[])})
            attempts=[]
            def execute(command,*a,**kw):
                attempts.append(kw)
                if len(attempts)==1:
                    raise gpu.YieldGPU("existing 3.3 job")
                item=self.bce.torch.load(command[-2],map_location="cpu",weights_only=False)
                self.bce.torch.save(dict(signature=item["signature"],result=(1,"done")),command[-1])
            original=self.bce.iter_cv_fold_results
            try:
                dispatch.install(self.bce)
                with patch.dict(os.environ,EXPERIMENT_TRAIN_PREFERRED="20",EXPERIMENT_GPU_YIELD="1"), \
                        patch.object(dispatch,"from_environment",return_value=pool), \
                        patch.object(dispatch,"execute",side_effect=execute):
                    results=[]
                    with self.assertRaises(dispatch.FoldsReady):
                        results.extend(self.bce.iter_cv_fold_results(args,seq,iter(splits),folder,None))
                self.assertEqual(results,[(1,"done")])
                self.assertEqual(len(attempts),2)
                self.assertTrue(all(a["cards"]==["20"] for a in attempts))
                self.assertFalse(list(folder.glob("fold_*/scheduled_payload.pt")))
                self.assertFalse(list((folder/"pool").glob("gpu_*.json")))
                self.assertFalse(gpu.CANCELLED.is_set())
            finally:self.bce.iter_cv_fold_results=original


if __name__=="__main__":unittest.main(verbosity=2)
