"""Offline real-backbone extraction and six small CV/refit training runs."""
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/"ablation/ablation_1_tokens"
WORK=ROOT/"tmp/ablation1_smoke"


def run(command,label):
    WORK.mkdir(parents=True,exist_ok=True)
    log=WORK/(label+".log")
    with log.open("w",encoding="utf-8") as handle:
        result=subprocess.run([sys.executable,*map(str,command)],cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text(encoding="utf-8",errors="replace")[-6000:])
        raise SystemExit(result.returncode)
    print(label+": OK",flush=True)


def main():
    if not (WORK/"backbone/config.json").exists():run([BASE/"tests/setup_fixture.py"],"fixture")
    hidden=WORK/"hidden_native"
    if not (hidden/"samples.jsonl").exists():
        run([BASE/"1_forward_token_hidden_states.py","--summary_jsonl",WORK/"summary.jsonl","--step_jsonl",WORK/"steps_labeled.jsonl",
            "--model_path",WORK/"backbone","--output_dir",hidden,"--dtype","float32","--compression","smallest"],"extract")
    for signal in ("text","hidden_states"):
        for task,kind in [("regression","regress_phase_correctness_with_hybrid_loss_kfold_tp"),
                          ("scalar","predict_hard_phase_correctness_scalar_value_head"),
                          ("binary","predict_hard_phase_correctness_binary_classification_head")]:
            command=[BASE/f"2_train_{signal}_{kind}.py","--input_file",WORK/"steps_labeled.jsonl" if signal=="text" else hidden/"samples.jsonl",
                "--output_dir",WORK/f"train_{signal}_{task}","--d_model","8","--nhead","2","--num_layers","1","--dim_feedforward","16",
                "--max_len","256","--max_epochs","1","--patience","1","--batch_size","4","--permutation_repeats","1",
                "--dropout","0","--use_group_kfold","--num_folds","2","--transformer_type","causal"]
            if signal=="text": command += ["--representation_model_path",WORK/"backbone"]
            run(command,f"train_{signal}_{task}")
    run(["-m","unittest","discover","-s","ablation/ablation_1_tokens/tests","-v"],"unit_tests")


if __name__=="__main__":main()
