"""Read-only checks for completed 1.4 rollouts reused by ReProbe (12/0.8)."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ReProbe'))
from bestofn_optimized.phase_uhead_io import load_rollout_jobs
DATASETS = ['aime', 'math', 'gpqa_diamond', 'calendar', 'meeting', 'logical_deduction_five_objects', 'causal_judgement']
SOURCE_RESULT_DIR = 'Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1'

def check_inputs(results_root, source_result_dir=SOURCE_RESULT_DIR, datasets=DATASETS):
    results_root=Path(results_root)
    errors=[]
    for dataset in datasets:
        folder=results_root/(dataset+'_12_0.8')/source_result_dir
        try:
            for name in ('summary.jsonl','steps.jsonl'):
                if not (folder/name).is_file():
                    raise FileNotFoundError(folder/name)
            jobs=load_rollout_jobs(folder/'summary.jsonl',folder/'steps.jsonl')
            valid=sum(job.input_error is None for job in jobs)
            if not valid:
                raise ValueError('No rollout has text, matching steps and phase_frontier == 2')
            print(f'[CHECK] {dataset}: {len(jobs)} rollouts, {valid} valid, {len(jobs)-valid} input errors')
            if valid != len(jobs):
                print(f'[WARN] {dataset}: invalid rollout inputs will be reported by the existing evaluator',file=sys.stderr)
        except (OSError,ValueError,TypeError,KeyError) as exc:
            errors.append(f'{dataset}: {exc}')
    if errors:
        raise ValueError('Input checks failed; no GPU work has started:\n'+'\n'.join(errors))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results_root',type=Path,default=ROOT/'results/eval/best_of_n_prms/Qwen3-8B')
    parser.add_argument('--source_result_dir',default=SOURCE_RESULT_DIR)
    args=parser.parse_args()
    try:
        check_inputs(args.results_root,args.source_result_dir)
    except (OSError,ValueError) as exc:
        print(str(exc),file=sys.stderr)
        return 1
    return 0

if __name__=='__main__':
    sys.exit(main())
