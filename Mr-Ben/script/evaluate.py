import argparse, os, json, csv
from script.utils import (multi_thread_scoring, 
                            multi_thread_response_generation,
                            process_subject_data,
                            get_mr_score)
from script.discriminative import (sample_subject, flatten_subject, sample_key,
    run_signature, create_scorer, generate_discriminative_response, mark_reason_unavailable)

SUBJECTS = [
    'biology',
    'math',
    'physics',
    'medicine',
    'coding',
    'chemistry',
    'logic'
]
EVAL_KEY = 'Evaluation_Result'

def load_dataset(dataset_path, k_shot, demo_path, samples_per_subset=0, sample_seed=42):
    kshot_data = None
    if k_shot != 0:
        with open(demo_path, encoding='utf-8') as file:
            kshot_data = json.load(file)
    # load corresponding subjects and construct corresponding evaluation prompt
    loaded_dataset = {}
    if os.path.isdir(dataset_path):
        for subject in SUBJECTS:
            if os.path.exists(f"{dataset_path}/{subject}.json"):
                print(f'Loading subject {subject} data ......')
                with open(f"{dataset_path}/{subject}.json", encoding='utf-8') as file:
                    subject_data = json.load(file)
                subject_data = sample_subject(subject_data, samples_per_subset, f'{sample_seed}:{subject}')
                process_subject_data(subject_data, k_shot, kshot_data)   
                loaded_dataset[subject] = subject_data
    return loaded_dataset

def generate_response(client, benchmark, model_name, temperature, top_p, max_tokens, stop_token_ids, max_completion_tokens, unscored_save_path, max_workers):
    results = {}
    for subject in benchmark:
        results[subject] = []
        print(f"Generating answers of {subject} ...... ")
        all_queries = []
        if type(benchmark[subject]) == list:
            for qs_dict in benchmark[subject]:
                if not qs_dict.get(EVAL_KEY, {}).get("evaluation_raw_response"):
                    all_queries.append(qs_dict)
        else:
            for question_uuid in benchmark[subject]:
                for qs_dict in benchmark[subject][question_uuid]:
                    all_queries.append(qs_dict)
        # these query dict should be modified and contain the desired response results
        multi_thread_response_generation(all_queries, 
                                         client, 
                                         model_name, 
                                         temperature, 
                                         top_p, 
                                         max_tokens, 
                                         stop_token_ids,
                                         max_completion_tokens, 
                                         EVAL_KEY,
                                         max_workers, progress_desc=f'Generating {subject}')
        if type(benchmark[subject]) == list:
            results[subject] = benchmark[subject]
        else:
            results[subject] = all_queries 
        with open(unscored_save_path, 'w', encoding='utf-8') as file:
            json.dump(results, file, indent=2, ensure_ascii=False)
    return results

def score_error_reason(score_client, score_model, eval_results, scored_save_path, max_workers): 
    step_mapper = {f"step {i}": f"{i}"  for i in range(30)}
    for subject in eval_results:
        for data in eval_results[subject]:
            # We only need to score incorrect solutions with correctly predicted first error step
            data['Need_Error_Reason_Review'] = False
            if data['Model_Solution_Correctness'] == 'incorrect':
                if 'incorrect' in data[EVAL_KEY]['solution_correctness'].strip().lower():
                    if subject == 'coding':
                        # for coding task, the first error step is only a rough indicator and should be scored by scoring model or annotator
                        data['Need_Error_Reason_Review'] = True
                        continue
                    if data[EVAL_KEY]['first_error_step'].strip().isdigit():
                        error_step_pred = data[EVAL_KEY]['first_error_step'].strip()
                    # update the detection heuristics
                    else:
                        step_key = data[EVAL_KEY]['first_error_step'].strip().lower()
                        step_key = ''.join([char for char in step_key if char.isalnum() or char == ' '])
                        if step_key in step_mapper:
                            error_step_pred = step_mapper[step_key]
                        else:
                            error_step_pred = ''
                    if error_step_pred == data['Model_Solution_First_Error_Step']:
                        data['Need_Error_Reason_Review'] = True
    # score with gpt4 
    for subject in eval_results:
        print(f"scoring answers of {subject} ......")
        to_be_scored_data = []
        for data in eval_results[subject]:
            # save the gpt4 score results so that we can recover from any breaks without re-querying
            if (data['Need_Error_Reason_Review'] and 'Error_Reason_Correctness_Analysis' not in data) or \
                ('Error_Reason_Correctness_Analysis' in data and not data['Error_Reason_Correctness_Analysis']['scoring_raw_response']):
                to_be_scored_data.append(data)
        # by default we use gpt4 turbo for scoring in greedy sampling setting
        multi_thread_scoring(to_be_scored_data, score_client, subject, score_model, max_workers)
        with open(scored_save_path, 'w', encoding='utf-8') as file:
            json.dump(eval_results, file, indent=2, ensure_ascii=False)
    return eval_results

def calculate_mr_score(scored_eval_results):
    mr_score_stats, mr_scores = {}, {}
    step_mapper = {f"step {i}": f"{i}"  for i in range(30)}
    for subject in scored_eval_results:
        task1_true_positive, task1_true_negative = 0, 0
        correct_sol_num, incorrect_sol_num = 0, 0 
        task2_accy, task3_accy_auto = 0, 0    
        for data in scored_eval_results[subject]:
            if data['Model_Solution_Correctness'] == 'correct':
                correct_sol_num +=1
            else:
                incorrect_sol_num +=1 
            correctness_pred = data[EVAL_KEY]['solution_correctness'].strip().lower()
            correctness_pred = ''.join([char for char in correctness_pred if char.isalpha()])
            if data['Model_Solution_Correctness'] == correctness_pred:
                if data['Model_Solution_Correctness'] == 'correct':
                    task1_true_positive +=1
                else:
                    task1_true_negative +=1
                    # only if the solution is incorrect and the model agrees on the incorrectness do 
                    # we look into task2 and task3 performance. Note for coding task, it is hard to pinpoint
                    # the exact location of the first error step. We instead use the line as a rough indicator 
                    # and leave the judgement of the error reason to the scoring model or annotator. 
                    if subject == 'coding':
                        if 'correct' in data['Error_Reason_Correctness_Analysis']['error_reason_correctness'].lower():
                            task2_accy += 1
                            task3_accy_auto +=1
                            continue
                    if data[EVAL_KEY]['first_error_step'].strip().isdigit():
                        error_step_pred = data[EVAL_KEY]['first_error_step']
                    else:
                        step_key = data[EVAL_KEY]['first_error_step'].strip().lower()
                        step_key = ''.join([char for char in step_key if char.isalnum() or char == ' '])
                        if step_key in step_mapper:
                            error_step_pred = step_mapper[step_key]
                        else:
                            error_step_pred = ''
                    if error_step_pred == data['Model_Solution_First_Error_Step']:
                        task2_accy += 1
                        if 'correct' in data['Error_Reason_Correctness_Analysis']['error_reason_correctness'].lower():
                            task3_accy_auto +=1
        mr_score_stats[subject] = {
            't1-tp': task1_true_positive,
            't1-tn': task1_true_negative,
            't2_corr_num': task2_accy,
            't3_corr_num_auto': task3_accy_auto,
            'correct_sol_num': correct_sol_num,
            'incorrect_sol_num': incorrect_sol_num
        }
    for subject in mr_score_stats:
        mr_scores[subject] = get_mr_score(mr_score_stats[subject])
    return mr_scores
            


def restore_cached_results(benchmark, paths, args):
    """Restore only selected samples and compatible model/configuration results."""
    if args.overwrite:
        return
    signature = run_signature(args)
    cached = {}
    # Scored results take precedence over unscored results.
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path, encoding='utf-8') as handle:
            stored = json.load(handle)
        for subject, rows in stored.items():
            for row in rows:
                cached[(subject, sample_key(row))] = row
    for subject, data in benchmark.items():
        for row in flatten_subject(data):
            old = cached.get((subject, sample_key(row)))
            if old is None or not old.get(EVAL_KEY, {}).get('evaluation_raw_response'):
                continue
            raw = old[EVAL_KEY]['evaluation_raw_response']
            if old[EVAL_KEY].get('evaluated_model') != args.eval_model_name:
                raise ValueError('Cached model differs; choose another output_dir or --overwrite')
            if args.eval_backend == 'critic':
                compatible = not raw.startswith('Solution Analysis: Discriminative scoring;')
            else:
                compatible = f'signature={signature};' in raw
            if not compatible:
                raise ValueError('Cached scoring configuration differs; choose another output_dir or --overwrite')
            row[EVAL_KEY] = old[EVAL_KEY]
            for key in ('Need_Error_Reason_Review', 'Error_Reason_Correctness_Analysis'):
                if key in old:
                    row[key] = old[key]
    # Keep lists so the original generator skips complete cached rows.
    for subject in benchmark:
        benchmark[subject] = flatten_subject(benchmark[subject])


def validate_args(args):
    if args.samples_per_subset < 0:
        raise ValueError('samples_per_subset must be nonnegative (0 means all)')
    if args.max_scoring_length < 1 or args.confidence_chunk_size < 1:
        raise ValueError('Scoring length and chunk size must be positive')
    import math
    if not math.isfinite(args.step_threshold):
        raise ValueError('step_threshold must be finite')
    if args.eval_backend in ('critic', 'rlhflow') and not args.eval_base_url:
        raise ValueError('--eval_base_url is required for critic and rlhflow')
    if args.eval_backend == 'critic' and not (args.score_base_url and args.score_model_name):
        raise ValueError('--score_base_url and --score_model_name are required for critic')
    if args.eval_backend == 'transformer' and not (args.checkpoint_path and args.confidence_model_path):
        raise ValueError('transformer requires --checkpoint_path and --confidence_model_path')
    from script.discriminative import scoring_gpu_groups
    groups = scoring_gpu_groups(args.scoring_device)
    if groups and args.eval_backend != 'prm':
        raise ValueError('Grouped scoring_device is only supported with --eval_backend prm')
    if args.eval_backend != 'critic' and args.shot_num:
        raise ValueError('Discriminative scoring requires --shot_num 0; critic demos do not apply')


def save_mr_scores_csv(path, model_name, mr_scores):
    """One model per file; subset percentages and mean match console output."""
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['model', *mr_scores.keys(), 'average'])
        writer.writerow([model_name,
                         *(round(score * 100, 1) for score in mr_scores.values()),
                         round(sum(mr_scores.values()) * 100 / len(mr_scores), 1)])


def main(args):
    validate_args(args)
    succint_model_name = args.eval_model_name.replace('\\', '/').rstrip('/').split('/')[-1]
    unscored_save_path = f"{args.output_dir}/{succint_model_name}_{args.shot_num}shot_cot_True_eval_results.json"
    scored_save_path = f"{args.output_dir}/{succint_model_name}_{args.shot_num}shot_cot_True_scored_eval_results.json"    
    os.makedirs(args.output_dir, exist_ok=True)
    # load the MR-BEAN dataset and construct the corresponding evaluation prompts
    mr_bean_dataset = load_dataset(args.dataset_path, args.shot_num, args.demo_path,
                                  args.samples_per_subset, args.sample_seed)
    if not mr_bean_dataset:
        raise ValueError('No MR-Ben subject JSON files found in dataset_path')
    restore_cached_results(mr_bean_dataset, [unscored_save_path, scored_save_path], args)
    if args.eval_backend == 'critic':
        from openai import OpenAI
        eval_client = OpenAI(base_url=args.eval_base_url, api_key=args.eval_api_key)
        mr_bean_eval_results = generate_response(eval_client, 
                                             mr_bean_dataset,
                                             args.eval_model_name, 
                                             args.temperature,
                                             args.top_p,
                                             args.max_tokens,
                                             args.stop_token_ids,
                                             args.max_completion_tokens,
                                             unscored_save_path,
                                             args.max_workers)
        score_client = OpenAI(base_url=args.score_base_url, api_key=args.score_api_key)
        scored_mr_bean_eval_results = score_error_reason(score_client, args.score_model_name, mr_bean_eval_results, scored_save_path, args.max_workers)
    else:
        signature = run_signature(args)
        pending = any(f'signature={signature};' not in row.get(EVAL_KEY, {}).get('evaluation_raw_response', '')
                      for data in mr_bean_dataset.values() for row in flatten_subject(data))
        scorer = create_scorer(args) if pending else None
        try:
            mr_bean_eval_results = generate_discriminative_response(
                scorer, mr_bean_dataset, args, unscored_save_path, EVAL_KEY)
        finally:
            if hasattr(scorer, 'close'):
                scorer.close()
        scored_mr_bean_eval_results = mark_reason_unavailable(mr_bean_eval_results)
        with open(scored_save_path, 'w', encoding='utf-8') as handle:
            json.dump(scored_mr_bean_eval_results, handle, indent=2, ensure_ascii=False)
    mr_scores = calculate_mr_score(scored_mr_bean_eval_results)
    sum_mr_score = 0
    for key in mr_scores:
        print(f"{key}: {round(mr_scores[key]*100, 1)}") 
        sum_mr_score += mr_scores[key]
    print('Average MR-Score:', round(sum_mr_score*100/len(mr_scores), 1))
    save_mr_scores_csv(
        f"{args.output_dir}/{succint_model_name}_{args.shot_num}shot_cot_True_mr_scores.csv",
        args.eval_model_name, mr_scores)
    return mr_scores



def build_parser():
    parser = argparse.ArgumentParser(description="Evaluate open sourced models on MR.BEAN benchmark")
    parser.add_argument('--eval_base_url', type=str, default=None, help='The base url to the openAI-api compatible server of the evaluated model')
    parser.add_argument('--eval_api_key', type=str, required=False, help='The potential api-key to the api server of the evaluated model', default='placeholder')
    parser.add_argument('--eval_model_name', type=str, required=True, help='The name of the evaluated model, for local open-sourced model please provide absolute path to the model') 
    parser.add_argument('--score_base_url', type=str, default=None, help='The base url to the openAI-api compatible server for scoring the error reason')
    parser.add_argument('--score_api_key', type=str, required=False, help='The potential api-key to the api server for scoring the error reason', default='')
    parser.add_argument('--score_model_name', type=str, default=None, help='The name of the scoring model. We recommend using gpt-4-turbo')
    parser.add_argument('--dataset_path', type=str, required=True, help='Path to the MR.BEAN dataset directory')
    parser.add_argument('--output_dir', '-o', type=str, required=True, help='Output directory for saving evaluation results')
    parser.add_argument('--temperature', '-t', type=float, required=False, default=0.0,  help='Temperature for sampling')
    parser.add_argument('--top_p', '-p', type=float, required=False, default=0.9, help='Top-p threshold for sampling')
    parser.add_argument('--max_tokens', '-m', type=int, required=False, default=None, help='Max token numbers to generate during sampling')
    parser.add_argument('--stop_token_ids', type=int, required=False,  nargs="+", help='List of stop token ids because default tokenizer used by vllm might not be using correct stop tokens in chat models.')
    parser.add_argument('--max_completion_tokens', type=int, required=False, default=8192, help='An upper bound for the number of tokens that can be generated for a completion, including visible output tokens and reasoning tokens. You might need this for o1 series of models.')
    parser.add_argument('--shot_num', '-k', type=int, required=False, default=0, help='The number of demonstrations for evaluated model')
    parser.add_argument('--demo_path', type=str, required=False, default='', help='The path to the few shot demo file for evaluation')
    parser.add_argument('--max_workers', type=int, required=False, default=5, help='The number of multi-thread workers for api requests')
    parser.add_argument('--eval_backend', choices=['critic', 'rlhflow', 'prm', 'transformer'], default='critic')
    parser.add_argument('--samples_per_subset', type=int, default=0, help='Random question-solution pairs per subject; 0=all, capped at subject size')
    parser.add_argument('--sample_seed', type=int, default=42)
    parser.add_argument('--step_threshold', type=float, default=0.5, help='Steps with score <= threshold are incorrect (local PRM/Transformer)')
    parser.add_argument('--prm_name', default='qwen2.5-math-prm-7b', help='Backend registered in scripts/transformer_bon/prms')
    parser.add_argument('--prm_positive_token', default=None)
    parser.add_argument('--scoring_device', default='auto', help='Device for local PRM or confidence language model; PRM also accepts DP/TP groups: 0,1;2,3')
    parser.add_argument('--dtype', choices=['auto', 'float32', 'float16', 'bfloat16'], default='auto')
    parser.add_argument('--trust_remote_code', action='store_true')
    parser.add_argument('--max_scoring_length', type=int, default=16384)
    parser.add_argument('--checkpoint_path', default=None)
    parser.add_argument('--confidence_model_path', default=None, help='Language model for teacher-forced token confidence on existing solutions')
    parser.add_argument('--training_metrics_json', default=None)
    parser.add_argument('--transformer_type', choices=['auto', 'causal', 'bidirectional'], default='auto')
    parser.add_argument('--fold_index', type=int, default=None)
    parser.add_argument('--value_device', default='auto')
    parser.add_argument('--enable_thinking', choices=['true', 'false'], default=None)
    parser.add_argument('--confidence_chunk_size', type=int, default=256)
    parser.add_argument('--legacy_script_path', default=None)
    parser.add_argument('--overwrite', action='store_true', help='Ignore existing outputs and recompute selected samples')
    return parser


if __name__ == '__main__':
    args = build_parser().parse_args()
    main(args)
