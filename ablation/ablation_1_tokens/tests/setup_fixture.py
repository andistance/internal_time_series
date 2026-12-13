"""Generate an offline tiny real Transformers model and labeled trajectories."""
from pathlib import Path
import json
import torch

ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/"tmp/ablation1_smoke"


def main():
    from transformers import LlamaConfig,LlamaForCausalLM,PreTrainedTokenizerFast
    from tokenizers import Tokenizer,models,pre_tokenizers
    modeldir=WORK/"backbone"
    modeldir.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(123)
    model=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=8,intermediate_size=16,num_hidden_layers=1,
        num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=512,bos_token_id=0,eos_token_id=2))
    model.save_pretrained(modeldir,safe_serialization=True)
    backend=Tokenizer(models.WordLevel({"<s>":0,"<unk>":1,"</s>":2,"alpha":3,"beta":4,"gamma":5,"delta":6},unk_token="<unk>"))
    backend.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token="<unk>",bos_token="<s>",eos_token="</s>")
    tokenizer.chat_template="{% for message in messages %}{{ message['content'] }}{% endfor %}"
    tokenizer.save_pretrained(modeldir)
    samples=[]
    summaries=[]
    for i in range(24):
        steps=[dict(step=word,token_avg_confidence=.7,first_token_index=j,phase_frontier=2 if j in (0,3) else 1)
               for j,word in enumerate(["alpha","beta","gamma","delta"])]
        steps[0]["step_prospective_correctness"]=(i%3)/2
        steps[3]["step_prospective_correctness"]=((i+1)%3)/2
        sample=dict(sample_idx=i,problem=f"question {i}",gold_answer="1",difficulty=1,is_correct=bool(i%2),steps=steps)
        samples.append(sample)
        summaries.append({k:v for k,v in sample.items() if k!="steps"}|dict(full_output="\n\n".join(s["step"] for s in steps),num_generated_tokens=4,phase_ranges=[[1,1],[2,4]]))
    for filename,rows in [("steps_labeled.jsonl",samples),("summary.jsonl",summaries)]:
        (WORK/filename).write_text("\n".join(json.dumps(row) for row in rows)+"\n",encoding="utf-8")
    print(WORK)


if __name__=="__main__":main()
