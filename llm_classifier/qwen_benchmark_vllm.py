import json
import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from cur_best_prompt import PROMPTS
import sys
sys.path.insert(0, "..") #ai helped fixed path issues
from evaluate import evaluate_scores
import math
import time

#run on better node: srun -p gpmoo-a --gres=gpu:1 --pty bash

#ID = "/shared/cp15/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
#ID = "/shared/cp15/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
#ID = "/shared/cp15/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
ID = "/shared/cp15/.cache/huggingface/hub/models--Qwen--Qwen3.5-27B/snapshots/81a287ca484a5e71148f5beb7f367bb5286d70f9"

def create_prompt(tokenizer, sources, target, system_prompt):
    source_in = ""
    source_num = 1
    for source in sources:
        source_in += f"Source {source_num}: {source}\n"
        source_num +=1

    messages = [
        system_prompt,     
        {"role" : "user", "content" : f"Sources {source_in}. Target: {target}"}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    return prompt

def remove_thinking(text):
    parts = text.split("</think>")
    return parts[-1].strip().lower()


# good enough way to see models confidence in answer I think
def calc_prob(tokens):
    (t0, l0) = tokens[0]
    (t1, l1) = tokens[1]

    a_nov = t0.strip().lower().startswith("nov")
    b_nov = t1.strip().lower().startswith("nov")
    a_non = t0.strip().lower().startswith("non")
    b_non = t1.strip().lower().startswith("non") 

    #edge cases 
    if a_nov and b_nov:
        return 1.0
    if a_non and b_non:
        return 0.0
    if not ((a_nov or a_non) and (b_nov or b_non)):
        return 0.0

    p0 = math.exp(l0)
    p1 = math.exp(l1)
    prob_novel = (p0 if a_nov else p1) / (p0 + p1) #softmax!
    return prob_novel
 

def classify_split(llm, tokenizer, params, split, dataset_path, system_prompt):
    with open(dataset_path, "r") as ds_file:
        dataset = json.load(ds_file)

    df2 = pd.DataFrame(dataset).drop(columns=["novelty", "topic", "title"])
    df2 = df2.explode("targets", ignore_index=True).rename(columns={"targets": "target"})
    idx = df2.groupby("event_id", sort=False).cumcount()
    df2["target_ids"] = df2["event_id"] + "TGT" + idx.astype(str).str.zfill(3)
    df2 = df2[df2["split"] == split].copy()

    #build prompt list
    prompts = []
    target_ids = []
    for _, row in df2.iterrows():
        prompts.append(create_prompt(tokenizer, row["context"], row["target"], system_prompt))
        target_ids.append(row["target_ids"])

    outputs = llm.generate(prompts, params)
    novelty = [out.outputs[0].text for out in outputs]
    top2 = [[(lp.decoded_token, lp.logprob)for lp in out.outputs[0].logprobs[0].values()] for out in outputs]
    scores  = [calc_prob(x) for x in top2]
    mapped = [1 if remove_thinking(s) == "novel" else 0 for s in novelty]
    return {"target_ids": target_ids, "novelty": mapped, "top2" : top2, "scores": scores}


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(
        ID,
        local_files_only=True,
        trust_remote_code=True
    )

    model = LLM(
        model=ID,
        dtype="bfloat16",
        trust_remote_code=True,
        enable_prefix_caching=True,
        max_model_len=8192,
        gpu_memory_utilization=0.90,
    )

    params = SamplingParams(
        temperature=0, 
        max_tokens=10, 
        logprobs=2
    )
    
    split = "test"
    
    for prompt_id, system_prompt in PROMPTS.items():
        with open("outputs/presentation_modelsweep_results.txt", "a") as results:
            t0 = time.perf_counter()
            output = classify_split(model, tokenizer, params, split, "../dataset.json", system_prompt)
            elapsed = time.perf_counter() - t0
            with open(f"outputs/modelsweep_{prompt_id}.json", "w") as f:
                json.dump(output, f)
        
            scores = evaluate_scores(f"outputs/modelsweep_{prompt_id}.json")
            results.write(f"prompt: {prompt_id} \n {scores} \n model: {ID} \n wall time: {elapsed} \n split: {split} \n\n")
    
