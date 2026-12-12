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


def calc_prob(tokens):
    nov = sum(math.exp(lp) for t, lp in tokens if t.strip().lower().startswith("nov"))
    non = sum(math.exp(lp) for t, lp in tokens if t.strip().lower().startswith("non"))
    if nov + non == 0:
        return 0.5  
    return nov / (nov + non)
 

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
    top10 = [[(lp.decoded_token, lp.logprob)for lp in out.outputs[0].logprobs[0].values()] for out in outputs]
    scores  = [calc_prob(x) for x in top10]
    mapped = [1 if s > .5 else 0 for s in scores] #this is where I set the threshold, .5 mimics the models temp 0 selection, I take into the prob mass of capitlized and not tokens
    return {"target_ids": target_ids, "novelty": mapped, "top10" : top10, "scores": scores}



def run(ID, split, prompts):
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
        max_tokens=1, 
        logprobs=10
    )
    
    for prompt_id, system_prompt in prompts.items():
        with open("outputs/final_fixed_sweep.txt", "a") as results:
            t0 = time.perf_counter()
            output = classify_split(model, tokenizer, params, split, "../dataset.json", system_prompt)
            elapsed = time.perf_counter() - t0
            file_name = f"modelsweep_{prompt_id}_{ID.split("/")[6]}_{split}"
            with open(f"outputs/{file_name}.json", "w") as f:
                json.dump(output, f)
        
            scores = evaluate_scores(f"outputs/{file_name}.json")
            total_misses = sum(1 for s in output["scores"] if s == 0.5)
            results.write(f"prompt: {prompt_id}\n{scores}\nmodel: {ID}\nwall time: {elapsed}\nsplit: {split}\ntotal misses: {total_misses}\n\n")

if __name__ == "__main__":
    #ID = "/shared/cp15/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    #ID = "/shared/cp15/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    #ID = "/shared/cp15/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    ID = "/shared/cp15/.cache/huggingface/hub/models--Qwen--Qwen3.5-27B/snapshots/81a287ca484a5e71148f5beb7f367bb5286d70f9"
    run(ID, "dev", PROMPTS)