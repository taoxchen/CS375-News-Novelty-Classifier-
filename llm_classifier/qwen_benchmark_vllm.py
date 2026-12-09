import json
import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.config import ReasoningConfig
from prompt_variants_3 import PROMPTS
import sys
sys.path.insert(0, "..")
from evaluate import evaluate_scores

#run on better node: srun -p gpmoo-a --gres=gpu:1 --pty bash

#ID = "/shared/cp15/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
ID = "/shared/cp15/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"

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
    top3 = [[(lp.decoded_token, lp.logprob)for lp in out.outputs[0].logprobs[0].values()] for out in outputs]
    mapped = [1 if remove_thinking(s) == "novel" else 0 for s in novelty]
    return {"target_ids": target_ids, "novelty": mapped, "top3" : top3}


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
        logprobs=20
    )
    

    for prompt_id, system_prompt in PROMPTS.items():
        with open("outputs/results.txt", "a") as results:
            output = classify_split(model, tokenizer, params, "dev", "../dataset.json", system_prompt)
            with open(f"outputs/prompt_{prompt_id}_9B.json", "w") as f:
                json.dump(output, f)
        
            scores = evaluate_scores(f"outputs/prompt_{prompt_id}_9B.json")
            results.write(f"prompt: {prompt_id} \n {scores}")
    
