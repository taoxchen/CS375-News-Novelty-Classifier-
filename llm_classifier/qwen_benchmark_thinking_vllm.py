import json
import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.config import ReasoningConfig

#run on better node: srun --partition=gpmoo-a --gres=gpu:1 --pty bash

ID = "/shared/cp15/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

no_end_tag = 0

def create_prompt(tokenizer, sources, target):
    source_in = ""
    source_num = 1
    for source in sources:
        source_in += f"Source {source_num}: {source}\n"
        source_num +=1

    messages = [
        {"role": "system", "content": """You are labeling document-level novelty for news articles, following the TAP-DLND annotation guidelines.
            The three source documents are the reader's prior knowledge for this event. Judge the target document solely by information coverage relative to those sources.
            Labeling rules:
            1. Label non-novel if the target's semantic content significantly overlaps with the source documents. Different wording, compression, or another outlet retelling the same facts is still non-novel.
            2. Label novel if the target's semantic content as well as intent (direction of reporting) significantly differs from the source documents (minimum or no information overlap). It may be an update on the same event or describe a post-event situation with substantial new information.
            3. Same event alone is not enough for novel; there must be substantial new information or a clearly different reporting direction.
            Output exactly one label: novel or non-novel"""
        },       
        {"role" : "user", "content" : f"Sources {source_in}. Target: {target}"}

    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )

    return prompt

def remove_thinking(text):
    global no_end_tag
    parts = text.split("</think>")
    if len(parts) == 1: 
        no_end_tag += 1
    return parts[-1].strip()


def classify_split(llm, tokenizer, params, split, dataset_path):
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
        prompts.append(create_prompt(tokenizer, row["context"], row["target"]))
        target_ids.append(row["target_ids"])

    outputs = llm.generate(prompts, params)
    novelty = [out.outputs[0].text for out in outputs]
    print(novelty)
    mapped = [1 if remove_thinking(s) == "novel" else 0 for s in novelty]
    return {"target_ids": target_ids, "novelty": mapped}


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
        reasoning_config=ReasoningConfig(
            reasoning_start_str="<think>",
            reasoning_end_str="</think>",
        )
    )

    params = SamplingParams(
        temperature=0, 
        max_tokens=1032, 
        thinking_token_budget=1024,
    )

    output = classify_split(model, tokenizer, params, "dev", "../dataset.json")
    print(output)

    with open("output_thinking_dev_4B_test3_temp0.json", "w") as f:
        json.dump(output, f)

    print(f"messed up: count {no_end_tag}")
