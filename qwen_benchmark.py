import torch
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer, GenerationConfig
import json
import pandas as pd
from tqdm import tqdm
from transformers.pipelines.pt_utils import KeyDataset

# ID = "Qwen/Qwen3.8-27B"
ID = "Qwen/Qwen3-1.7B"

# Create the generation pipeline.
tokenizer = AutoTokenizer.from_pretrained(ID, local_files_only=False)
print("loading model")
model = AutoModelForCausalLM.from_pretrained(ID, device_map="auto", local_files_only=False, torch_dtype=torch.bfloat16)
config = GenerationConfig(
    do_sample = False,
    max_new_tokens = 20,
)
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
# if torch.cuda.is_available(): 
#     model = torch.compile(model)

def create_prompt(sources, target):
    source_in = ""
    for source in sources:
        source_in += source

    #zero shot 
    messages = [
        {"role": "system", "content": "Classify this text into either novel, or non-novel based on the three source articles. Only produce the exact label."},
        {"role" : "user", "content" : f"Sources {source_in}. Target: {target}"}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False, #just injects a closed thinking block
    )

    return prompt



def classify_split(model, split, dataset_path):

     with open(dataset_path, "r", encoding="utf-8") as ds_file:

        #build df from dataset
        dataset = json.load(ds_file)
        df2 = pd.DataFrame(dataset).drop(columns=["novelty", "topic", "title"])
        df2 = df2.explode("targets", ignore_index=True).rename(columns={"targets":"target"})
        idx = df2.groupby("event_id", sort=False).cumcount()
        df2["target_ids"] = df2["event_id"] + "TGT" + idx.astype(str).str.zfill(3)
        df2 = df2[df2["split"] == split].copy()

        #build prompts 
        prompts = []
        target_ids = []
        for _, row in df2.head(1).iterrows():
            prompts.append(create_prompt( row["context"], row["target"]))
            target_ids.append(row["target_ids"])
        print("prompts created")

        for prompt in tqdm(prompts):
            outputs = pipe(prompt, return_full_text=False, generation_config=config)
            novelty = [out[0]["generated_text"] for out in outputs]

        mapped = [1 if s == "novel" else 0 for s in novelty]
        return {"target_ids":target_ids, "novelty":mapped}


output = classify_split(ID, "test", "dataset.json")
print(output)

with open("output.json", "w", encoding="utf-8") as f:
    json.dump(output, f)
