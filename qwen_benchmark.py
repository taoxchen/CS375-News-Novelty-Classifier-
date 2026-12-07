import torch
from transformers import pipeline, BitsAndBytesConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig
import json
import pandas as pd
from evaluate import evaluate_scores
from tqdm import tqdm

# ID = "Qwen/Qwen3.8-27B"
ID = "Qwen/Qwen3-1.7B"

#examples
example_sources = [
            "The incident took place around 11 pm when Jagdalpur-Bhubaneswar Express was going to Bhubaneswar. Bhubaneswar: 7 coaches of the train headed to Bhubaneswar derails Incident took place around 11 pm Reason behind the incident yet to be ascertained Twelve people were killed as seven coaches and the engine of the Jagdalpur-Bhubaneswar Express ran off the tracks near Kuneru station in Vizianagaram district of Andhra Pradesh tonight.The incident took place around 11 pm when the train was going to Bhubaneswar.\"Seven coaches and the engine of the 18448 Jagdalpur-Bhubaneswar Express derailed near Kuneru station. Besides the engine, the luggage van, two general coaches, two sleeper coaches, one AC three tier coach and an AC two tier coach derailed,\" Chief PRO of East Cost Railway J P Mishra said.\"According to doctors at the site, 12 people have died in the incident,\" he said.\"Four accident relief vans have been sent to the accident site. The reason behind the incident is yet to be ascertained,\" the official said.Rayagada Sub-collector Muralidhar Swain claimed, \"Around 100 people are feared injured. The casualty may go up as many people are trapped.\"\"Total 4 accident relief vans rushed from different places. Priority is treatment, shifting of injured passengers to nearest hospital. @sureshpprabhu personally monitoring situation, directed senior officials to reach site immediately, ensure prompt rescue and relief ops,\" the railway ministry said in a series of tweets. 2/Helpline nos at Rayagada:BSNL LAND LINE NO.06856-223400, 06856-223500 BSNL MOBILES 09439741181, 09439741071, AIRTEL 07681878777 — Ministry of Railways (@RailMinIndia) January 21, 2017 3/Help line nos at Vizianagaram , RLY NO. 83331, 83332, 83333, 83334 BSNL LAND LINE: 08922-221202, 08922-221206 — Ministry of Railways (@RailMinIndia) January 21, 2017 4/MOBILE NOS. 08500358610, 08500358712 — Ministry of Railways (@RailMinIndia) January 21, 2017 5/Help line nos. at Visakhapatnam RLY NO. 83003, 83005, 83006, BSNL LAND LINE NO. 0891-2746344, 0891-2746330 — Ministry of Railways (@RailMinIndia) January 21, 2017 Trending",
            "At least 23 people were killed and several others injured nine coaches and the engine of the Jagdalpur-Bhubaneswar Hirakhand Express ran off the tracks near Kuneru station in Vizianagaram district of Andhra Pradesh late Saturday night.\nIndian Railways spokesperson Anil Saxena confirmed this news to ANI.\nThe incident took place around 11 pm when the train was going to Bhubaneswar.\n\"This incident took place in Vijayanagaram district in Andhra Pradesh. 23 people are dead reportedly and 36 people are injured,\" he said.\nSaxena further said that Railway Minister Suresh Prabhu is constantly monitoring the situation and is giving orders.\n\"Our officials have reached on the spot. As of now, our efforts are to run this operation as soon as possible so that injured people get benefit of it. We will investigate the reason for the train derailment,\" he added.\nIn the wake of the accident, seven express trains and few passenger trains have also been diverted.\nThe Ministry of Railways has also issued the following helpline numbers.\nHelpline numbers at Rayagada: 06856-223400, 06856-223500 ,09439741181, 09439741071, 07681878777.\nHelpline numbers at Vizianagaram: Railway numbers: 83331, 83332, 83333, 83334, 08922-221202, 08922-221206, 08500358610, 08500358712.\nHelpline numbers at Visakhapatnam: Railway numbers: 83003, 83005, 83006, 0891-2746344, 0891-2746330.",
            "27 killed in Andhra train derailment IANS (file Photo) \n\nAt least 27 people were killed and over 50 others injured when   in Andhra Pradesh's Vizianagaram district, police said. \nThe incident occurred on Saturday night at 11.30 p.m., near Kuneru station. The train was enroute to Odisha's capital city Bhubaneswar from Jagdalpur, Chhattisgarh. According to Chief Public Relations Officer of East Coast Railway J.P. Mishra, seven coaches -- luggage van,   coaches, one AC three tier coach, one AC two tier coach -- and the engine derailed.\"Four accident relief vans have been sent to the accident site. The reason behind the incident is yet to be ascertained,\" Mishra said. Army personnel has also been deployed to carry out rescue operations. According to the Railways Ministry, 13 unaffected coaches left the accident site carrying passengers via Sambalpur and Angul. Bus services were also arranged for the passengers. Officials said 22 injured were shifted to Parvathipuram government hospital. Seven patients were referred to Kin George Hospital of Visakhapatnam while seven were discharged after first aid. A total of 32 injured were brought to Rayagada district hospital.   operations.\"All   the ministry said. Railways Minister Suresh Prabhu was personally monitoring the situation. The train had departed from Jagdalpur at 3 p.m. on Saturday and was scheduled to reach Bhubaneswar at 8.25 a.m. on Sunday. It off the track minutes after it entered Andhra Pradesh from Odisha   Odisha.  -2490670."
]


example_target = '''
Twelve people were killed as seven coaches and the engine of the Jagdalpur-Bhubaneswar Express derailed near Kuneru station in Vizianagaram district of Andhra Pradesh during the intervening night between Saturday and Sunday. 
The incident took place around 11 pm when the train was going to Bhubaneswar. 
"Seven coaches and the engine of the 18448 Jagdalpur-Bhubaneswar Express derailed near Kuneru station. Besides the engine, the luggage van, two general coaches, two sleeper coaches, one AC three tier coach and an AC two tier coach derailed," Chief PRO of East Cost Railway J P Mishra said. 
"According to doctors at the site, twelve people have died in the incident," he said. 
"Four accident relief vans have been sent to the accident site. The reason behind the incident is yet to be ascertained," the official said. 
However, Rayagada Sub-collector Muralidhar Swain claimed, "Around 100 people are feared injured. The casualty may go up as many people are trapped." 
"Total four accident relief vans rushed from different places. Priority is treatment, shifting of injured passengers to nearest hospital. @sureshpprabhu personally monitoring situation, directed senior officials to reach site immediately, ensure prompt rescue and relief ops," the railway ministry said in a series of tweets. 
"Helpline nos at Rayagada:BSNL LAND LINE NO. 06856-223400, 06856-223500 BSNL MOBILES 09439741181, 09439741071, AIRTEL 07681878777. Help line nos at Vizianagaram, RLY NO. 83331, 83332, 83333, 83334 BSNL LAND LINE: 08922-221202, 08922-221206," it tweeted. 
'''


#from lab 6 
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                  # enable 4-bit quantization
    bnb_4bit_quant_type="nf4",          # use "normal float 4" quantization
    bnb_4bit_compute_dtype=torch.float16,  # compute in half precision
)

# Create the generation pipeline.
tokenizer = AutoTokenizer.from_pretrained(ID, local_files_only=False)
model = AutoModelForCausalLM.from_pretrained(ID, device_map="auto",  quantization_config=bnb_config, local_files_only=False)
config = GenerationConfig(
    do_sample = False,
    max_new_tokens = 20,
    presence_penalty=1.5,
    repetition_penalty=1.0
)

pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)



#takes list of sources, same format as the json, and a target string
def classify(model, sources, target):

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
    
    #config recommened by qwen non thinking per: https://huggingface.co/Qwen/Qwen3.8-27B

    output = pipe(prompt, return_full_text=False, generation_config=config)
    return output[0]['generated_text']




def classify_split(model, split, dataset_path):

     with open(dataset_path, "r") as ds_file:
        dataset = json.load(ds_file)

        df2 = pd.DataFrame(dataset).drop(columns=["novelty", "topic", "title"])
        df2 = df2.explode("targets", ignore_index=True).rename(columns={"targets":"target"})
        idx = df2.groupby("event_id", sort=False).cumcount()
        df2["target_ids"] = df2["event_id"] + "TGT" + idx.astype(str).str.zfill(3)
        df2 = df2[df2["split"] == split].copy()


        target_ids = []
        novelty = []
        for _, row in tqdm(df2.head(100).iterrows()):
            novelty.append(classify(model, row["context"], row["target"]))
            target_ids.append(row["target_ids"])

        mapped = [1 if s == "novel" else 0 for s in novelty]

        return {"target_ids":target_ids, "novelty":mapped}



output = classify_split(ID, "test", "dataset.json")
print(output)

with open("output.json", "w") as f:
    json.dump(output, f)
