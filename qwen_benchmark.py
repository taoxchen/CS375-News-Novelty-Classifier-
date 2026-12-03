import torch
from transformers import pipeline, BitsAndBytesConfig, AutoModelForCausalLM, AutoTokenizer

ID = "Qwen/Qwen3.8-27B"

#from lab 6 
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                  # enable 4-bit quantization
    bnb_4bit_quant_type="nf4",          # use "normal float 4" quantization
    bnb_4bit_compute_dtype=torch.float16,  # compute in half precision
)

# Create the generation pipeline.
tokenizer = AutoTokenizer.from_pretrained(ID, local_files_only=False)
model = AutoModelForCausalLM.from_pretrained(ID, device_map="auto",  quantization_config=bnb_config, local_files_only=False)
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)

while True:
    usr_in = input("ask a question:")
    output = pipe(usr_in, max_new_tokens=200)
    print(output[0]['generated_text'])