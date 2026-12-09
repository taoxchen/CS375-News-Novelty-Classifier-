''' Melanie
    Taken from Lab 7, creates embeddings from text using the E5 encoder
'''

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, logging
logging.set_verbosity_error()

# Load the E5 encoder.
model_name = "intfloat/e5-small-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.eval()

def cosine_similarity(a:list[float], b:list[float]) -> float:
    """ Compute the cosine similarity between two lists of floats. """
    a_tensor = torch.tensor(a)
    b_tensor = torch.tensor(b)
    return F.cosine_similarity(a_tensor, b_tensor, dim=0).item()

def embed_sentence(sent:str, query=True) -> list[float]:
    """ 
    Given a string, return its embedding as a list of floats.
    If query is True, embed as a query; otherwise, embed as a normal sentence.
    """
    # The E5 model was trained with "query: " or "passage: " as a prefix
    prefix = "query: " if query else "passage: "
    inputs = tokenizer([prefix + sent], padding=True, truncation=True, max_length=512, return_tensors="pt")
    # Run the encoder.
    with torch.no_grad():
        outputs = model(**inputs)
    # E5 suggests averaging the non-padding tokens, so let's do it!
    mask = inputs["attention_mask"].unsqueeze(-1).float()
    pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1)
    # L2 norm -- then convert to a list of floats for easier JSON and understanding.
    return F.normalize(pooled, p=2, dim=1)[0].detach().numpy().astype(np.float64).tolist()
