import re
import xml.etree.ElementTree as ET
from transformers import AutoTokenizer, AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import CountVectorizer
import torch 
import numpy 
from collections import Counter 
from sklearn.metrics import classification_report
import json 
import hashlib 
import os 
from tqdm import tqdm

model_name = "./deberta-v3-base-local"
tokenizer = AutoTokenizer.from_pretrained(model_name)     #loading tokenizer; converts raw text to numbers

device = "cuda" if torch.cuda.is_available() else "cpu"

model = AutoModel.from_pretrained(model_name).to(device)             #loads pretrain model 

#written by tao! 
#embeds/encodes documents! 
def encode_document(document, max_tokens = 512, stride = 64):    

    inputs = tokenizer(
        document, 
        truncation=True,                #cuts off extra token that are longer than the max_token
        max_length= max_tokens,
        stride=stride,                  # 64 token overlap so sentences aren't cut cleanly in half
        return_overflowing_tokens=True, #tells the tokenizer to return any extra tokens that get cut off when your input exceeds
        padding = True,                 #pads every sequence in a batch based on the longest sequence of that specific batch.
        return_tensors="pt",            #model needs pytorch tensors, not lists
    )
    inputs.pop("overflow_to_sample_mapping")         #model doesn't accept this key
    
    inputs = inputs.to(device)

    with torch.no_grad():                            #not training deberta, so no gradients (also needed for .numpy())
        outputs = model(**inputs)                    #one forward pass through all the transformer layers and gives contextual embedding + one vector per token
    last_hidden_states = outputs.last_hidden_state   #grabs the final layer
    #output.last_hidden_states has the shape(batch_size, num_tokens, hidden_dim)

    #mean pooling strat - written by AI
    mask = inputs["attention_mask"].unsqueeze(-1)        # (num_chunks, seq_len, 1)
    
    chunk_vecs = (last_hidden_states * mask).sum(dim=1) / mask.sum(dim=1)   # (num_chunks, 768)

    doc_vec = chunk_vecs.mean(dim=0)                     # average chunks to (768,)
    return (doc_vec / doc_vec.norm()).cpu()                     #


#written by tao! 
def context_embeddings(events): 
    context = {} 

    for ev in events: 
        event_id = ev["event_id"]
        if event_id not in context:
            context[event_id] = torch.stack([encode_document(doc) for doc in ev["context"]])   # (num_articles, 768), one per source article
    return context

#written by tao! 
def target_embeddings(events): 
    targets = {
        ev["event_id"]: [encode_document(i) for i in ev["targets"]]
        for ev in events
    }
    return targets 

#AI Code 
#caches embeddings so you don't need to wait for the run everytime 
def load_and_encode(split):                         # split is "train", "dev", or "test"
    with open("dataset.json", "r", encoding="utf-8") as f:
        events = [ev for ev in json.load(f) if ev["split"] == split]

    # cache name changes if this split's data or the model name changes, so old embeddings aren't reused
    raw = json.dumps(events, indent=4, ensure_ascii=False).encode("utf-8")
    key = hashlib.md5(b"v2-per-article-context" + model_name.encode() + raw).hexdigest()[:8]
    cache_path = f"{split}_dataset_{key}.pt"        # ex: train_dataset_1a2b3c4d.pt

    if os.path.exists(cache_path): 
        print("loading cached embeddings from", cache_path)
        cache = torch.load(cache_path)
    else: 
        print("no cache found, encoding", split)
        cache = {"context": context_embeddings(events), "targets": target_embeddings(events)}
        torch.save(cache, cache_path)
        print("saved embeddings to", cache_path)

    return events, cache["context"], cache["targets"]

#written by tao! 
def similarity_features(context_vec, target_vec): 
    cosine_similarity_score = [] 
    for i in context_vec: 
        cosine_similarity_score.append(float(i @ target_vec))

    return {
        "mean": sum(cosine_similarity_score) / len(cosine_similarity_score),
        "max": max(cosine_similarity_score),
        "min": min(cosine_similarity_score),
    }

#written by tao! 
#used for both train and dev
def build_features(split):
    events, context, targets = load_and_encode(split)

    X = []
    Y = []

    #
    for ev in events: 
        event_id = ev["event_id"]
        context_articles = context[event_id]
        context_vec = context_articles.mean(dim=0)

        for target_vec, novelty in zip(targets[event_id], ev["novelty"]):   #loops through target_vec and novelty for X and Y
            f = similarity_features(context_articles, target_vec)
            sims = torch.tensor([f["mean"], f["max"], f["min"]])           # torch.cat needs a tensor, not a list

            combined_vec = combined_vec = torch.cat((
                torch.abs(context_vec - target_vec),   # where they differ
                context_vec * target_vec,              # where they agree
                sims
            ), dim=-1)
            X.append(combined_vec.numpy())
            Y.append(novelty)

    return X, Y


#written by tao! 
#separates the predictions by event_id
def result(events, target_embeds, results):
    result = []
    start = 0       # results is one long list, in the same order as the events

    for ev in events:
        event_id = ev["event_id"]
        end = start + len(target_embeds[event_id])      # number of targets in this event

        #event_obj was AI-generated
        event_obj = {
            "target_ids": [f"{event_id}TGT{i:03d}" for i in range(end - start)],   # ex: ACCE001TGT000, same numbering as evaluate.py
            "novelty" : results[start:end].tolist()      # predicted novelty for each target
        }
        result.append(event_obj)
        start = end

    return result

#written by tao! 
if __name__ == "__main__":

    X_train, Y_train = build_features("train")
    X_dev, Y_dev = build_features("dev")

    clf = LogisticRegression(max_iter=1000)    # creates a Logistic Regression object
    clf.fit(X_train, Y_train)       # trains the model using gradient descent
    #no need for vectorizer because Deberta embeds it! 

    dev_prediction = clf.predict(X_dev)
    dev_accuracy = clf.score(X_dev, Y_dev)

    count = Counter(Y_dev)
    total = len(Y_dev)

    #ratio of novel / non-novel
    p = {}
    for label, n in count.items():
        p[label] = n / total    
    print(p)
    #shows all the 0s and 1s 
    print(Counter(dev_prediction.tolist()))
    #dev accuracy
    print("dev accuracy:", dev_accuracy)
    #
    print(classification_report(Y_dev, dev_prediction))

    #for dev
    dev_events, dev_context, dev_targets = load_and_encode("dev")     # uses the cache; dev_context is not really used
    dev_results = result(dev_events, dev_targets, dev_prediction)

    with open("dev_result3.json", "w", encoding="utf-8") as out:
        json.dump(dev_results, out, indent=4, ensure_ascii=False)

    X_test, Y_test = build_features("test")

    test_prediction = clf.predict(X_test)
    print("test accuracy:", clf.score(X_test, Y_test))
    print(classification_report(Y_test, test_prediction, zero_division=0))

    test_events, test_context, test_targets = load_and_encode("test")     # uses the cache
    test_results = result(test_events, test_targets, test_prediction)

    with open("test_result3.json", "w", encoding="utf-8") as out:
        json.dump(test_results, out, indent=4, ensure_ascii=False)
