import re
import xml.etree.ElementTree as ET
from transformers import AutoTokenizer, AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import CountVectorizer
import torch 
import numpy 
from collections import Counter 

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import classification_report

import hashlib 

import json 

import os 

from tqdm import tqdm


#What is Deberta? 
#Deberta is an encoder-only transformer model. Uses a bidirectional transformer encoder stack to build deep contextual representations of input text rather than generating text autoregressively

#DeBERTa improves the BERT and RoBERTa models using disentangled attention and enhanced mask decoder. With those two improvements, DeBERTa out perform RoBERTa on a majority of NLU tasks with 80GB training data.

model_name = "./deberta-v3-base-local"
tokenizer = AutoTokenizer.from_pretrained(model_name)     #loading tokenizer; converts raw text to numbers

device = "cuda" if torch.cuda.is_available() else "cpu"

model = AutoModel.from_pretrained(model_name).to(device)             #loads pretrain model 


# then: group by event_id -> sources = role=="SRC", targets = role=="TGT"

def flatten(events):
    rows = []
    for i in events:
        for target, novelty in zip(i["targets"], i["novelty"]):  # adjust to wherever labels live
            rows.append({
                "event_id": i["event_id"],
                "split": i["split"],
                "target": target,
                "context": i["context"],   # same 3 articles for every target in the event
                "novelty": novelty,        # 1 = novel, 0 = non-novel
            })
    return rows

#embeds/encodes documents! - some of the code was from Lab 5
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
    #mean pooling is basically combining multiple individual token embeddings into a single vector that summarizes a phrase, chunk, or document
    mask = inputs["attention_mask"].unsqueeze(-1)        # (num_chunks, seq_len, 1)
    
    chunk_vecs = (last_hidden_states * mask).sum(dim=1) / mask.sum(dim=1)   # (num_chunks, 768)

    doc_vec = chunk_vecs.mean(dim=0)                     # average chunks to (768,)
    return (doc_vec / doc_vec.norm()).cpu()                     #


#changes from last run - embed the documents separately, and then compare them individually to each target embedding
def context_embeddings(events): 
    context = {} 

    for ev in events: 
        event_id = ev["event_id"]
        if event_id not in context:
            context[event_id] = [encode_document(doc) for doc in ev["context"]]   # one vector per source article
    return context

#embeds a single target source 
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
    # "per_article" keeps these separate from main.py's caches, which store the context differently
    raw = json.dumps(events, indent=4, ensure_ascii=False).encode("utf-8")
    key = hashlib.md5(model_name.encode() + raw).hexdigest()[:8]
    cache_path = f"{split}_per_article_{key}.pt"    # ex: train_per_article_1a2b3c4d.pt

    if os.path.exists(cache_path): 
        print("loading cached embeddings from", cache_path)
        cache = torch.load(cache_path)
    else: 
        print("no cache found, encoding", split)
        cache = {"context": context_embeddings(events), "targets": target_embeddings(events)}
        torch.save(cache, cache_path)
        print("saved embeddings to", cache_path)

    return events, cache["context"], cache["targets"]


#cosine similarity between each context_vec and target vec
def similarity_features(context_vec, target_vec): 
    cosine_similarity_score = [] 
    for i in context_vec: 
        cosine_similarity_score.append(float(i @ target_vec))

    return {
        "mean": sum(cosine_similarity_score) / len(cosine_similarity_score),
        "max": max(cosine_similarity_score),
        "min": min(cosine_similarity_score),
    }

#used for both train and dev
def build_features(split): 
    events, context, targets = load_and_encode(split)

    X = []
    Y = []

    for ev in events: 
        event_id = ev["event_id"]
        context_vecs = context[event_id]
        for target_vec, novelty in zip(targets[event_id], ev["novelty"]):   #loops through target_vec and novelty for X and Y
            f = similarity_features(context_vecs, target_vec)
            X.append([f["mean"], f["max"], f["min"]])
            Y.append(novelty)

    return X, Y


#separates the predictions by event_id
def result(events, target_embeds, results):
    result = []
    start = 0       # results is one long list, in the same order as the events

    for ev in events:
        event_id = ev["event_id"]
        end = start + len(target_embeds[event_id])      # number of targets in this event

        event_obj = {
            "event_id" : event_id,
            "target_ids": list(range(end - start)),     # position of the targets within the event
            "novelty_ids" : results[start:end].tolist()  # novelty for each target
        }
        result.append(event_obj)
        start = end

    return result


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
    p = {}
    for label, n in count.items():
        p[label] = n / total    

    print("---TESTING LOGISTIC REGRESSION---")
    print(p)
    print(dev_prediction) 
    print("dev accuracy:", dev_accuracy)

    #save the logistic regression predictions only (not the TfidfVectorizer ones)
    dev_events, _, dev_targets = load_and_encode("dev")     # uses the cache
    dev_results = result(dev_events, dev_targets, dev_prediction)

    with open("dev_result2.json", "w", encoding="utf-8") as out:
        json.dump(dev_results, out, indent=4, ensure_ascii=False)


    print("---TESTING LOGISTIC REGRESSION ON TEST---")
    X_test, Y_test = build_features("test")

    test_prediction = clf.predict(X_test)
    print("test accuracy:", clf.score(X_test, Y_test))
    print(classification_report(Y_test, test_prediction, zero_division=0))

    test_events, _, test_targets = load_and_encode("test")     # uses the cache
    test_results = result(test_events, test_targets, test_prediction)

    with open("test_result2.json", "w", encoding="utf-8") as out:
        json.dump(test_results, out, indent=4, ensure_ascii=False)

    #testing TfidfVectorizer
    print("---TESTING TfidfVectorizer---")
    
    with open("dataset.json", "r", encoding="utf-8") as out:
        data = [ev for ev in json.load(out) if ev["split"] == "dev"]

    thresholds = [0.1, 0.2, 0.25, 0.3, 0.4, 0.5]
    collection_p = []                           # share of targets called novel, one per threshold

    for threshold in thresholds: 
        test_novelty = []                       # start fresh for each threshold
        true_novelty = [] 

        for ev in data: 
            test_context = " ".join(ev["context"])      # TF-IDF needs one string, so join the source articles

            for target, novelty in zip(ev["targets"], ev["novelty"]): 
                tfidf = TfidfVectorizer(stop_words="english").fit_transform([test_context, target])
                similarity = cosine_similarity(tfidf[0], tfidf[1])[0][0]                # 0 to 1

                if similarity > threshold: 
                    test_novelty.append(0)      #is not novel
                else: 
                    test_novelty.append(1)      #is novel! 
                true_novelty.append(novelty)

        test_p = Counter(test_novelty)[1] / len(test_novelty)
        collection_p.append(test_p)
        print("threshold:", threshold, "share novel:", test_p)
        print(classification_report(true_novelty, test_novelty, zero_division=0))

    best_p = max(collection_p)
    best_threshold = thresholds[collection_p.index(best_p)]
    print("highest share novel:", best_p, "at threshold:", best_threshold)