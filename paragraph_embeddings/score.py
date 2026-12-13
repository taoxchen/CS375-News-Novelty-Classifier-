''' Melanie
    Create embeddings from sentence and paragraph chunks from segments.json
    For each target paragraph, compare to source sentences
    New information if best embeddings don't really match
    So we will collect 1-best similarity score for each target paragraph
    Add score objects to list to output
'''

# All code is human-generated.

import json 
from embed import embed_sentence
from embed import cosine_similarity
from segment import get_target_id

with open("paragraph_embeddings/segments.json", "r", encoding = "utf-8") as fin:
    segments = json.load(fin)

SPLITS = ["test"] # splits we want to keep

score_objects = [] 
 
for event in segments: 

    if event["split"] not in SPLITS:
        continue
    event_id = event["event_id"]

    s_embeddings = []
    source_sent_list = event["source_sentences"]
    for s in source_sent_list: 
        embed_s = embed_sentence(s)
        s_embeddings.append(embed_s)
       
    targets = event["target_paragraphs"]
    for target in targets:

        scores = []
        for para in target["paragraphs"]:
            embed_t = embed_sentence(para)

            best = -1
            
            for embed_s in s_embeddings:
                sim = cosine_similarity(embed_t, embed_s)
                if sim > best:
                    best = sim
            scores.append(1-best)

        # store a score object for each target
        score_obj = {
            "target_id": target["target_id"],
            "event_id": event_id,
            "split": event["split"],
            "label": target["label"],
            "para_scores": scores
        }
        score_objects.append(score_obj)

with open("paragraph_embeddings/scores_test.json", "w", encoding = "utf-8") as out:
        json.dump(score_objects, out, indent=4, ensure_ascii=False)