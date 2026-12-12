''' Melanie
    Split articles (context and target) into paragraphs and sentences
    Then save them to later score and compare using cosine similarity (score.py)
'''

# All code is human-generated.

import json
import re

def paragraphs(text):
    paragraphs = []
    chunks = text.split("\n")
    for chunk in chunks: 
        chunk = chunk.strip()
        if len(chunk.split()) >= 5:
            paragraphs.append(chunk)
    return paragraphs

def sentences(text):
    sentences = []
    for para in paragraphs(text):
        chunks = re.split(r"(?<=[.!?])\s+", para)
        for chunk in chunks:
            if len(chunk.split()) >= 5:
                sentences.append(chunk)
    return sentences

def get_target_id(event, i):
    return f"{event}TGT{i:03d}"

def main():
    with open("dataset.json", "r", encoding = "utf-8") as fin:
        events = json.load(fin)

    output_objects = []

    for event in events:
        event_id = event["event_id"]
        
        source_sentences = []
        context = event["context"]
        for source in context:
            sent_list = sentences(source)
            for sent in sent_list:
                source_sentences.append(sent)

        target_paragraphs = []
        targets = event["targets"]
        for i in range(len(targets)):
            target_id = get_target_id(event_id, i)
            para_list = paragraphs(targets[i])
            novelty_label = event["novelty"][i]
            target_obj = {
                "target_id": target_id,
                "label": novelty_label,
                "paragraphs": para_list
            }
            target_paragraphs.append(target_obj)

        event_obj = {
            "event_id": event_id,
            "split": event["split"],
            "source_sentences": source_sentences,
            "target_paragraphs": target_paragraphs
        }

        output_objects.append(event_obj)

    with open("paragraph_embeddings/segments.json", "w", encoding = "utf-8") as out:
        json.dump(output_objects, out, indent=4, ensure_ascii=False)

if __name__ == "__main__":
    main()








            



