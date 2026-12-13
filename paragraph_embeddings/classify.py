''' Melanie
    Aggregate all of the similarity scores for each target parargaph to get an overall novelty score
    Tune a threshold to figure out the best one to figure out which threshold will classify something as novel
    Want to create the right output to plug into eval function
'''

# AI used only for line 69, string formatting. All other code is human-generated.

import json
import numpy as np

with open("paragraph_embeddings/scores.json", "r", encoding = "utf-8") as fin:
    targets = json.load(fin)

train_events = []
dev_events = []

for t in targets:
    if t["split"] == "train":
        train_events.append(t)
        continue
    if t["split"] == "dev":
        dev_events.append(t)

def score_target(target: dict, method):
    # Given a target article dict with all the scores, compute a way to aggregate scores together
    return method(target["para_scores"])

def accuracy(articles, threshold, method):
    # Given some target articles, threshold
    # See how accuracy of article scores > threshold compares the actual novelty labels
    # For training, keep the best, then on dev test it
    correct = 0
    for target in articles:
        pred = -1
        if score_target(target, method) > threshold:
            pred = 1
        else:
            pred = 0
        if pred == target["label"]:
            correct += 1
    return correct/len(articles)

# Tune threshold
def find_best_threshold(articles, method):
    # Try a bunch of different cutoffs
    best_accuracy = -1
    best_threshold = None
    for t in [x/100 for x in range(101)]: # testing from 0 to 100
        acc = accuracy(articles, t, method)
        if acc > best_accuracy:
            best_accuracy = acc
            best_threshold = t
    return best_threshold, best_accuracy

## Train and test on dev sets with different methods
## Min, max, average
results = []
methods = [min, max, np.mean]
m_names = ["min", "max", "mean"]

best_acc = -1
best_t = -1
best_name = ""
best_method = None

for i in range(len(methods)):
    thresh, train_acc = find_best_threshold(train_events, methods[i])
    dev_acc = accuracy(dev_events, thresh, methods[i])
    ## Used AI only to generate the string formatting for output
    print(f"{m_names[i]:>4}: threshold {thresh:.2f} | train acc {train_acc:.3f} | dev acc {dev_acc:.3f}")
    ## -----
    results.append((train_acc, m_names[i], methods[i], thresh)) # don't use results anymore, but still keeping here

    if best_acc < train_acc:
        best_acc = train_acc
        best_name, best_method, best_t = m_names[i], methods[i], thresh

print("best: ", best_name, " with threshold ", best_t, ", accuracy ", best_acc)

## TRAIN/DEV: FORMAT OUTPUT FOR EVAL
event_objects = {}

for target in dev_events:
    event_id = target["event_id"]
    # If event is not in dict yet, create a dict
    if event_id not in event_objects: 
        event_objects[event_id] = {"target_ids": [], "novelty": []}

    nov = -1

    # Want to append this target's ID and novelty score to the event
    if score_target(target, best_method) > best_t:
        nov = 1
    else: 
        nov = 0

    event_objects[event_id]["target_ids"].append(target["target_id"])
    event_objects[event_id]["novelty"].append(nov)

## dump them into list
eval_objects = []
for event_id in event_objects:
    eval_objects.append(event_objects[event_id])

with open("paragraph_embeddings/results/dev_preds.json", "w", encoding = "utf-8") as out:
    json.dump(eval_objects, out, indent=4, ensure_ascii=False)

## TEST: FORMAT OUTPUT FOR EVAL
with open("paragraph_embeddings/scores_test.json", "r", encoding = "utf-8") as fin:
    test_targets = json.load(fin)

test_objects = {}
for target in test_targets:
    event_id = target["event_id"]
    if event_id not in test_objects:
        test_objects[event_id] = {"target_ids": [], "novelty": []}

    nov = -1

    if score_target(target, best_method) > best_t:
        nov = 1
    else:
        nov = 0

    test_objects[event_id]["target_ids"].append(target["target_id"])
    test_objects[event_id]["novelty"].append(nov)

test_list = []
for event_id in test_objects:
    test_list.append(test_objects[event_id])

with open("paragraph_embeddings/results/test_preds.json", "w", encoding = "utf-8") as out:
    json.dump(test_list, out, indent=4, ensure_ascii=False)