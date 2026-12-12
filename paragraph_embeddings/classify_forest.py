''' Melanie
    Aggregate all of the similarity scores for each target paragraph to get an overall novelty score
    Random forest classifier to allow for more features to be added, and compare classification apporoaches
    Want to create the right output to plug into eval function
'''

# AI was used only for lines 53-58, to generate a loop to test the best parameters to use for the forest classifier

import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier

TEST = True # toggle on or off to run for test target set 

with open("paragraph_embeddings/scores.json", "r", encoding = "utf-8") as fin:
    targets = json.load(fin)

train_events = []
dev_events = []

## from our target embedding scores, split events into train/dev/test
for t in targets:
    if t["split"] == "train":
        train_events.append(t)
        continue
    if t["split"] == "dev":
        dev_events.append(t)

## build features based on these scores, mostly aggregation of target paragraph scores
def features(target: dict):
    s = target["para_scores"]
    return [max(s), min(s), np.mean(s), len(s)]

## train and test on dev sets
X_train = []
for t in train_events:
    X_train.append(features(t))
y_train = []
for t in train_events:
    y_train.append(t["label"])
X_dev = []
for t in dev_events:
    X_dev.append(features(t))

rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=0)
rf.fit(X_train, y_train)
y_dev_preds = rf.predict(X_dev)

y_dev = []
for t in dev_events:
    y_dev.append(t["label"])
print("dev accuracy: ", rf.score(X_dev, y_dev))

'''
## test other dev settings 
for n in [50, 100, 300]:
    for depth in [None, 5, 10]:
        model = RandomForestClassifier(n_estimators=n, max_depth=depth, random_state=0)
        model.fit(X_train, y_train)
        print(n, "trees, depth", depth, "→ dev acc", round(model.score(X_dev, y_dev), 3))
'''
        
feat_names = ["max", "min", "mean", "num_paragraphs"]
for name, importance in zip(feat_names, rf.feature_importances_):
    print(name, importance)
    
''' 
# incorporated in threshold classifiaiton, also computed in features() function
def score_target(target: dict, method):
    # Given a target article dict with all the scores, compute a way to aggregate scores together
    return method(target["para_scores"])
'''

'''
# used for threshold classification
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
'''

'''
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
'''

'''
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
'''

## TRAIN/DEV: FORMAT OUTPUT FOR EVAL
event_objects = {}

for i in range(len(dev_events)):
    event_id = dev_events[i]["event_id"]
    # If event is not in dict yet, create a dict
    if event_id not in event_objects: 
        event_objects[event_id] = {"target_ids": [], "novelty": []}

    nov = int(y_dev_preds[i])

    ## append target id and novelty score

    event_objects[event_id]["target_ids"].append(dev_events[i]["target_id"])
    event_objects[event_id]["novelty"].append(nov)

## dump them into list
eval_objects = []
for event_id in event_objects:
    eval_objects.append(event_objects[event_id])

with open("paragraph_embeddings/results/dev_preds_rf.json", "w", encoding = "utf-8") as out:
    json.dump(eval_objects, out, indent=4, ensure_ascii=False)

## TEST
if TEST:
    with open("paragraph_embeddings/scores_test.json", "r", encoding = "utf-8") as fin:
        test_targets = json.load(fin)

    X_test = []
    for t in test_targets:
        X_test.append(features(t))
    y_test_preds = rf.predict(X_test) # rf has already been trained!

    test_objects = {}
    for i in range(len(test_targets)):
        event_id = test_targets[i]["event_id"]
        if event_id not in test_objects:
            test_objects[event_id] = {"target_ids": [], "novelty": []}

        nov = int(y_test_preds[i])

        test_objects[event_id]["target_ids"].append(test_targets[i]["target_id"])
        test_objects[event_id]["novelty"].append(nov)

    test_list = []
    for event_id in test_objects:
        test_list.append(test_objects[event_id])

    with open("paragraph_embeddings/results/test_preds_rf.json", "w", encoding = "utf-8") as out:
        json.dump(test_list, out, indent=4, ensure_ascii=False)