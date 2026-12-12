import json
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.metrics.pairwise import cosine_similarity


#written by tao! 
def load_events(split):
    with open("dataset.json", "r", encoding="utf-8") as f:
        return [ev for ev in json.load(f) if ev["split"] == split]

#written by tao! 
#only on the train dataset - 
def fit_vectorizer(events):
    texts = []
    for ev in events:
        texts.extend(ev["context"])
        texts.extend(ev["targets"])

    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    vectorizer.fit(texts)           #learns the vocabulary and feature mapping from your training text data! 
    return vectorizer

#written by tao! 
#one tfidf vector per source article and one per target 
def context_vectors(events, vectorizer):
    context = {}

    for ev in events:
        event_id = ev["event_id"]
        if event_id not in context:
            context[event_id] = vectorizer.transform(ev["context"])   #vectorizer.transforms converts text to a matrix
    return context

#written by tao! 
def target_vectors(events, vectorizer):
    targets = {}

    for ev in events:
        event_id = ev["event_id"]
        targets[event_id] = vectorizer.transform(ev["targets"])      
    return targets

#written by tao! 
def similarity_features(context_vecs, target_vec):
    cosine_similarity_score = cosine_similarity(context_vecs, target_vec).ravel()   # one score per source article

    return {
        "mean": float(cosine_similarity_score.mean()),
        "max": float(cosine_similarity_score.max()),
        "min": float(cosine_similarity_score.min()),
    }

#novel_term_share is AI generated 
#share of the target's tfidf weight that sits on words that never appear in ANY source article
#high = the target talks about lots of things the sources never mention = probably novel
def novel_term_share(context_vecs, target_vec):
    seen = set(context_vecs.nonzero()[1])               # column ids of every word used in the sources
    cols = target_vec.nonzero()[1]
    weights = target_vec.data

    total = weights.sum()
    if total == 0:
        return 0.0
    new = sum(w for c, w in zip(cols, weights) if c not in seen)
    return float(new / total)

#written by tao! 
def build_features(events, vectorizer):
    context = context_vectors(events, vectorizer)
    targets = target_vectors(events, vectorizer)

    X = []
    Y = []

    for ev in events:
        event_id = ev["event_id"]
        context_vecs = context[event_id]
        for i, novelty in enumerate(ev["novelty"]):
            target_vec = targets[event_id][i]
            f = similarity_features(context_vecs, target_vec)
            X.append([f["mean"], f["max"], f["min"], novel_term_share(context_vecs, target_vec)])
            Y.append(novelty)

    return X, Y

#written by tao! 
def result(events, results):
    result = []
    start = 0      

    for ev in events:
        event_id = ev["event_id"]
        end = start + len(ev["targets"])      # number of targets in this event

        #event_obj was AI-generated
        event_obj = {
            "target_ids": [f"{event_id}TGT{i:03d}" for i in range(end - start)],   
            "novelty": results[start:end].tolist()      # predicted novelty for each target
        }
        result.append(event_obj)
        start = end

    return result


#written by tao! 
if __name__ == "__main__":

    train_events = load_events("train")
    dev_events = load_events("dev")
    test_events = load_events("test")

    vectorizer = fit_vectorizer(train_events)

    X_train, Y_train = build_features(train_events, vectorizer)
    X_dev, Y_dev = build_features(dev_events, vectorizer)

    clf = LogisticRegression(max_iter=1000)   
    clf.fit(X_train, Y_train)                 

    dev_prediction = clf.predict(X_dev)

    count = Counter(Y_dev)
    total = len(Y_dev)
    p = {label: n / total for label, n in count.items()}

    print("---TESTING LOGISTIC TFIDF FEATURES ON DEV---")
    print(p)
    print("dev accuracy:", clf.score(X_dev, Y_dev))
    print(classification_report(Y_dev, dev_prediction, zero_division=0))

    with open("dev_result_tfidf.json", "w", encoding="utf-8") as out:
        json.dump(result(dev_events, dev_prediction), out, indent=4, ensure_ascii=False)


    print("---TESTING LOGISTIC TFIDF FEATURES ON TEST---")
    X_test, Y_test = build_features(test_events, vectorizer)

    test_prediction = clf.predict(X_test)
    print("test accuracy:", clf.score(X_test, Y_test))
    print(classification_report(Y_test, test_prediction, zero_division=0))

    with open("test_result_tfidf.json", "w", encoding="utf-8") as out:
        json.dump(result(test_events, test_prediction), out, indent=4, ensure_ascii=False)
