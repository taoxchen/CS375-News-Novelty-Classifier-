import json
from pathlib import Path
import pandas as pd
import sys
from sklearn.metrics import classification_report, roc_auc_score



#chris 
#prints out basic stats for given prediction 
def evaluate_scores(preds):
    #load in predictions

    with open(preds, "r") as file:
        preds = json.load(file)
    

    df = pd.DataFrame(preds)

    df = df.rename(columns={"novelty_ids":"novelty"})
    df = df.explode(["target_ids", "novelty"], ignore_index=True).rename(columns={"novelty":"preds"})

    #load in tap dataset ground truth
    with open("/shared/cp15/CS375-News-Novelty-Classifier/dataset.json", "r") as ds_file:
        dataset = json.load(ds_file)

    df2 = pd.DataFrame(dataset).drop(columns={"topic", "title", "context", "targets"})
    df2 = df2.explode("novelty", ignore_index=True)
    idx = df2.groupby("event_id", sort=False).cumcount()
    df2["target_ids"] = df2["event_id"] + "TGT" + idx.astype(str).str.zfill(3)


    merged = pd.merge(df2, df, on="target_ids", how="left")
    eval_df = merged[(merged["preds"].notna())].copy()
    eval_df = eval_df.drop(columns=["event_id", "split"])

    eval_df["correct"] = (eval_df["novelty"] == eval_df["preds"]).astype(int)

    report = (classification_report(eval_df["novelty"].astype(int), eval_df["preds"].astype(int), target_names=['not novel', 'novel']))

    if "scores" in eval_df.columns:
        auc = roc_auc_score(
            eval_df["novelty"].astype(int),
            eval_df["scores"].astype(float)
        )
        return f"report: {report}\n auc: {auc}\n\n"

    return f"report: {report}" 




if __name__ == "__main__":
    try:
        print(evaluate_scores(sys.argv[1]))
    except Exception as e:
        print("usage: python eval.py <path to predictions.json>")
        print(e)
