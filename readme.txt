To run this project:

https://github.com/Tirthankar-Ghosal/TAP-DLND-1.0

1 - Download the TAP-DLND dataset and place it into the repo folder as TAP-DLND-1.0_LREC2018_modified/
2 - To create dataset.json, run python load.python
3 - All other code can be run subsequently from the repo colder


*** paragraph embeddings

1. split articles into paragraphs and sentences 
        python paragraph_embeddings/segment.py
output: paragraph_embeddings/segments.json 

2. paragraph novelty scores  (~10-15 min)
        python paragraph_embeddings/score.py          
        python paragraph_embeddings/score.py test     
outputs: paragraph_embeddings/scores.json, scores_test.json
    (included in folder)

3a. threshold classifier
        python paragraph_embeddings/classify.py
outputs: paragraph_embeddings/results/dev_preds.json, paragraph_embeddings/results/test_preds.json

3b. random forest classifier 
        python paragraph_embeddings/classify_forest.py
outputs: paragraph_embeddings/results/dev_preds_rf.json, paragraph_embeddings/results/test_preds_rf.json (set TEST = True)
    
4. evaluate 
        python evaluate.py paragraph_embeddings/results/dev_preds.json
        python evaluate.py paragraph_embeddings/results/test_preds.json
        python evaluate.py paragraph_embeddings/results/dev_preds_rf.json
        python evaluate.py paragraph_embeddings/results/test_preds_rf.json

See paragraph_embeddings/results/results.txt for more.

*** llm classifier
to run llm set up install vllm, point harness to model snapshots and run harness.py
results will be saved in in llm_classifeir/outputs

