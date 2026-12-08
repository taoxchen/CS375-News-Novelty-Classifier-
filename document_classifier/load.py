# want to split things by events - test if articles within each event are novel
# use json file like we did for the RAG chatbot

import xml.etree.ElementTree as ET
import json
import random
from pathlib import Path

LABELS = {"novel": 1, "non-novel": 0, "non-novelvel": 0}

def parse_source_txt(path):
    articles = []
    if path.exists():
        for txt_file in sorted(path.glob("*.txt")): # grabbing all txt files in a specific folder (source or target folders)
            with open(txt_file, "r", encoding="utf-8", errors="replace") as fin:
                text = fin.read().strip()
                articles.append(text)
    return articles

def parse_target_all(path):
    articles = []
    novelties = []
    eventname = None

    if path.exists():
        for txt_file in sorted(path.glob("*.txt")): # grabbing all txt files in a specific folder (source or target folders)
                               
            # first try to parse the novelty 
            xml_file = str(txt_file)[:-4] + ".xml"
            root = ET.parse(xml_file).getroot()
            dla = root.find(".//feature[@DLA]") # AI used here to figure out how to parse out object using python ET. Logic written by hand
            if dla is None:
                continue
            novelty = LABELS.get(dla.attrib.get("DLA").strip().lower())
            if novelty is None:
                continue
            novelties.append(novelty)
            
            # if it works then parse the next
            with open(txt_file, "r", encoding='utf-8', errors="replace") as fin:
                text = fin.read().strip()
                articles.append(text)

            # another attribute to parse: event name
            if eventname is None:
                event = root.find(".//feature[@eventname]")
                if event is not None:
                    eventname = event.attrib.get("eventname").strip()

    return articles, novelties, eventname
        

dataset_path = Path("TAP-DLND-1.0_LREC2018_modified").parent
dataset_objects = []

for topic_folder in sorted(dataset_path.iterdir()):
    if topic_folder.is_dir():
        topic = topic_folder.name

        for event_folder in sorted(topic_folder.iterdir()):
            if event_folder.is_dir():
                event = event_folder.name

                source_path = event_folder / "source"
                target_path = event_folder / "target"

                sources = parse_source_txt(source_path)
                targets, novelty_scores, name = parse_target_all(target_path)

                event_obj = {
                    "topic": topic,
                    "event_id": event,
                    "title": name,
                    "split": "",
                    "context": sources,
                    "targets": targets,
                    "novelty": novelty_scores
                }
                dataset_objects.append(event_obj)

# split so we have train/dev/test splits

# parse out ids
ids = []
for obj in dataset_objects:
    ids.append(obj["event_id"])
ids.sort()

random.seed(123)
random.shuffle(ids)

train_split = int(len(ids) * 0.6)
dev_split = int(len(ids) * 0.2)

train_ids = ids[ : train_split]
dev_ids = ids[train_split : train_split+dev_split]
test_ids = ids[train_split+dev_split : ]

for obj in dataset_objects:
    if obj["event_id"] in train_ids:
        obj["split"] = "train"
    elif obj["event_id"] in dev_ids:
        obj["split"] = "dev"
    else:
        obj["split"] = "test"

with open("dataset.json", "w", encoding = "utf-8") as out:
    json.dump(dataset_objects, out, indent=4, ensure_ascii=False)


#for training data 
with open("train_dataset.json", "w", encoding="utf-8") as out:
    json.dump([o for o in dataset_objects if o["split"] == "train"], out, indent=4, ensure_ascii=False)

#for dev
with open("dev_dataset.json", "w", encoding="utf-8") as out:
    json.dump([o for o in dataset_objects if o["split"] == "dev"], out, indent=4, ensure_ascii=False)

#for test 
with open("test_dataset.json", "w", encoding="utf-8") as out:
    json.dump([o for o in dataset_objects if o["split"] == "test"], out, indent=4, ensure_ascii=False)
