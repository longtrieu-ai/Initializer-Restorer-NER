import argparse
import json
from collections import defaultdict, Counter
import spacy
from spacy.tokenizer import Tokenizer
import os

nlp = spacy.load("en_core_web_md")
nlp.tokenizer = Tokenizer(nlp.vocab)

parser = argparse.ArgumentParser()

counter = Counter()

parser.add_argument("--dataset", type=str, default="genia")
parser.add_argument("--window", type=int, default=2)

args = parser.parse_args()

splits = ["train_dev", "test"]

for split in splits:
    if not os.path.exists(f"{args.dataset}_{split}.json"):
        continue
    rf = open(f"{args.dataset}_{split}.json", "r")
    datasets = json.load(rf)
    n_datasets = []
    # {"tokens": ["Iraq", "Blames", "Market", "Blast", "on", "Coalition", "."], "pos": ["NNP", "VBZ", "NN", "NN", "IN", "NNP", "."], "entities": [], "relations": [], "org_id": "CNN_IP_20030328.1600.07"}, 
    for i, exp in enumerate(datasets):
        doc = nlp(" ".join(exp["tokens"]))
        pos = []
        # for token in doc:
        #     if token.pos_ == "PUNCT":
        #         pos.append()
        pos = list(x.pos_ if x.pos_ != "PUNCT" else x.text for x in doc)
        counter.update(pos)
        assert len(exp["tokens"]) == len(pos)
        exp["pos"] = pos
        ltokens = []
        rtokens = []
        k = args.window - 1
        while k >= 0:
            if i > k and exp["org_id"] == datasets[i-k-1]["org_id"]:
                ltokens.extend(datasets[i-k-1]["tokens"])
            k -= 1
        k = 1
        while k < args.window + 1:
            if i < len(datasets)-k and  exp["org_id"] == datasets[i+k]["org_id"]:
                rtokens.extend(datasets[i+k]["tokens"])
            k += 1
        exp["ltokens"] = ltokens
        exp["rtokens"] = rtokens
        n_datasets.append(exp)
    json.dump(n_datasets, open(f"{args.dataset}_{split}_context@{args.window}.json", "w"))
json.dump(counter, open(f"{args.dataset}_pos.json", "w"))