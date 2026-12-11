#!/usr/bin/env python3
"""Accuracy of a predictions CSV against a labels CSV (both with columns ID,Class).

  python evaluate.py predictions.csv dev_labels/own_deck_labels.csv
Only IDs present in the labels file are scored. Use on development data only.
"""
import csv
import sys

pred = {r["ID"]: r["Class"] for r in csv.DictReader(open(sys.argv[1]))}
gt = {r["ID"]: r["Class"] for r in csv.DictReader(open(sys.argv[2]))}
ok = 0
for k, v in gt.items():
    p = pred.get(k, "<missing>")
    ok += p == v
    if p != v:
        print(f"  wrong: {k}: predicted {p}, truth {v}")
print(f"accuracy {ok}/{len(gt)} = {ok / len(gt):.1%}")
