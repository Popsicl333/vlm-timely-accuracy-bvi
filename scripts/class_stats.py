"""Class frequency tables for the PAVE sample. Usage: python scripts/class_stats.py"""
import json
from collections import Counter
rows = [json.loads(l) for l in open("data/pave_sample.jsonl")]
lm = json.load(open("data/pave/PAVE_labelmap.json"))["accessibility_scores"]
harm, near, acc = Counter(), Counter(), Counter()
for r in rows:
    harm.update(r["harmful_classes"]); acc.update(r["accessible_classes"])
    if r["gt_nearest"]: near[r["gt_nearest"]] += 1
print("HARMFUL class | items | gt_nearest | score")
for c, n in harm.most_common(): print(f"{c} | {n} | {near[c]} | {lm[c]}")
print("\nACCESSIBLE class | items | score")
for c, n in acc.most_common(): print(f"{c} | {n} | {lm[c]}")
