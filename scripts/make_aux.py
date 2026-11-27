"""Auxiliary item lists (seed 42): warm-up items (not in the samples) and the 50 repeat-timing ids.

Writes data/pave_warmup.jsonl (5 PAVE_val85 items not in pave_sample),
data/vqa_warmup.jsonl (5 VQAv2 val questions not in vqa_sample, images fetched),
and data/repeat_ids_pave.txt (50 ids from pave_sample).
Usage: python scripts/make_aux.py
"""
import json, random, subprocess
from pathlib import Path
from make_sample import parse_assessment

rng = random.Random(42)
sample = [json.loads(l) for l in open("data/pave_sample.jsonl")]
in_sample = {r["id"] for r in sample}
val = [json.loads(l) for l in open("data/pave/PAVE_val85.jsonl")]
rest = sorted((r for r in val if r["id"] not in in_sample), key=lambda r: r["id"])
with open("data/pave_warmup.jsonl", "w") as f:
    for r in rng.sample(rest, 5):
        acc, non, d = parse_assessment(r["assessment"])
        harmful = sorted(set(non))
        f.write(json.dumps({"id": r["id"], "session": r["session"], "session_id": r["session"].split("/")[1],
                            "index": r["index"], "question": r["question"], "harmful_classes": harmful}) + "\n")

ids = sorted(in_sample)
with open("data/repeat_ids_pave.txt", "w") as f:
    f.write("\n".join(str(i) for i in sorted(rng.sample(ids, 50))) + "\n")

vs = {json.loads(l)["id"] for l in open("data/vqa_sample.jsonl")}
qs = json.load(open("data/vqa/raw/v2_OpenEnded_mscoco_val2014_questions.json"))["questions"]
qs = sorted((q for q in qs if q["question_id"] not in vs), key=lambda q: q["question_id"])
Path("data/vqa/images").mkdir(parents=True, exist_ok=True)
with open("data/vqa_warmup.jsonl", "w") as f:
    for q in rng.sample(qs, 5):
        img = f"data/vqa/images/COCO_val2014_{q['image_id']:012d}.jpg"
        if not Path(img).exists():
            subprocess.run(["curl", "-sSf", "--retry", "4", "-o", img,
                            f"http://images.cocodataset.org/val2014/COCO_val2014_{q['image_id']:012d}.jpg"], check=True)
        f.write(json.dumps({"id": q["question_id"], "image_path": img, "question": q["question"]}) + "\n")
print("ok")
