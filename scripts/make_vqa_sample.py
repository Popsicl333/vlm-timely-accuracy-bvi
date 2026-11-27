"""Draw the 300-question VQAv2 val control sample (seed 42) and fetch only the COCO images it needs.

Inputs (official files, unzipped into data/vqa/raw/):
  v2_OpenEnded_mscoco_val2014_questions.json, v2_mscoco_val2014_annotations.json
  from https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/
Images: http://images.cocodataset.org/val2014/COCO_val2014_<12-digit id>.jpg -> data/vqa/images/

Usage: python scripts/make_vqa_sample.py [--n 300] [--seed 42] [--no-download]
"""
import argparse
import json
import random
import subprocess
from collections import Counter
from pathlib import Path

RAW = Path("data/vqa/raw")
IMG_DIR = Path("data/vqa/images")
COCO_URL = "http://images.cocodataset.org/val2014/COCO_val2014_{:012d}.jpg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/vqa_sample.jsonl")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()

    qs = json.load(open(RAW / "v2_OpenEnded_mscoco_val2014_questions.json"))["questions"]
    anns = json.load(open(RAW / "v2_mscoco_val2014_annotations.json"))["annotations"]
    ann_by_q = {a["question_id"]: a for a in anns}

    qs = sorted(qs, key=lambda q: q["question_id"])  # fixed order before sampling
    picked = random.Random(args.seed).sample(qs, args.n)

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for q in picked:
        a = ann_by_q[q["question_id"]]
        img = IMG_DIR / f"COCO_val2014_{q['image_id']:012d}.jpg"
        if not args.no_download and not img.exists():
            subprocess.run(["curl", "-sSf", "--retry", "4", "-o", str(img),
                            COCO_URL.format(q["image_id"])], check=True)
        out.append({
            "id": q["question_id"],
            "image_id": q["image_id"],
            "image_path": str(img),
            "question": q["question"],
            "answers": [x["answer"] for x in a["answers"]],  # all 10 human answers
            "answer_type": a["answer_type"],
            "question_type": a["question_type"],
            "multiple_choice_answer": a["multiple_choice_answer"],
        })

    with open(args.out, "w") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} questions to {args.out}; unique images: {len({o['image_id'] for o in out})}")
    print("answer types:", dict(Counter(o["answer_type"] for o in out)))
    assert all(len(o["answers"]) == 10 for o in out)


if __name__ == "__main__":
    main()
