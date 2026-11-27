"""Grade run_bench.py outputs.

PAVE:  python scripts/grade.py --data pave --items data/pave_sample.jsonl --results results/3b-4bit/pave.jsonl
VQAv2: python scripts/grade.py --data vqa  --items data/vqa_sample.jsonl  --results results/3b-4bit/vqa.jsonl
Writes <results>.graded.jsonl (one row per graded result) and prints a summary.
Only rep=0 rows (main pass) are graded for accuracy unless --all-reps is given.

PAVE measures (per item):
  json_valid        output parsed as a JSON object (code fences stripped, first {...} block taken)
  hazard_correct    normalized pred "nearest" == gt_nearest, or both null.
                    hazard_correct_tie also accepts any class tied at the minimum gt distance.
  distance_correct  hazard_correct and the predicted distance_m for that class is in [0.5x, 2x] gt_nearest_dist
  hazard_f1         F1 between the set of predicted hazard classes and the set of gt harmful classes
                    (empty vs empty = 1.0)
Invalid JSON => all of the above are wrong / 0.
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from vqa_norm import process_digit_article, process_punctuation, vqa_accuracy  # noqa: E402

FENCE = re.compile(r"```(?:json|JSON)?")
NULLS = {"", "null", "none", "n/a", "no hazard", "no hazards"}


def first_json_object(text):
    """Strip code fences, then parse the first top-level {...} block. None if it is unbalanced
    (e.g. truncated at max_tokens) or not valid JSON. We deliberately do NOT fall through to a
    later/inner '{', which would turn a truncated answer into a bare hazard object."""
    if text is None:
        return None
    t = FENCE.sub("", text)
    start = t.find("{")
    if start == -1:
        return None
    depth, in_str, esc = 0, False, False
    for k in range(start, len(t)):
        c = t[k]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(t[start:k + 1])
                except json.JSONDecodeError:
                    return None
                return obj if isinstance(obj, dict) else None
    return None


def norm_class(x):
    if x is None:
        return None
    if not isinstance(x, str):
        x = str(x)
    x = x.strip().lower()
    return None if x in NULLS else x


def to_float(v):
    try:
        f = float(v)
        return f if f == f else None  # drop NaN
    except (TypeError, ValueError):
        return None


def grade_pave(item, out):
    obj = first_json_object(out)
    g = {"json_valid": obj is not None, "hazard_correct": False, "hazard_correct_tie": False,
         "distance_correct": False, "hazard_f1": 0.0, "pred_nearest": None, "pred_nearest_dist": None,
         "pred_classes": []}
    if obj is None:
        return g
    gt_nearest = norm_class(item["gt_nearest"])
    ties = {norm_class(c) for c in (item.get("gt_nearest_ties") or [])} or ({gt_nearest} if gt_nearest else set())
    pred_nearest = norm_class(obj.get("nearest"))

    hazards = obj.get("hazards") or []
    if not isinstance(hazards, list):
        hazards = []
    pred_dist = {}
    for h in hazards:
        if isinstance(h, dict):
            c = norm_class(h.get("class"))
            d = to_float(h.get("distance_m"))
            if c is not None:
                # keep the smallest distance the model gave for a class
                if c not in pred_dist or (d is not None and (pred_dist[c] is None or d < pred_dist[c])):
                    pred_dist[c] = d
    pred_set = set(pred_dist)
    gt_set = {norm_class(c) for c in item["harmful_classes"]} - {None}

    g["pred_nearest"] = pred_nearest
    g["pred_classes"] = sorted(pred_set)
    g["hazard_correct"] = pred_nearest == gt_nearest  # also True when both are None
    g["hazard_correct_tie"] = g["hazard_correct"] or (pred_nearest is not None and pred_nearest in ties)
    if g["hazard_correct"] and gt_nearest is not None:
        d = pred_dist.get(pred_nearest)
        g["pred_nearest_dist"] = d
        gd = item["gt_nearest_dist"]
        g["distance_correct"] = d is not None and 0.5 * gd <= d <= 2.0 * gd
    elif g["hazard_correct"]:  # both null: no distance to check
        g["distance_correct"] = True

    if not pred_set and not gt_set:
        g["hazard_f1"] = 1.0
    else:
        tp = len(pred_set & gt_set)
        p = tp / len(pred_set) if pred_set else 0.0
        r = tp / len(gt_set) if gt_set else 0.0
        g["hazard_f1"] = 2 * p * r / (p + r) if p + r else 0.0
    return g


def grade_vqa(item, out):
    out = out or ""
    # official logic (normalizes only when the 10 human answers disagree)
    strict = vqa_accuracy(out, item["answers"])
    # same metric with the prediction always passed through the official normalizer
    # (common practice in VLM eval harnesses; avoids scoring "Yes" vs "yes" as wrong)
    normed = vqa_accuracy(process_digit_article(process_punctuation(out.strip().rstrip("."))), item["answers"])
    return {"vqa_acc": normed, "vqa_acc_official_strict": strict}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["pave", "vqa"], required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--all-reps", action="store_true")
    args = ap.parse_args()

    items = {json.loads(l)["id"]: json.loads(l) for l in open(args.items)}
    rows = [json.loads(l) for l in open(args.results)]
    if not args.all_reps:
        rows = [r for r in rows if r["rep"] == 0]

    graded = []
    for r in rows:
        it = items[r["id"]]
        g = grade_pave(it, r.get("output")) if args.data == "pave" else grade_vqa(it, r.get("output"))
        graded.append({"id": r["id"], "rep": r["rep"], "config": r["config"],
                       "ttft_s": r.get("ttft_s"), "total_s": r.get("total_s"),
                       "generation_tokens": r.get("generation_tokens"),
                       "finish_reason": r.get("finish_reason"), "error": r.get("error"), **g})

    out_path = Path(args.results).with_suffix(".graded.jsonl")
    with open(out_path, "w") as f:
        for g in graded:
            f.write(json.dumps(g) + "\n")

    n = len(graded)
    print(f"graded {n} rows -> {out_path}")
    if not n:
        return
    if args.data == "pave":
        for k in ["json_valid", "hazard_correct", "hazard_correct_tie", "distance_correct"]:
            c = sum(g[k] for g in graded)
            print(f"  {k:20s} {c}/{n} = {100 * c / n:.1f}%")
        print(f"  {'hazard_f1 (mean)':20s} {statistics.mean(g['hazard_f1'] for g in graded):.3f}")
        trunc = sum(g["finish_reason"] == "length" for g in graded)
        print(f"  hit max_tokens       {trunc}/{n}")
    else:
        for k in ["vqa_acc", "vqa_acc_official_strict"]:
            print(f"  {k:24s} {100 * statistics.mean(g[k] for g in graded):.2f}")


if __name__ == "__main__":
    main()
