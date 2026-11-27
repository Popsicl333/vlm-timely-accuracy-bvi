"""Draw the 300-item PAVE evaluation sample (50 items per eval session, seed 42).

Parses each PAVE assessment string into accessible / harmful (non-accessible)
classes with distances, and writes data/pave_sample.jsonl.

Usage: python scripts/make_sample.py [--src data/pave/PAVE_val85.jsonl]
                                     [--out data/pave_sample.jsonl] [--per-session 50] [--seed 42]
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict

import yaml

P_TAG = re.compile(r"\[p\]\s*(.*?)\s*\[/p\]")
DIST_BLOCK = re.compile(r"\[distance\](.*?)\[/distance\]", re.S)
DIST_ITEM = re.compile(r"to the ([^:;]+?):\s*([\d.]+)\s*m")
ACC_HDR = "Accessible features are here:"
NON_HDR = "Non-accessible features are here:"


def parse_assessment(text):
    """Return (accessible_labels, harmful_labels, {label: min_distance_m})."""
    # Section boundaries. The accessible block can be missing (4 of 600 val85 items).
    body = text.split("[distance]")[0]
    acc, non = [], []
    if NON_HDR in body:
        before, after = body.split(NON_HDR, 1)
        non = P_TAG.findall(after)
        if ACC_HDR in before:
            acc = P_TAG.findall(before.split(ACC_HDR, 1)[1])
    elif ACC_HDR in body:
        acc = P_TAG.findall(body.split(ACC_HDR, 1)[1])
    dists = {}
    m = DIST_BLOCK.search(text)
    if m:
        for name, d in DIST_ITEM.findall(m.group(1)):
            name = name.strip()
            d = float(d)
            dists[name] = min(d, dists.get(name, d))
    return acc, non, dists


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/pave/PAVE_val85.jsonl")
    ap.add_argument("--out", default="data/pave_sample.jsonl")
    ap.add_argument("--per-session", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--raw-out", default="data/pave_sample_raw.jsonl")
    ap.add_argument("--rules", default="configs/label_rules.yaml")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.src)]
    by_sess = defaultdict(list)
    for r in rows:
        by_sess[r["session"]].append(r)

    rng = random.Random(args.seed)
    picked = []
    for sess in sorted(by_sess):
        items = sorted(by_sess[sess], key=lambda r: r["index"])
        picked += rng.sample(items, args.per_session)

    # Raw labels (no exclusions) -> data/pave_sample_raw.jsonl; rules applied -> --out.
    rules = yaml.safe_load(open(args.rules)) if args.rules else {}
    excluded = set(rules.get("exclude_harmful_classes") or [])
    raw = build(picked, set())
    write(raw, args.raw_out)
    print(f"wrote {len(raw)} raw items to {args.raw_out}")
    out = build(picked, excluded, report=True)
    write(out, args.out)
    print(f"wrote {len(out)} items to {args.out} (excluded harmful classes: {sorted(excluded)})")
    assert [o["id"] for o in out] == [o["id"] for o in raw]


def write(rows, path):
    with open(path, "w") as f:
        for o in rows:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")


def build(picked, excluded, report=False):
    out, n_harm, ties, missing = [], Counter(), [], []
    for r in picked:
        acc, non, dists = parse_assessment(r["assessment"])
        harmful = sorted(set(non) - excluded)
        gt = {}
        for c in harmful:
            if c in dists:
                gt[c] = dists[c]
            else:
                missing.append((r["id"], c))
        if gt:
            dmin = min(gt.values())
            nearest = sorted(c for c, d in gt.items() if d == dmin)
            if len(nearest) > 1:
                ties.append((r["id"], nearest, dmin))
            gt_nearest, gt_nearest_dist = nearest[0], dmin
        else:
            gt_nearest, gt_nearest_dist = None, None
        n_harm[len(harmful)] += 1
        out.append({
            "id": r["id"],
            "session": r["session"],
            "session_id": r["session"].split("/")[1],
            "index": r["index"],
            "question": r["question"],
            "accessible_classes": sorted(set(acc)),
            "gt_accessible": {c: dists[c] for c in sorted(set(acc)) if c in dists},
            "harmful_classes": harmful,
            "gt_hazards": gt,
            "gt_nearest": gt_nearest,
            "gt_nearest_dist": gt_nearest_dist,
            "gt_nearest_ties": nearest if gt and len(nearest) > 1 else [],
        })

    if not report:
        return out
    print("items per session:", dict(Counter(o['session_id'] for o in out)))
    print("items with zero harmful classes:", n_harm[0])
    print("harmful classes per item:", dict(sorted(n_harm.items())))
    print("nearest-class ties:", len(ties))
    for t in ties:
        print("  tie:", t)
    print("harmful labels without a distance:", missing)
    print("gt_nearest distribution:", Counter(o["gt_nearest"] for o in out).most_common())
    return out


if __name__ == "__main__":
    main()
