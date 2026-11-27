"""Verify every PAVE_val85 frame exists and decodes with PIL. Usage: python scripts/verify_frames.py"""
import json
from collections import Counter
from PIL import Image
bad, sizes = [], Counter()
for l in open("data/pave/PAVE_val85.jsonl"):
    r = json.loads(l); s = r["session"].split("/")[1]
    p = f"data/sanpo_frames/{s}/{r['index']}.png"
    try:
        with Image.open(p) as im:
            im.load(); sizes[(im.size, im.mode)] += 1
    except Exception as e:
        bad.append((p, repr(e)))
print("checked 600; failures:", len(bad), bad[:5]); print("sizes/modes:", dict(sizes))
