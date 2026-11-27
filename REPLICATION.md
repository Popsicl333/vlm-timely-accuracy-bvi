# Replication guide

This guide covers every step from a clean checkout to graded results. Run all commands from the repository root.

## 0. Hardware and software used
- **Hardware:** 16-inch MacBook Pro (2021), Apple M1 Pro, 16 GB unified memory, macOS 27.0.1 (build 26A434). The GPU wired-memory limit was left at the default (`iogpu.wired_limit_mb = 0`).
- **Software:**
  - Python 3.11.16, mlx 0.32.4, mlx-metal 0.32.4, mlx-vlm 0.8.0, transformers 5.23.0, huggingface_hub 2.4.0, Pillow 13.0.0, PyYAML 6.0.3.
  - The full environment is pinned in `requirements.txt`.
- **Run conditions:** the Mac was on AC power with other applications closed, and `caffeinate` kept it awake. The runner records the power source, swap usage, memory-pressure level and CPU speed limit for every item.

## 1. Environment
```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
Any Python 3.11 works. We created the venv from an existing conda Python 3.11.

## 2. Data
None of the data is redistributed in this repository. Each source is downloaded from where it is published.

**PAVE annotations** (CC BY 4.0). The source is Hugging Face dataset `rafiibnsultan1/PAVE`, revision `945dae763031eadcd77917890d2ffaf68624131f`.
```bash
.venv/bin/python -c "
from huggingface_hub import hf_hub_download as d
for f in ['PAVE_val85.jsonl','PAVE_train85.jsonl','PAVE_labelmap.json','README.md']:
    d('rafiibnsultan1/PAVE', f, repo_type='dataset', revision='945dae763031eadcd77917890d2ffaf68624131f', local_dir='data/pave')"
```

**SANPO frames** (SANPO license). These come from the public Google Cloud Storage bucket, and no login is needed. The URL pattern is:
`https://storage.googleapis.com/gresearch/sanpo_dataset/v0/sanpo-real/<SESSION_ID>/camera_head/left/video_frames/<index>.png`

Run these three commands:
```bash
.venv/bin/python -c "
import json
for l in open('data/pave/PAVE_val85.jsonl'):
    r = json.loads(l); print(r['session'].split('/')[1], r['index'])" > data/frame_list.txt
bash scripts/download_sanpo.sh            # 600 PNGs, ~2.1 GB, into data/sanpo_frames/<session>/<index>.png
.venv/bin/python scripts/verify_frames.py # expect: failures: 0, all (2208, 1242) RGB
```
Each session's `description.json` is in the same bucket, at `<SESSION_ID>/description.json`.

**VQAv2 and COCO.** Download the official val questions and annotations:
```bash
mkdir -p data/vqa/raw && cd data/vqa/raw
curl -O https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Val_mscoco.zip
curl -O https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip
unzip v2_Questions_Val_mscoco.zip && unzip v2_Annotations_Val_mscoco.zip && cd -
```
The COCO val2014 images are fetched one by one from `http://images.cocodataset.org/val2014/` by the sampling script (step 3). Only the images the sample needs are downloaded.

## 3. Sampling (all with seed 42)
```bash
.venv/bin/python scripts/make_sample.py               # -> data/pave_sample_raw.jsonl, data/pave_sample.jsonl
.venv/bin/python scripts/make_vqa_sample.py           # -> data/vqa_sample.jsonl (+ 299 COCO images)
PYTHONPATH=scripts .venv/bin/python scripts/make_aux.py  # -> warm-up files, data/repeat_ids_pave.txt
```

**PAVE sample**
- The script draws 50 items per eval session (6 sessions, 300 items) from `PAVE_val85.jsonl`. It uses `random.Random(42)`, with items sorted by frame index within each session.
- Each assessment string is parsed into accessible and harmful classes, keeping the minimum distance for each class.
- The label rules in `configs/label_rules.yaml` are applied after the draw. Currently the only rule excludes `sky`. Because the rules run after sampling, they never change which items are chosen.
- The ground-truth nearest hazard is the remaining harmful class with the smallest distance. Tied classes are stored in `gt_nearest_ties`.

**VQAv2 sample**
- The script draws 300 val questions with `random.Random(42)`, after sorting them by question id.
- Each question is stored with all 10 human answers.

**Auxiliary files**
- The script draws 5 warm-up items for each dataset from outside the samples.
- It then draws 50 PAVE ids for the timing-repeat runs. Both draws come from a single `random.Random(42)` stream, in that order.

## 4. Run the benchmark
```bash
bash scripts/run_all.sh
```
- **Order:** the script runs the configurations 3b-4bit, 3b-8bit, 3b-bf16, 7b-4bit, then 7b-8bit. Each config's model revision is pinned in `configs/models.yaml`.
- **Downloads:** each model is downloaded at its pinned revision *before* any timing starts.
- **Per config:** the script runs PAVE first (5 warm-ups, 300 items, then 3 timing repeats of the 50 repeat ids), then VQAv2 (5 warm-ups, 300 items).
- **Run settings:**
  - Images are resized to 768 px on the long side (LANCZOS) before timing.
  - The model's chat template is applied, and decoding is greedy (temperature 0) with `max_tokens=256`.
  - Item order is shuffled with seed 42.
- **Timing:**
  - `t0` is taken immediately before `stream_generate`.
  - TTFT is measured at the first chunk with non-empty text, and total time after the last chunk.
- **Output:** one JSON line per (item, rep) goes to `results/<config>/<data>.jsonl`. Logs go to `results/<config>/<data>.log` and `logs/run_all.log`.
- **Resuming and power:** the script can be resumed at any point by running it again. The runner pauses while the Mac is on battery.

The expected run time on an M1 Pro is about 4–5 hours. The pilot (20 PAVE items, not counted) is in `results/pilot/`.

## 5. Grading
```bash
for c in 3b-4bit 3b-8bit 3b-bf16 7b-4bit 7b-8bit; do
  .venv/bin/python scripts/grade.py --data pave --items data/pave_sample.jsonl --results results/$c/pave.jsonl
  .venv/bin/python scripts/grade.py --data vqa  --items data/vqa_sample.jsonl  --results results/$c/vqa.jsonl
done
```

**PAVE measures**
- **JSON validity:** code fences are stripped and the first top-level `{...}` is parsed. Output cut off at the token limit is invalid.
- **hazard-correct:** `nearest` matches the ground-truth nearest class, or both are null.
- **distance-correct:** the answer is hazard-correct, and the predicted distance is within 0.5–2× the true distance.
- **Hazard-list F1.**

**VQAv2 measure.** This is the official VQA accuracy, a port of `vqaEval.py`'s normalization (`scripts/vqa_norm.py`). Two numbers are reported:
- `vqa_acc`: the prediction is always normalized.
- `vqa_acc_official_strict`: identical to the official script.

## 6. Notes
- **Holdout scope:** PAVE's val85 sessions do not appear in `PAVE_train85.jsonl`. However, all 600 val85 frames *do* appear in the full `PAVE_train.jsonl`. No model in this study is trained on PAVE.
- **Pinned model revisions:**

| Config | Repo | Revision |
|---|---|---|
| 3b-bf16 | mlx-community/Qwen2.5-VL-3B-Instruct-bf16 | 33765717028a7f0514ea1d213035cddf4b32c500 |
| 3b-8bit | mlx-community/Qwen2.5-VL-3B-Instruct-8bit | e84150044012b0306fd260706aa336b8d9aff945 |
| 3b-4bit | mlx-community/Qwen2.5-VL-3B-Instruct-4bit | 46d4cf06a06ffc1a766c214174f9cbed2f45bcab |
| 7b-8bit | mlx-community/Qwen2.5-VL-7B-Instruct-8bit | cb8e0fbe4aa086c19a3d8aaa43e79919594611f9 |
| 7b-4bit | mlx-community/Qwen2.5-VL-7B-Instruct-4bit | fdcc572e8b05ba9daeaf71be8c9e4267c826ff9b |
