# Data prep and pilot report (2026-11-19)

**Both pilots ran on battery** (`--allow-battery`, pilot only). None of the counted runs has been started.

## A. SANPO frames and leakage check
- All 600 PAVE_val85 frames were downloaded from the public SANPO bucket into `data/sanpo_frames/<session>/<index>.png`, along with the 6 `description.json` files (2.1 GB in total). All 600 open with PIL, and all are 2208×1242 RGB.
- `PAVE_train85.jsonl` (85 sessions) has no overlap with the 6 eval sessions.
- `PAVE_train.jsonl` (the full train split, 91 sessions) contains all 6 eval sessions, and **all 600 val85 frames appear in it**. This makes no difference here because we don't fine-tune, but the paper should say that val85 is held out only from train85.

## B. PAVE sample (`scripts/make_sample.py`)
- 300 items, 50 per session, drawn with `random.Random(42)`.
- Raw labels are in `data/pave_sample_raw.jsonl`.
- The rule in `configs/label_rules.yaml` (exclude `sky`) is applied to produce `data/pave_sample.jsonl`. The item ids are identical in both files.
- With sky excluded:
  - 0 items have zero harmful classes.
  - Harmful classes per item: {1: 53, 2: 42, 3: 12, 4: 25, 5: 44, 6: 74, 7: 26, 8: 24}.
  - 16 items have a tie for the nearest class. Before the rule there were 19. The tied classes are stored in `gt_nearest_ties`.
- Under the raw labels, sky was the nearest hazard in 84 of 300 items, often at 0.5–0.9 m.

### Harmful class frequencies (after excluding sky; n = 300)
| Class | Items | gt_nearest | Labelmap score |
|---|---|---|---|
| vegetation | 249 | 97 | 0.4 |
| wall/fence | 244 | 58 | 0.0 |
| tree | 188 | 49 | 0.3 |
| building | 150 | 46 | 0.0 |
| obstacle | 134 | 24 | 0.0 |
| vehicle | 123 | 3 | 0.0 |
| curb | 102 | 14 | 0.2 |
| road | 83 | 2 | 0.4 |
| animal | 38 | 7 | 0.4 |
| *(sky, removed)* | *296* | *84 under raw labels* | *0.0* |

### Accessible class frequencies
| Class | Items | Score |
|---|---|---|
| terrain | 250 | 0.5 |
| background | 202 | 0.5 |
| pedestrian | 184 | 0.7 |
| pole | 143 | 0.6 |
| paved trail | 104 | 0.95 |
| sidewalk | 50 | 1.0 |
| opening-door | 49 | 0.8 |
| traffic light | 47 | 0.6 |
| other walkable surface | 40 | 0.7 |
| crosswalk | 39 | 0.9 |
| rider | 18 | 0.5 |
| traffic sign | 2 | 0.6 |

### Classes to raise with Daniel (nothing changed)
- **Harmful side:**
  - `road` is a surface, not something you collide with. It is arguably still a hazard to step into.
  - `vegetation` covers both grass you can walk on and bushes. It is the most common nearest hazard (97 items).
- **Accessible side:**
  - `background` is not a physical class.
  - `pole`, `pedestrian`, `traffic light`, `traffic sign`, `rider` and `opening-door` are objects a pedestrian can collide with, yet PAVE scores them ≥ 0.5. They therefore never appear in the hazard list.

## C. VQAv2 control (`scripts/make_vqa_sample.py`)
- I downloaded the official val questions and annotations from the cvmlp S3 bucket.
- 300 questions were sampled with seed 42, covering 299 unique COCO val2014 images (45 MB). Every question has its 10 answers.
- Answer types: yes/no 134, other 131, number 35.

## D–E. Runner and grader
- `scripts/run_bench.py` is the runner. Model revisions are pinned in `configs/models.yaml`.
- `scripts/grade.py` is the grader. `scripts/vqa_norm.py` holds the official VQA normalization tables, extracted verbatim from GT-Vision-Lab's `vqaEval.py` (BSD license notice kept).
- Two choices to review:
  - I fixed the JSON parser so that output truncated at the token cap counts as **invalid**. The earlier version fell through to an inner `{...}` hazard entry and accepted it.
  - The official VQA script normalizes answers only when the 10 human answers disagree, so "Yes" scores 0 against ten "yes" answers. The grader therefore reports `vqa_acc` (the prediction always normalized, which is common practice) and `vqa_acc_official_strict` (identical to the official script).

## F. Pilot (20 PAVE items, not counted)
| | 3B-4bit | 7B-8bit |
|---|---|---|
| Loads / runs | yes / yes, 0 errors | yes / yes, 0 errors, no OOM |
| Peak memory (MLX) | 3.85 GB | **9.77 GB** |
| Swap during run | 12.2 → 12.4 GB (many apps open) | 6.9 → 6.7 GB (no growth) |
| Median TTFT | 1.50 s | 3.02 s |
| Median total time | 3.01 s | 7.60 s |
| Median generated tokens | 113 | 104 |
| Decode speed | 77.7 tok/s | 22.0 tok/s |
| Prefill speed | 354 tok/s | 176 tok/s |
| Valid JSON | 15/20 | 20/20 |
| Hit 256-token cap | 5/20 | 0/20 |
| hazard-correct (raw labels, sky included) | 2/20 | n/a |
| **hazard-correct (sky excluded)** | **3/20** | **9/20** |
| distance-correct (sky excluded) | 0/20 | 1/20 |
| Mean hazard F1 (sky excluded) | 0.454 | 0.659 |

- Images were 768×432 after resizing, giving about 510–540 prompt tokens.
- Prompts differed between the two pilots. The 3B-4bit pilot ran before the sky rule, so its class list still included sky. The 7B-8bit pilot used the list without sky. Both pilots are graded against the labels with sky excluded.
- The first 7B warm-up item had a TTFT of 8.6 s. This is a cold-start effect, and the warm-ups absorb it.

### 3B-4bit errors (raw labels, 18 wrong)
| id | Predicted nearest | gt_nearest (m) | gt distance of predicted class | Category |
|---|---|---|---|---|
| 5739 | building | wall/fence 2.5 | 3.4 | real miss |
| 24136 | — | vegetation 4.4 | — | truncated (invalid JSON) |
| 824 | animal | tree 0.8 | 18.9 | real miss |
| 3306 | curb | tree 7.3 | 8.2 | real miss (close) |
| 1015 | curb | sky 0.9 | 11.3 | gt is sky |
| 40621 | tree | wall/fence 2.3 | 14.6 | real miss |
| 17095 | wall/fence | vegetation 1.0 | 2.3 | real miss |
| 5737 | null | vehicle 2.5 (tie with wall/fence) | — | said "no hazard" |
| 1090 | dog | sky 3.2 | — | out of vocabulary; gt is sky |
| 24447 | — | vegetation 4.1 | — | truncated |
| 1168 | curb | sky 0.5 | 4.3 | gt is sky |
| 40679 | curb | wall/fence 2.3 | 7.1 | real miss |
| 5771 | — | building 2.1 | — | truncated |
| 24245 | — | vegetation 3.9 | — | truncated |
| 24474 | — | vegetation 2.0 | — | truncated |
| 40316 | fence | wall/fence 1.1 | — | out of vocabulary (near-synonym) |
| 40771 | curb | wall/fence 3.6 | 3.7 | near-tie (0.1 m) |
| 17411 | bare vegetation | sky 1.5 | — | out of vocabulary; gt is sky |

Summary of the 18 errors:
- 7 real misses
- 5 truncated
- 4 where the ground truth is sky (2 of them also out of vocabulary)
- 2 other out-of-vocabulary answers (`fence`, which is a near-synonym of `wall/fence`, and `null`)
- 1 near-tie

Real misses and format failures dominate. Sky accounts for 4, and near-ties for only 1.

### The 5 outputs that hit the 256-token cap (3B-4bit)
All five are **degenerate repetition loops**. Each output repeats a single class in the hazards array (vegetation four times, obstacle once), with made-up distances that rise in fixed steps:
- 10, 20, … 100
- 50, 100, … 500
- 0.5, 1.0, … 5.0
- 10, 10, 10, …

Two of the five then started a free-text sentence in `nearest` before being cut off. None of the outputs was cut off while listing genuinely different hazards. max_tokens was not changed. 7B-8bit had no truncations.

## Notes before the counted run
- Plug in to AC power and close other apps. The runner pauses on battery unless `--allow-battery` is given.
- 7B-8bit fits at 768 px. Peak memory was 9.77 GB, with no swap growth once other apps were closed.
- Estimated time for the full run, based on pilot speeds: about 4–5 hours for all 5 configurations.
