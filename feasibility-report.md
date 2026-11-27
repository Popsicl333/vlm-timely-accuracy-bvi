# Feasibility report: PAVE × Qwen2.5-VL on MLX

Date: 2026-11-19. This was a check only. I did not run any experiment or download any model weights.

## Bottom line

- **Blocker: PAVE has no images.** The HF repo contains only JSONL annotations (~109 MB). The README says images, depth maps and masks come from Google's **SANPO** dataset and "must be downloaded independently" under SANPO's license. Before running any experiment we need SANPO frames for the 6 eval sessions listed below (camera_head/left). I have **not** checked yet how big SANPO is or how to download it.
- The eval split is what we expected. `PAVE_val85.jsonl` has **600 items from 6 sessions, 100 per session**, and each item has a session field.
- Every target model repo exists. On 16 GB unified memory, the 3B variants and 7B-4bit should fit. **7B-8bit (8.94 GB of weights) will be tight**, and 3B-bf16 (7.5 GB) is moderate.
- The laptop was **on battery** (85%, discharging) during this check. Plug it in for benchmark runs, since timing differs on battery.

## 1. Hardware

| Item | Value |
|---|---|
| RAM (`hw.memsize`) | 17179869184 bytes = **16 GB** |
| CPU | **Apple M1 Pro** |
| `iogpu.wired_limit_mb` | `0` (macOS default GPU wired limit, which is about 2/3 to 3/4 of RAM) |
| OS (`sw_vers`) | macOS **27.0.1**, build 26A434 |
| Free disk (`df -h ~`) | 926 Gi total, 468 Gi used, **424 Gi free** |
| Power (`pmset -g batt`) | **Battery Power**, 85%, discharging, 5:41 remaining |

## 2. Python environment

- No `python3.11` was on PATH. I used the existing conda env **`ml8810`** (`/opt/anaconda3/envs/ml8810/bin/python3.11`, Python **3.11.16**, arm64) as the base interpreter. From it I created a plain venv at **`./.venv`** in this folder. The conda env itself is unchanged.
- Installed: `pip install mlx-vlm huggingface_hub` (with pip upgraded first). `pip check` reports no broken requirements. `mlx.core.default_device()` returns `Device(gpu, 0)` and Metal is available.

| Package | Version |
|---|---|
| mlx | **0.32.4** (mlx-metal 0.32.4) |
| mlx-vlm | **0.8.0** |
| transformers | **5.23.0** |
| huggingface_hub | 2.4.0 |

Activate with `source .venv/bin/activate`.

## 3. PAVE dataset (`rafiibnsultan1/PAVE`)

- Access: **public, not gated**, no login needed, no errors. Commit `945dae763031eadcd77917890d2ffaf68624131f`, last modified 2026-03-12.
- License: **CC BY 4.0**, which covers the annotations only. SANPO images are under SANPO's own license.
- Paper: WalkGPT (CVPR 2026), arXiv 2603.10703.

### Files and splits

| File | Size | Rows | Notes |
|---|---|---|---|
| `PAVE.jsonl` | 49.3 MB | not downloaded | Full dataset |
| `PAVE_train.jsonl` | 44.4 MB | not downloaded | Official train |
| `PAVE_val.jsonl` | 4.9 MB | **4,136** | Official validation, 91 sessions, 15 to 97 frames each |
| `PAVE_train85.jsonl` | 10.2 MB | not downloaded | Session-balanced train, 85 sessions (~8.5k frames per README) |
| `PAVE_val85.jsonl` | 0.67 MB | **600** | **Held-out eval, 6 sessions × 100 frames** |
| `PAVE_labelmap.json` | 2 KB | n/a | 31 classes plus an accessibility score (0 to 1) for each class |
| `README.md` | 5 KB | n/a | Dataset card |

There is no separate "test" split. The README describes `PAVE_val85` as the held-out evaluation set ("6 sessions held out for evaluation (~600 frames)"), and it matches the paper's setup. I did **not** check whether the val85 sessions are absent from train85/train, because I didn't download the train files. That check needs ~10 MB more.

### Eval item schema (`PAVE_val85.jsonl`)

Every item has exactly these 5 fields:

| Field | Type | Meaning |
|---|---|---|
| `id` | int | Unique item id (600 unique) |
| `session` | str | **Session ID**, e.g. `PAVE/2-pn6y6Cww_LL7WEjEWPxsdVgeJaoVFa/camera_head/left/`. This is a SANPO session id plus the camera path. |
| `index` | str | Frame index within the session, e.g. `"000003"`. (session, index) is unique for all 600 items. |
| `question` | str | Natural-language question (mean 179 chars) |
| `assessment` | str | Target answer as tagged text. It holds all labels (see below). |

**There is no image field.** The image is identified only by `session` + `index`, which point to a SANPO frame. There are **no separate fields** for object labels, class, or distance. All of them are inside the `assessment` string:

- `[assessment] … [/assessment]`: free-text accessibility judgement.
- `Accessible features are here: [p] label [/p][SEG]…`: the accessible object classes.
- `Non-accessible features are here: [p] label [/p][SEG]…`: the non-accessible ("harmful") classes.
- `[distance] Distance from the user to the X: 0.6 m; to the Y: … [/distance]`: distance in meters for each label.

Parse check on all 600 val85 items:
- 596 items have both lists. The other **4 items (ids 40670, 40742, 40745, 40752) have no "Accessible" block**, only non-accessible labels, so the parser must allow that block to be missing.
- On average an item has 3.7 accessible labels, 5.3 non-accessible labels and 9.0 distance entries.
- Every label has a distance. Distances range from 0.3 m to 33.9 m (median 8.2 m).
- All labels appear in the labelmap. The accessible/non-accessible split matches the labelmap rule **score ≥ 0.5 → accessible** on every item, with 0 violations. So `PAVE_labelmap.json` can serve as ground truth for the class split.

The 6 eval sessions (100 frames each):
```
2-pn6y6Cww_LL7WEjEWPxsdVgeJaoVFa
5wiNc10ZAN5qnULkU6whKbRb8OGFLxUl
6lm2fRHPl4AtOLKJkEXRJo9MQJVeCT_y
R0zL2no8ujqRzo45_vBv-ca8HSh_6vxo
hGET1IOjvnkKpvWAswZy_gOCE5QPnL83
zis8Rpau1eqFncWiOgLfarbbFMzIBBjs
```

### Example item 1 (val85 row 0, shown in full)
```json
{
 "id": 811,
 "session": "PAVE/2-pn6y6Cww_LL7WEjEWPxsdVgeJaoVFa/camera_head/left/",
 "index": "000003",
 "question": "From here, is the path along the paved trail easy to navigate for someone who needs smooth ground, or are the nearby curb and wall/fence potential hazards that could make it harder?",
 "assessment": "[assessment] The scene provides a clear and accessible paved trail for pedestrians. However, features like curbs, trees, and uneven terrain, along with a restrictive wall/fence, could pose challenges for movement outside of the designated path. [/assessment] Accessible features are here: [p] paved trail [/p][SEG][p] pedestrian [/p][SEG][p] terrain [/p][SEG][p] background [/p][SEG] Non-accessible features are here: [p] animal [/p][SEG][p] curb [/p][SEG][p] sky [/p][SEG][p] tree [/p][SEG][p] vegetation [/p][SEG][p] wall/fence [/p][SEG] [distance] Distance from the user to the tree: 0.6 m; to the wall/fence: 0.8 m; to the sky: 1.0 m; to the vegetation: 1.7 m; to the terrain: 4.8 m; to the paved trail: 5.1 m; to the curb: 5.2 m; to the background: 6.1 m; to the pedestrian: 16.2 m; to the animal: 18.7 m. [/distance]"
}
```

### Example item 2 (val85 row 300)
```json
{
 "id": 17060,
 "session": "PAVE/R0zL2no8ujqRzo45_vBv-ca8HSh_6vxo/camera_head/left/",
 "index": "000008",
 "question": "From a pedestrian's perspective, how accessible is this path given the clear terrain underfoot and the nearby wall/fence and vegetation, with the open sky in view?",
 "assessment": "[assessment] The scene offers a clear, unpaved path that is suitable for pedestrian travel, with good visibility under the open sky. However, the surrounding uneven terrain, dense vegetation, and a continuous fence restrict movement and access off the designated path. [/assessment] Accessible features are here: [p] pedestrian [/p][SEG][p] terrain [/p][SEG] Non-accessible features are here: [p] sky [/p][SEG][p] vegetation [/p][SEG][p] wall/fence [/p][SEG] [distance] Distance from the user to the pedestrian: 1.2 m; to the terrain: 1.3 m; to the sky: 1.8 m; to the vegetation: 3.1 m; to the wall/fence: 12.1 m. [/distance]"
}
```

Downloaded metadata (README, labelmap, `PAVE_val85.jsonl`, `PAVE_val.jsonl`) is in the session scratchpad. It is not in this folder.

## 4. mlx-community model repos (not downloaded)

All five exist and are public. No errors.

| Repo | Status | Commit SHA | Last modified | Total size | Weights (.safetensors) | Files |
|---|---|---|---|---|---|---|
| mlx-community/Qwen2.5-VL-3B-Instruct-bf16 | OK | `33765717028a7f0514ea1d213035cddf4b32c500` | 2025-02-26 | 7.53 GB (7.01 GiB) | 7.51 GB | 14 |
| mlx-community/Qwen2.5-VL-3B-Instruct-8bit | OK | `e84150044012b0306fd260706aa336b8d9aff945` | 2025-02-26 | 4.14 GB (3.85 GiB) | 4.12 GB | 13 |
| mlx-community/Qwen2.5-VL-3B-Instruct-4bit | OK | `46d4cf06a06ffc1a766c214174f9cbed2f45bcab` | 2025-02-25 | 3.09 GB (2.88 GiB) | 3.07 GB | 13 |
| mlx-community/Qwen2.5-VL-7B-Instruct-8bit | OK | `cb8e0fbe4aa086c19a3d8aaa43e79919594611f9` | 2025-02-25 | 8.96 GB (8.34 GiB) | 8.94 GB | 14 |
| mlx-community/Qwen2.5-VL-7B-Instruct-4bit | OK | `fdcc572e8b05ba9daeaf71be8c9e4267c826ff9b` | 2025-02-25 | 5.65 GB (5.27 GiB) | 5.64 GB | 14 |

All five together come to ~29.4 GB on disk, well within the 424 Gi free. To keep runs reproducible, pin these SHAs with `revision=` when downloading.

Memory note: the 4-bit 3B repo (3.07 GB) is larger than pure 4-bit math would give, which suggests the vision tower isn't quantized. 7B-8bit at 8.94 GB plus image-token activations may go past the default GPU wired limit on 16 GB. Fixes would be to cap image resolution (`max_pixels`), close other apps, or drop 7B-8bit. I left the sysctl unchanged, as instructed.

## 5. Open items before the full run

1. **Get the SANPO frames** for the 6 val85 sessions (camera_head/left, 100 frames each). Then confirm that `index` maps to SANPO frame filenames and check SANPO's license and terms.
2. Optionally download `PAVE_train85.jsonl` (10 MB) and confirm that none of the 6 eval sessions appear in it.
3. Plug the laptop into AC power for timing runs.
4. Make the parser allow a missing "Accessible features" block (4 of 600 items).

## Errors encountered

None. Every Hugging Face API call and download succeeded without authentication.

## 6. Laptop or Palmetto? (added after reading the proposal)

**Recommendation: run everything on the MacBook Pro (M1 Pro, 16 GB). Palmetto isn't needed, and it's the wrong platform for this study.**

- RQ1 asks about latency "on an Apple silicon laptop", and the methods section fixes the M1 Pro, MLX and the mlx-community MLX weights. Palmetto runs Linux with NVIDIA GPUs. TTFT and latency measured there would answer a different question than the proposal asks.
- **Memory:** the biggest configuration, 7B-8bit, has 8.94 GB of weights. The proposal resizes images to 768 px on the long side, which gives a few hundred image tokens, and caps output at 256 tokens. At that size the KV cache and activations need well under 1 GB. That should fit under the default GPU limit on a 16 GB Mac (~10–11 GB) if other apps are closed. I haven't measured this yet. The peak-memory column the script already records will confirm it, and a smoke test would show it up front.
- **Time (estimate, not measured):** On an M1 Pro, decode speed is limited by memory bandwidth, so expect roughly 15 tok/s for 3B-bf16 and 7B-8bit, and 30–50 tok/s for the 4/8-bit variants. Prefill should take about 1–3 s. That works out to ~3–10 s per PAVE query and ~1–3 s per VQAv2 query.
  - Each configuration runs 300 PAVE items + 50×3 repeats + 5 warm-up (+ a 20-item pilot once), plus 300 VQAv2 items. That's ~0.5–1.5 h per configuration and **~4–6 h for all five**. One or two overnight runs is enough.
  - Dropping the VQAv2 arm, as the feedback allows, removes ~15–20% of that.
- **Disk:** the five models take ~29 GB and 424 Gi is free. We also need SANPO frames for the 6 eval sessions, and COCO val2014 images if we keep VQAv2.
- **Conditions:** run on AC power with apps closed, as the proposal states. This check ran on battery.
