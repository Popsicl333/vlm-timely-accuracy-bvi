# Timely accuracy of on-device VLMs for blind and low-vision navigation

This is the replication package for a course research project (CPSC 8710, Clemson University). It benchmarks **Qwen2.5-VL-Instruct** with MLX on a 16 GB M1 Pro MacBook Pro, and asks how model size and weight precision affect two things:
- **Latency:** time to first token (TTFT) and total time.
- **Hazard-identification accuracy:** on first-person pedestrian scenes from PAVE/SANPO, with a VQAv2 control.

Five configurations are compared: 3B in bf16, 8-bit and 4-bit, and 7B in 8-bit and 4-bit.

**How to reproduce everything: see [REPLICATION.md](REPLICATION.md).**

## Layout
| Path | Contents |
|---|---|
| `scripts/` | Pipeline scripts: `run_all.sh` (full run), `run_bench.py` (runner), `grade.py` (grader), sampling and download scripts, `progress.sh` |
| `configs/` | Pinned model revisions (`models.yaml`) and ground-truth label rules (`label_rules.yaml`) |
| `data/` | Samples and auxiliary lists: `pave_sample.jsonl`, `pave_sample_raw.jsonl`, `vqa_sample.jsonl`, `repeat_ids_pave.txt`, warm-up items. Images are not included. |
| `results/<config>/` | Raw per-query outputs and timings (`pave.jsonl`, `vqa.jsonl`), graded files and run logs. `results/pilot/` holds the uncounted 20-item pilot. |
| `logs/run_all.log` | Start and end times of each configuration in the counted run |
| `feasibility-report.md`, `pilot-report.md` | Notes from the feasibility check and pilot, including the decision to exclude the `sky` label |

## Data licensing
- **PAVE annotations** (`rafiibnsultan1/PAVE`) are CC BY 4.0. The sample files here are derived from them. Paper: *WalkGPT*, CVPR 2026, arXiv:2603.10703.
- **SANPO images** are *not* redistributed. `scripts/download_sanpo.sh` fetches them from Google's public SANPO bucket, and they remain under SANPO's license.
- **VQAv2 questions and annotations** are CC BY 4.0, and the sample with its 10 answers per question is included. **COCO images** are *not* redistributed. `scripts/make_vqa_sample.py` downloads them from `images.cocodataset.org`, under COCO's terms.
- The **code** is MIT licensed (see `LICENSE`). `scripts/vqa_norm.py` carries the original VQA evaluation copyright notice.

## Citation
If you use this package, please cite:
```
Daniel Hong. "How Model Size and Quantization Shape the Timely Accuracy of On-Device
Vision-Language Models for Blind and Low-Vision Navigation." Course project paper,
Clemson University, 2026. [citation to be updated]
```
