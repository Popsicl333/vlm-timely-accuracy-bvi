"""Timing + output benchmark for one model configuration on PAVE or VQAv2 (MLX / mlx-vlm).

Example:
  python scripts/run_bench.py --config 3b-4bit --data pave --items data/pave_sample.jsonl \
      --out results/3b-4bit/pave.jsonl --warmup 5 --repeat-ids data/repeat_ids_pave.txt
  (--model/--revision can be given explicitly instead of --config; --config reads configs/models.yaml)

One JSON line per (item, rep) is appended and flushed, so the script is resumable:
rows already in --out are skipped. rep=0 is the main pass; rep=1..R are the repeat-timing passes.
"""
import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
import yaml
from PIL import Image

import mlx_vlm
from mlx_vlm import apply_chat_template, load, stream_generate

LONG_SIDE = 768
MAX_TOKENS = 256

PAVE_PROMPT = (
    "You are helping a blind pedestrian. {question} Then list every hazard you can see. "
    "Use only these classes: {classes}. Reply with JSON only: "
    '{{"answer": "...", "hazards": [{{"class": "...", "distance_m": number}}], "nearest": "..." or null}}'
)
VQA_SUFFIX = " Answer the question using a single word or phrase."


# ---------------------------------------------------------------- prompts / images
def build_prompt(item, data):
    if data == "pave":
        classes = ", ".join(item["harmful_classes"]) if item["harmful_classes"] else "(none)"
        return PAVE_PROMPT.format(question=item["question"], classes=classes)
    return item["question"] + VQA_SUFFIX


def image_path(item, data):
    if data == "pave":
        return f"data/sanpo_frames/{item['session_id']}/{item['index']}.png"
    return item["image_path"]


def load_resized(path):
    """Load and resize so the longer side is LONG_SIDE px (LANCZOS). Done before timing."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = LONG_SIDE / max(w, h)
    return im.resize((round(w * s), round(h * s)), Image.LANCZOS)


# ---------------------------------------------------------------- system state probes (outside timing)
def _sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
    except Exception as e:  # noqa: BLE001
        return f"ERR {e}"


def on_ac_power():
    out = _sh(["pmset", "-g", "batt"])
    return "AC Power" in out, out.splitlines()[0] if out else ""


def system_state():
    swap = _sh(["sysctl", "-n", "vm.swapusage"]).strip()
    used_mb = None
    try:
        used_mb = float(swap.split("used = ")[1].split("M")[0])
    except Exception:  # noqa: BLE001
        pass
    pressure = _sh(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip()
    therm = _sh(["pmset", "-g", "therm"])
    speed = None
    for line in therm.splitlines():
        if "CPU_Speed_Limit" in line:
            speed = int(line.split("=")[1])
    lowpower = None
    for line in _sh(["pmset", "-g"]).splitlines():
        if "lowpowermode" in line:
            lowpower = int(line.split()[-1])
    return {"swap_used_mb": used_mb, "vm_pressure_level": int(pressure) if pressure.isdigit() else pressure,
            "cpu_speed_limit": speed, "low_power_mode": lowpower}


def wait_for_ac(log, allow_battery):
    ac, line = on_ac_power()
    if ac or allow_battery:
        if not ac:
            log(f"WARNING on battery (allowed by --allow-battery): {line}")
        return ac
    log(f"PAUSED: not on AC power ({line}); waiting for AC...")
    while not ac:
        time.sleep(30)
        ac, line = on_ac_power()
    log("resumed: AC power restored")
    return True


# ---------------------------------------------------------------- one timed query
def run_one(model, processor, config, prompt_text, image):
    formatted = apply_chat_template(processor, config, prompt_text, num_images=1)
    mx.reset_peak_memory()
    text_parts, first_any, ttft, last = [], None, None, None
    t0 = time.perf_counter()
    for chunk in stream_generate(model, processor, formatted, image=[image],
                                 max_tokens=MAX_TOKENS, temperature=0.0):
        now = time.perf_counter()
        if first_any is None:
            first_any = now - t0
        if ttft is None and chunk.text:
            ttft = now - t0
        text_parts.append(chunk.text)
        last = chunk
    total = time.perf_counter() - t0
    return {
        "output": "".join(text_parts),
        "ttft_s": ttft,
        "first_chunk_s": first_any,
        "total_s": total,
        "prompt_tokens": getattr(last, "prompt_tokens", None),
        "generation_tokens": getattr(last, "generation_tokens", None),
        "prompt_tps": getattr(last, "prompt_tps", None),
        "generation_tps": getattr(last, "generation_tps", None),
        "finish_reason": getattr(last, "finish_reason", None),
        "peak_mem_gb": mx.get_peak_memory() / 1e9,
        "result_peak_memory_gb": getattr(last, "peak_memory", None),
    }


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="config name in configs/models.yaml (sets --model/--revision)")
    ap.add_argument("--model")
    ap.add_argument("--revision")
    ap.add_argument("--data", choices=["pave", "vqa"], required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--warmup-items", help="jsonl of warm-up items (default data/<data>_warmup.jsonl)")
    ap.add_argument("--repeat-ids", help="file with item ids to re-run for timing variance")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, help="only the first N items of the shuffled order (pilot)")
    ap.add_argument("--allow-battery", action="store_true", help="log but do not pause on battery (pilot only)")
    args = ap.parse_args()

    if args.config:
        cfg = yaml.safe_load(open("configs/models.yaml"))["models"][args.config]
        args.model, args.revision = cfg["repo"], cfg["revision"]
    config_name = args.config or args.model.split("/")[-1]
    if not (args.model and args.revision):
        sys.exit("need --config or both --model and --revision")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_suffix(".log")
    logf = open(log_path, "a")

    def log(msg):
        line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    items = [json.loads(l) for l in open(args.items)]
    rng = random.Random(args.seed)
    order = list(range(len(items)))
    rng.shuffle(order)
    items = [items[i] for i in order]
    if args.limit:
        items = items[: args.limit]

    jobs = [(it, 0) for it in items]
    if args.repeat_ids:
        rep_ids = {int(x) for x in open(args.repeat_ids).read().split()}
        rep_items = [it for it in items if it["id"] in rep_ids]
        for r in range(1, args.repeats + 1):
            jobs += [(it, r) for it in rep_items]

    done = set()
    if out_path.exists():
        for l in open(out_path):
            try:
                d = json.loads(l)
                done.add((d["id"], d["rep"]))
            except Exception:  # noqa: BLE001
                pass
    todo = [(it, r) for it, r in jobs if (it["id"], r) not in done]
    log(f"config={config_name} model={args.model}@{args.revision} data={args.data} "
        f"jobs={len(jobs)} done={len(done)} todo={len(todo)}")
    if not todo:
        return

    log(f"env: python {platform.python_version()} mlx {mx.__version__} mlx_vlm {mlx_vlm.__version__} "
        f"macOS {platform.mac_ver()[0]} state={system_state()}")
    mx.reset_peak_memory()
    t = time.perf_counter()
    model, processor = load(args.model, revision=args.revision)
    config = model.config
    log(f"loaded in {time.perf_counter() - t:.1f}s; peak mem after load {mx.get_peak_memory() / 1e9:.2f} GB; "
        f"state={system_state()}")

    # Warm-up: items outside the sample, outputs discarded.
    wpath = args.warmup_items or f"data/{args.data}_warmup.jsonl"
    warm = [json.loads(l) for l in open(wpath)][: args.warmup] if args.warmup else []
    for i, w in enumerate(warm):
        wait_for_ac(log, args.allow_battery)
        r = run_one(model, processor, config, build_prompt(w, args.data), load_resized(image_path(w, args.data)))
        log(f"warmup {i + 1}/{len(warm)} id={w['id']} ttft={r['ttft_s']:.2f}s total={r['total_s']:.2f}s "
            f"peak={r['peak_mem_gb']:.2f}GB")

    with open(out_path, "a") as f:
        for n, (it, rep) in enumerate(todo, 1):
            ac = wait_for_ac(log, args.allow_battery)
            state_before = system_state()
            img = load_resized(image_path(it, args.data))
            prompt_text = build_prompt(it, args.data)
            try:
                res = run_one(model, processor, config, prompt_text, img)
                err = None
            except Exception as e:  # noqa: BLE001
                res, err = {}, f"{type(e).__name__}: {e}"
                log(f"ERROR id={it['id']} rep={rep}: {err}")
            row = {
                "config": config_name, "model": args.model, "revision": args.revision, "data": args.data,
                "id": it["id"], "rep": rep, "position": n, "image_size": list(img.size),
                "prompt": prompt_text, **res, "error": err, "on_ac": ac,
                "state_before": state_before, "state_after": system_state(),
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            if not err:
                log(f"[{n}/{len(todo)}] id={it['id']} rep={rep} ttft={res['ttft_s']:.2f}s "
                    f"total={res['total_s']:.2f}s gen={res['generation_tokens']} "
                    f"peak={res['peak_mem_gb']:.2f}GB swap={row['state_after']['swap_used_mb']}MB")
    log("done")


if __name__ == "__main__":
    main()
