"""Analysis for RQ1-RQ3. Reads raw run_bench.py outputs, grades them with grade.py,
and writes tables (CSV + LaTeX-ready numbers in JSON) and figures.

Usage (from the project root):
  python scripts/analyze.py --results results --out analysis

Inputs:
  data/pave_sample.jsonl, data/vqa_sample.jsonl, data/repeat_ids_pave.txt
  results/<config>/pave.jsonl, results/<config>/vqa.jsonl
Outputs (in --out):
  summary.json        every number used in the paper
  rq1_latency.csv     per-config latency stats
  rq2_accuracy.csv    per-config accuracy stats
  rq3_timely.csv      timely accuracy at each deadline
  pairwise_*.csv      pairwise tests with Holm-adjusted p-values
  fig_latency.pdf     TTFT and total latency per config
  fig_timely.pdf      timely accuracy curve
"""
import argparse
import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from grade import grade_pave, grade_vqa  # noqa: E402

CONFIGS = ["3b-bf16", "3b-8bit", "3b-4bit", "7b-8bit", "7b-4bit"]
LABEL = {"3b-bf16": "3B bf16", "3b-8bit": "3B 8-bit", "3b-4bit": "3B 4-bit",
         "7b-8bit": "7B 8-bit", "7b-4bit": "7B 4-bit"}
# quantization drops: (size, high precision, low precision)
DROPS = [("3B", "3b-bf16", "3b-8bit"), ("3B", "3b-bf16", "3b-4bit"), ("7B", "7b-8bit", "7b-4bit")]
DEADLINES_TABLE = [1, 2, 3, 5, 10]
B = 10_000
SEED = 42


def load_jsonl(p):
    return [json.loads(l) for l in open(p)]


def boot_ci(x, fn, rng, b=B):
    x = np.asarray(x)
    idx = rng.integers(0, len(x), size=(b, len(x)))
    vals = np.array([fn(x[i]) for i in idx])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def mcnemar_exact(a, b):
    """a, b: boolean arrays on the same items. Exact two-sided McNemar test."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01 = int(np.sum(a & ~b))
    n10 = int(np.sum(~a & b))
    if n01 + n10 == 0:
        return n01, n10, 1.0
    return n01, n10, float(stats.binomtest(n01, n01 + n10, 0.5).pvalue)


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    pave_items = {d["id"]: d for d in load_jsonl(Path(args.data) / "pave_sample.jsonl")}
    vqa_items = {d["id"]: d for d in load_jsonl(Path(args.data) / "vqa_sample.jsonl")}
    pave_ids = sorted(pave_items)
    vqa_ids = sorted(vqa_items)
    rep_ids = sorted({int(x) for x in open(Path(args.data) / "repeat_ids_pave.txt").read().split()})

    configs = [c for c in CONFIGS if (Path(args.results) / c / "pave.jsonl").exists()]
    P, V, R = {}, {}, {}  # graded main-pass PAVE, VQA; repeat timings
    for c in configs:
        rows = load_jsonl(Path(args.results) / c / "pave.jsonl")
        main_rows = {r["id"]: r for r in rows if r["rep"] == 0}
        missing = [i for i in pave_ids if i not in main_rows]
        if missing:
            print(f"WARNING {c}: {len(missing)} PAVE items missing", file=sys.stderr)
        P[c] = {}
        for i in pave_ids:
            r = main_rows.get(i)
            if r is None:
                continue
            g = grade_pave(pave_items[i], r.get("output"))
            g.update({k: r.get(k) for k in ["ttft_s", "total_s", "generation_tokens", "prompt_tokens",
                                             "generation_tps", "prompt_tps", "peak_mem_gb",
                                             "finish_reason", "error"]})
            P[c][i] = g
        R[c] = {}
        for r in rows:
            if r["id"] in rep_ids and r.get("total_s") is not None:
                R[c].setdefault(r["id"], []).append((r["rep"], r["ttft_s"], r["total_s"]))
        vpath = Path(args.results) / c / "vqa.jsonl"
        V[c] = {}
        if vpath.exists():
            for r in load_jsonl(vpath):
                if r["rep"] == 0:
                    g = grade_vqa(vqa_items[r["id"]], r.get("output"))
                    g.update({"ttft_s": r.get("ttft_s"), "total_s": r.get("total_s")})
                    V[c][r["id"]] = g

    # common item sets (paired analyses need the same items in every config)
    common_p = [i for i in pave_ids if all(i in P[c] and P[c][i]["total_s"] is not None for c in configs)]
    common_v = [i for i in vqa_ids if all(i in V[c] for c in configs)]
    summary = {"configs": configs, "n_pave": len(common_p), "n_vqa": len(common_v), "rq1": {}, "rq2": {},
               "rq3": {}, "pairwise": {}}

    # ------------------------------------------------------------ RQ1 latency
    rq1 = []
    for c in configs:
        tt = np.array([P[c][i]["ttft_s"] for i in common_p])
        to = np.array([P[c][i]["total_s"] for i in common_p])
        gen = np.array([P[c][i]["generation_tokens"] or 0 for i in common_p])
        p95 = lambda x: np.percentile(x, 95)  # noqa: E731
        # run-to-run variation on the repeat items: coefficient of variation of total_s across 4 runs
        cvs, cvs_t = [], []
        for i, reps in R[c].items():
            if len(reps) >= 2:
                tot = np.array([x[2] for x in reps])
                ttf = np.array([x[1] for x in reps if x[1] is not None])
                cvs.append(tot.std(ddof=1) / tot.mean())
                if len(ttf) >= 2:
                    cvs_t.append(ttf.std(ddof=1) / ttf.mean())
        row = {
            "config": c,
            "ttft_median": float(np.median(tt)), "ttft_median_ci": boot_ci(tt, np.median, rng),
            "ttft_p95": float(p95(tt)), "ttft_p95_ci": boot_ci(tt, p95, rng),
            "total_median": float(np.median(to)), "total_median_ci": boot_ci(to, np.median, rng),
            "total_p95": float(p95(to)), "total_p95_ci": boot_ci(to, p95, rng),
            "gen_tokens_median": float(np.median(gen)),
            "decode_tps_median": float(np.median([P[c][i]["generation_tps"] or np.nan for i in common_p])),
            "prefill_tps_median": float(np.median([P[c][i]["prompt_tps"] or np.nan for i in common_p])),
            "prompt_tokens_median": float(np.median([P[c][i]["prompt_tokens"] or np.nan for i in common_p])),
            "peak_mem_gb_max": float(np.nanmax([P[c][i]["peak_mem_gb"] or np.nan for i in common_p])),
            "cap_hits": int(sum(P[c][i]["finish_reason"] == "length" for i in common_p)),
            "repeat_items": len(cvs),
            "repeat_cv_total_median": float(np.median(cvs)) if cvs else None,
            "repeat_cv_ttft_median": float(np.median(cvs_t)) if cvs_t else None,
        }
        if common_v:
            vt = np.array([V[c][i]["ttft_s"] for i in common_v])
            vo = np.array([V[c][i]["total_s"] for i in common_v])
            row["vqa_ttft_median"] = float(np.median(vt))
            row["vqa_total_median"] = float(np.median(vo))
        rq1.append(row)
    summary["rq1"] = {r["config"]: r for r in rq1}
    write_csv(out / "rq1_latency.csv", [{k: (json.dumps(v) if isinstance(v, tuple) else v) for k, v in r.items()}
                                        for r in rq1])

    for metric in ["ttft_s", "total_s"]:
        pairs, pv = [], []
        for a, b in combinations(configs, 2):
            xa = np.array([P[a][i][metric] for i in common_p])
            xb = np.array([P[b][i][metric] for i in common_p])
            res = stats.wilcoxon(xa, xb)
            pairs.append({"a": a, "b": b, "median_diff_s": float(np.median(xa - xb)),
                          "W": float(res.statistic), "p": float(res.pvalue)})
            pv.append(float(res.pvalue))
        for p_, adj in zip(pairs, holm(pv)):
            p_["p_holm"] = adj
        summary["pairwise"][f"wilcoxon_{metric}"] = pairs
        write_csv(out / f"pairwise_wilcoxon_{metric}.csv", pairs)

    # ------------------------------------------------------------ RQ2 accuracy
    rq2 = []
    for c in configs:
        hc = np.array([P[c][i]["hazard_correct"] for i in common_p])
        ht = np.array([P[c][i]["hazard_correct_tie"] for i in common_p])
        dc = np.array([P[c][i]["distance_correct"] for i in common_p])
        f1 = np.array([P[c][i]["hazard_f1"] for i in common_p])
        jv = np.array([P[c][i]["json_valid"] for i in common_p])
        n = len(common_p)
        row = {"config": c, "n": n,
               "hazard_correct": float(hc.mean()), "hazard_correct_ci": wilson(int(hc.sum()), n),
               "hazard_correct_tie": float(ht.mean()),
               "distance_correct": float(dc.mean()), "distance_correct_ci": wilson(int(dc.sum()), n),
               "f1_mean": float(f1.mean()), "f1_ci": boot_ci(f1, np.mean, rng),
               "json_valid": float(jv.mean()),
               "hazard_correct_given_valid": float(hc[jv].mean()) if jv.any() else None}
        if common_v:
            va = np.array([V[c][i]["vqa_acc"] for i in common_v])
            vs = np.array([V[c][i]["vqa_acc_official_strict"] for i in common_v])
            row.update({"vqa_acc": float(va.mean()), "vqa_acc_ci": boot_ci(va, np.mean, rng),
                        "vqa_acc_strict": float(vs.mean())})
        rq2.append(row)
    summary["rq2"] = {r["config"]: r for r in rq2}
    write_csv(out / "rq2_accuracy.csv", [{k: (json.dumps(v) if isinstance(v, tuple) else v) for k, v in r.items()}
                                         for r in rq2])

    pairs, pv = [], []
    for a, b in combinations(configs, 2):
        n01, n10, p = mcnemar_exact([P[a][i]["hazard_correct"] for i in common_p],
                                    [P[b][i]["hazard_correct"] for i in common_p])
        pairs.append({"a": a, "b": b, "a_only": n01, "b_only": n10, "p": p})
        pv.append(p)
    for p_, adj in zip(pairs, holm(pv)):
        p_["p_holm"] = adj
    summary["pairwise"]["mcnemar_hazard_correct"] = pairs
    write_csv(out / "pairwise_mcnemar_hazard.csv", pairs)

    # quantization drop: PAVE vs VQAv2, paired bootstrap within each dataset
    drops = []
    if common_v:
        hcP = {c: np.array([P[c][i]["hazard_correct"] for i in common_p], float) for c in configs}
        vaV = {c: np.array([V[c][i]["vqa_acc"] for i in common_v], float) for c in configs}
        for size, hi, lo in DROPS:
            if hi not in configs or lo not in configs:
                continue
            dP = hcP[hi] - hcP[lo]
            dV = vaV[hi] - vaV[lo]
            iP = rng.integers(0, len(dP), size=(B, len(dP)))
            iV = rng.integers(0, len(dV), size=(B, len(dV)))
            diff = dP[iP].mean(1) - dV[iV].mean(1)
            drops.append({"size": size, "from": hi, "to": lo,
                          "pave_drop_pp": 100 * float(dP.mean()),
                          "pave_drop_ci_pp": [100 * float(np.percentile(dP[iP].mean(1), q)) for q in (2.5, 97.5)],
                          "vqa_drop_pp": 100 * float(dV.mean()),
                          "vqa_drop_ci_pp": [100 * float(np.percentile(dV[iV].mean(1), q)) for q in (2.5, 97.5)],
                          "diff_pp": 100 * float(dP.mean() - dV.mean()),
                          "diff_ci_pp": [100 * float(np.percentile(diff, q)) for q in (2.5, 97.5)]})
    summary["rq2_drops"] = drops
    write_csv(out / "rq2_quant_drops.csv", [{k: (json.dumps(v) if isinstance(v, list) else v)
                                             for k, v in d.items()} for d in drops])

    # ------------------------------------------------------------ RQ3 timely accuracy
    grid = np.round(np.arange(0.0, 15.01, 0.1), 2)
    curves, rq3 = {}, []
    for c in configs:
        hc = np.array([P[c][i]["hazard_correct"] for i in common_p], bool)
        to = np.array([P[c][i]["total_s"] for i in common_p])
        curves[c] = [float(np.mean(hc & (to <= d))) for d in grid]
        row = {"config": c}
        for d in DEADLINES_TABLE:
            ok = (hc & (to <= d)).astype(float)
            row[f"ta_{d}s"] = float(ok.mean())
            row[f"ta_{d}s_ci"] = wilson(int(ok.sum()), len(ok))
            row[f"ontime_{d}s"] = float(np.mean(to <= d))
        rq3.append(row)
    ranking = {}
    for d in DEADLINES_TABLE:
        ranking[f"{d}s"] = sorted(configs, key=lambda c: -summary_val(rq3, c, f"ta_{d}s"))
    # where the leader changes along the curve
    leaders = []
    prev = None
    for k, d in enumerate(grid):
        best = max(configs, key=lambda c: curves[c][k])
        if max(curves[c][k] for c in configs) == 0:
            best = None
        if best != prev:
            leaders.append({"from_deadline_s": float(d), "leader": best})
            prev = best
    summary["rq3"] = {"table": {r["config"]: r for r in rq3}, "ranking": ranking, "leader_changes": leaders}
    write_csv(out / "rq3_timely.csv", [{k: (json.dumps(v) if isinstance(v, tuple) else v) for k, v in r.items()}
                                       for r in rq3])
    with open(out / "rq3_curves.json", "w") as f:
        json.dump({"grid_s": grid.tolist(), "curves": curves}, f)

    # ------------------------------------------------------------ supplementary (descriptive only)
    # Reference value added after the run: expected accuracy of picking one class uniformly at random
    # from the class list given in the prompt. Used only as context, no tests.
    chance = float(np.mean([1 / len(pave_items[i]["harmful_classes"]) for i in common_p]))
    supp = {"random_pick_reference": chance, "errors": {}, "single_class_acc": {}, "dist_ratio_median": {},
            "session_acc": {}}
    for c in configs:
        cnt = {"correct": 0, "wrong_class": 0, "oov": 0, "null": 0, "invalid": 0}
        for i in common_p:
            g = P[c][i]
            listed = {x.strip().lower() for x in pave_items[i]["harmful_classes"]}
            if g["hazard_correct"]:
                cnt["correct"] += 1
            elif not g["json_valid"]:
                cnt["invalid"] += 1
            elif g["pred_nearest"] is None:
                cnt["null"] += 1
            elif g["pred_nearest"] not in listed:
                cnt["oov"] += 1
            else:
                cnt["wrong_class"] += 1
        supp["errors"][c] = cnt
        single = [i for i in common_p if len(pave_items[i]["harmful_classes"]) == 1]
        supp["single_class_acc"][c] = {"n": len(single),
                                       "acc": float(np.mean([P[c][i]["hazard_correct"] for i in single]))}
        ratios = [P[c][i]["pred_nearest_dist"] / pave_items[i]["gt_nearest_dist"] for i in common_p
                  if P[c][i]["hazard_correct"] and P[c][i].get("pred_nearest_dist")]
        supp["dist_ratio_median"][c] = float(np.median(ratios)) if ratios else None
        by_s = {}
        for i in common_p:
            by_s.setdefault(pave_items[i]["session"], []).append(P[c][i]["hazard_correct"])
        supp["session_acc"][c] = {k: float(np.mean(v)) for k, v in sorted(by_s.items())}
    # accuracy among answers that named a listed class; multi-class items and their chance level;
    # list-position split (classes are listed alphabetically); decode share of total latency
    multi = [i for i in common_p if len(pave_items[i]["harmful_classes"]) > 1]
    first_is_nearest = [i for i in multi if pave_items[i]["harmful_classes"][0] == pave_items[i]["gt_nearest"]]
    first_not_nearest = [i for i in multi if i not in set(first_is_nearest)]
    supp["multi_class"] = {"n": len(multi),
                           "random_pick_reference": float(np.mean([1 / len(pave_items[i]["harmful_classes"])
                                                                   for i in multi])),
                           "n_first_listed_is_nearest": len(first_is_nearest)}
    supp["first_listed_baseline_all"] = float(np.mean([pave_items[i]["harmful_classes"][0] ==
                                                       pave_items[i]["gt_nearest"] for i in common_p]))
    supp["in_list_acc"], supp["multi_acc"], supp["position_split"], supp["decode_share_median"] = {}, {}, {}, {}
    for c in configs:
        inl = [i for i in common_p if P[c][i]["json_valid"] and P[c][i]["pred_nearest"] in
               {x.strip().lower() for x in pave_items[i]["harmful_classes"]}]
        supp["in_list_acc"][c] = {"n": len(inl), "acc": float(np.mean([P[c][i]["hazard_correct"] for i in inl]))}
        supp["multi_acc"][c] = float(np.mean([P[c][i]["hazard_correct"] for i in multi]))
        supp["position_split"][c] = {
            "acc_nearest_listed_first": float(np.mean([P[c][i]["hazard_correct"] for i in first_is_nearest])),
            "acc_otherwise": float(np.mean([P[c][i]["hazard_correct"] for i in first_not_nearest]))}
        supp["decode_share_median"][c] = float(np.median([(P[c][i]["total_s"] - P[c][i]["ttft_s"]) /
                                                          P[c][i]["total_s"] for i in common_p]))
    # per-session composition (for the per-session table)
    comp = {}
    for i in common_p:
        it = pave_items[i]
        d = comp.setdefault(it["session"], {"n": 0, "single_class": 0, "nearest": {}})
        d["n"] += 1
        d["single_class"] += len(it["harmful_classes"]) == 1
        d["nearest"][it["gt_nearest"]] = d["nearest"].get(it["gt_nearest"], 0) + 1
    supp["session_composition"] = comp
    summary["supplementary"] = supp
    write_csv(out / "errors_nearest.csv", [{"config": c, **supp["errors"][c]} for c in configs])

    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    make_figures(out, configs, P, common_p, grid, curves, chance)
    make_tradeoff(out, configs, summary, chance)
    print(json.dumps({"n_pave": len(common_p), "n_vqa": len(common_v), "configs": configs}))


def summary_val(rows, c, k):
    for r in rows:
        if r["config"] == c:
            return r[k]
    return float("nan")


def make_figures(out, configs, P, ids, grid, curves, chance=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                         "axes.spines.right": False})
    # colors: 3B family blues, 7B family oranges; precision by shade
    color = {"3b-bf16": "#08306b", "3b-8bit": "#2171b5", "3b-4bit": "#6baed6",
             "7b-8bit": "#a63603", "7b-4bit": "#fd8d3c"}

    # Fig: latency, TTFT and total, box plots
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.1), sharey=False)
    for ax, metric, title in zip(axes, ["ttft_s", "total_s"], ["Time to first token", "Total latency"]):
        data = [[P[c][i][metric] for i in ids] for c in configs]
        bp = ax.boxplot(data, showfliers=True, whis=(5, 95), widths=0.6, patch_artist=True,
                        flierprops={"markersize": 1.5, "alpha": 0.4})
        for patch, c in zip(bp["boxes"], configs):
            patch.set_facecolor(color[c])
            patch.set_alpha(0.8)
        for med in bp["medians"]:
            med.set_color("black")
        ax.set_xticks(range(1, len(configs) + 1))
        ax.set_xticklabels([LABEL[c].replace(" ", "\n") for c in configs], fontsize=6.5)
        ax.set_title(title, fontsize=8)
        ax.set_ylabel("seconds")
        ax.grid(axis="y", lw=0.3, alpha=0.5)
    fig.tight_layout()
    fig.savefig(out / "fig_latency.pdf")
    fig.savefig(out / "fig_latency.png", dpi=200)
    plt.close(fig)

    # Fig: timely accuracy curve
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for c in configs:
        ls = "-" if c.startswith("3b") else "--"
        ax.plot(grid, [100 * v for v in curves[c]], ls, color=color[c], lw=1.2, label=LABEL[c])
    for d in (1, 3, 10):
        ax.axvline(d, color="gray", lw=0.4, ls=":")
    if chance is not None:
        ax.axhline(100 * chance, color="gray", lw=0.8)
        ax.text(0.2, 100 * chance - 4, "random pick from list", fontsize=6, color="gray")
    ax.set_xlabel("Deadline d (s)")
    ax.set_ylabel("Timely accuracy (%)")
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 62)
    ax.grid(lw=0.3, alpha=0.5)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left", ncol=3)
    fig.tight_layout()
    fig.savefig(out / "fig_timely.pdf")
    fig.savefig(out / "fig_timely.png", dpi=200)
    plt.close(fig)


def make_tradeoff(out, configs, summary, chance):
    """Median total latency vs hazard accuracy, with bootstrap / Wilson CIs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    color = {"3b-bf16": "#08306b", "3b-8bit": "#2171b5", "3b-4bit": "#6baed6",
             "7b-8bit": "#a63603", "7b-4bit": "#fd8d3c"}
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for c in configs:
        r1, r2 = summary["rq1"][c], summary["rq2"][c]
        x, y = r1["total_median"], 100 * r2["hazard_correct"]
        xe = [[x - r1["total_median_ci"][0]], [r1["total_median_ci"][1] - x]]
        ye = [[y - 100 * r2["hazard_correct_ci"][0]], [100 * r2["hazard_correct_ci"][1] - y]]
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt="o" if c.startswith("3b") else "s", color=color[c],
                    ms=5, capsize=2, lw=0.8)
        off = {"7b-4bit": (-16, 15), "3b-bf16": (6, -10)}.get(c, (6, 3))
        ax.annotate(LABEL[c], (x, y), textcoords="offset points", xytext=off, fontsize=6.5)
    if chance is not None:
        ax.axhline(100 * chance, color="gray", lw=0.8)
        ax.text(2.5, 100 * chance + 1, "random pick from list", fontsize=6, color="gray")
    ax.set_xlabel("Median total latency (s)")
    ax.set_ylabel("Nearest hazard correct (%)")
    ax.set_xlim(2, 8.5)
    ax.set_ylim(10, 55)
    ax.grid(lw=0.3, alpha=0.5)
    fig.tight_layout()
    fig.savefig(out / "fig_tradeoff.pdf")
    fig.savefig(out / "fig_tradeoff.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
