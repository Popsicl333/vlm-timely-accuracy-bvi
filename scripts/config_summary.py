"""Quick timing summary for one config (read-only). Usage: python scripts/config_summary.py <config>"""
import json, os, re, statistics as s, sys
c = sys.argv[1]
for d in ["pave", "vqa"]:
    p = f"results/{c}/{d}.jsonl"
    if not os.path.exists(p):
        print(d, "missing"); continue
    r = [json.loads(l) for l in open(p)]
    m = [x for x in r if x["rep"] == 0 and not x["error"]]
    tot = sorted(x["total_s"] for x in m)
    print(f"{d}: {len(r)} rows ({len(m)} main ok) | median TTFT {s.median(x['ttft_s'] for x in m):.2f}s | "
          f"median total {s.median(tot):.2f}s | p95 total {tot[int(.95*len(tot))]:.2f}s | "
          f"errors {sum(1 for x in r if x['error'])} | off-AC {sum(1 for x in r if not x['on_ac'])} | "
          f"peak {max(x.get('peak_mem_gb') or 0 for x in r):.2f}GB | "
          f"swap {r[0]['state_before']['swap_used_mb']}->{r[-1]['state_after']['swap_used_mb']}MB")
    log = open(f"results/{c}/{d}.log").read()
    print("   pauses:", log.count("PAUSED"))
