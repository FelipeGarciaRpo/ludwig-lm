"""The router of each MoE layer of tronco4 along the run, from the eval rows of every turn's log."""
import glob, io, json, sys
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
root = sys.argv[1]
layers = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0]
evals = {}
for f in sorted(glob.glob(root + "/turno*_cuenta-1.jsonl")):
    n = int(f.split("turno")[-1][:2])
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        if r.get("type") == "eval" and "router_lse" in r:
            r["_turn"] = n
            evals[r["step"]] = r                      # the last row of a step wins (a resume repeats none)
steps = sorted(evals)
print(f"{len(steps)} eval rows, steps {steps[0]} to {steps[-1]}; keys of the last one:")
print(sorted(k for k in evals[steps[-1]] if not k.startswith("_")))
KEYS = ("router_lse", "router_z", "router_margin", "bias_range", "bias_decides", "val_load_max_over_mean",
        "score_mean_min", "score_mean_max", "score_sd_min", "score_sd_max", "router_common", "router_offset_std",
        "router_specific_std", "bias_score_corr")
for li in layers:
    print(f"\n=== MoE layer {li} ===")
    print("turn  step    lse      z   var(lse)  margin     range  range/gap decides  load  s_mean min..max    "
          "s_sd min..max   common off_std spec_std  corr")
    for s in steps:
        r = evals[s]
        g = lambda k: r[k][li] if k in r and len(r[k]) > li else float("nan")
        lse, z = g("router_lse"), g("router_z")
        m, rg = g("router_margin"), g("bias_range")
        print(f"{r['_turn']:3d} {s:6d} {lse:7.3f} {z:7.2f} {z - lse * lse:7.3f} {m:9.6f} {rg:8.5f} "
              f"{rg / max(m, 1e-12):7.1f} {g('bias_decides'):7.3f} {g('val_load_max_over_mean'):6.3f} "
              f"{g('score_mean_min'):7.4f} {g('score_mean_max'):7.4f} {g('score_sd_min'):7.4f} {g('score_sd_max'):7.4f} "
              f"{g('router_common'):7.3f} {g('router_offset_std'):7.3f} {g('router_specific_std'):7.3f} "
              f"{g('bias_score_corr'):6.3f}")
last = evals[steps[-1]]
print(f"\n=== every layer at step {steps[-1]} ===")
print("layer   lse      z    margin     range  range/gap decides  load  s_mean min..max   s_sd min..max  common off_std "
      "spec_std")
for li in range(len(last["router_lse"])):
    g = lambda k: last[k][li]
    print(f"{li:4d} {g('router_lse'):7.3f} {g('router_z'):7.2f} {g('router_margin'):9.6f} {g('bias_range'):8.5f} "
          f"{g('bias_range') / max(g('router_margin'), 1e-12):7.1f} {g('bias_decides'):7.3f} "
          f"{g('val_load_max_over_mean'):6.3f} {g('score_mean_min'):7.4f} {g('score_mean_max'):7.4f} "
          f"{g('score_sd_min'):7.4f} {g('score_sd_max'):7.4f} {g('router_common'):6.3f} {g('router_offset_std'):7.3f} "
          f"{g('router_specific_std'):7.3f}")
# the level of every layer at a few steps, to see which ones move
pick = [s for s in steps if s in (2000, 2097, 4000, 6000, 8000, 9000, 10000)] or steps[:: max(1, len(steps) // 8)]
print("\n=== level (lse) of every layer at a few steps ===")
print("layer " + " ".join(f"{s:>8d}" for s in pick))
for li in range(len(last["router_lse"])):
    print(f"{li:5d} " + " ".join(f"{evals[s]['router_lse'][li]:8.3f}" for s in pick))
print("\n=== gap (router_margin) of every layer at the same steps ===")
for li in range(len(last["router_lse"])):
    print(f"{li:5d} " + " ".join(f"{evals[s]['router_margin'][li]:8.5f}" for s in pick))
# the slope of layer 0's level per 1000 steps, in stretches
x = np.array(steps, dtype=float)
y = np.array([evals[s]["router_lse"][0] for s in steps])
print("\n=== slope of the level of MoE layer 0, per 1000 steps ===")
for lo, hi in ((2000, 4000), (4000, 6000), (6000, 8000), (8000, 10001), (9000, 10001)):
    k = (x >= lo) & (x <= hi)
    if k.sum() >= 2:
        print(f"  steps {lo}-{hi}: {np.polyfit(x[k], y[k], 1)[0] * 1000:.3f} per 1000 steps ({k.sum()} points)")
