"""P43's lab runs side by side: the ceiling for the router's level (P43), on the 7M lab model of moe_lab.py.

Layer 0 gets a push up of 0.003 × its mean lse (`--push 0.003 --push-layer 0`) in every run but the two bases;
the ceiling, at τ 4.5, has weight 0.01 (0.002 per layer: 5 MoE layers, as 0.046 in the trunk's 23) or 0.002174
(as the trunk's 0.01). usage (from results/diagnostico_moe): python p43_tabla.py > p43_tabla.txt"""
import json
import statistics as st
from pathlib import Path

RUNS = {"base": "P43_base", "base2": "P43_base2", "empuje": "P43_empuje", "techo 0.01": "P43_empuje_techo",
        "techo tronco": "P43_empuje_techo_tronco"}
TAU, PUSH, N = 4.5, 0.003, 5
W = {"techo 0.01": 0.01, "techo tronco": 0.002174}


def load(name):
    rows = [json.loads(line) for line in open(Path("runs") / f"{name}.jsonl", encoding="utf-8")]
    return [r for r in rows if r["type"] == "step"], [r for r in rows if r["type"] == "probe"]


D = {k: load(v) for k, v in RUNS.items()}
S = {k: v[0] for k, v in D.items()}
P = {k: v[1] for k, v in D.items()}
span = lambda rows, a, b: [r for r in rows if a <= r["step"] < b]
mean = lambda xs: st.mean(xs) if xs else float("nan")

print("lse of layer 0 (the pushed one), mean by 50 steps:")
for k, rows in S.items():
    print(f"  {k:13s}", " ".join(f"{mean([r['lse'][0] for r in span(rows, a, a + 50)]):5.2f}" for a in range(0, 600, 50)))

print("\nwith the ceiling: the equilibrium against delta = push·n/(2w), and layer 0's band over steps 450-599:")
for k, w in W.items():
    rows = S[k]
    first = next((r["step"] for r in rows if r["ceiling"] > 0), None)
    band = [r["lse"][0] for r in span(rows, 450, 600)]
    print(f"  {k}: the term first > 0 at step {first}; layer 0 over steps 450-599: mean {mean(band):.3f} (predicted "
          f"{TAU + PUSH * N / (2 * w):.3f}), min {min(band):.2f}, max {max(band):.2f}, sd {st.pstdev(band):.3f}")
for k in ("base", "base2"):
    band = [r["lse"][0] for r in span(S[k], 450, 600)]
    print(f"  {k}: layer 0 over steps 450-599: mean {mean(band):.3f}, min {min(band):.2f}, max {max(band):.2f}, "
          f"sd {st.pstdev(band):.3f}")

print("\nwithout the ceiling (empuje): where layer 0 breaks")
rows = S["empuje"]
z = next((r for r in rows if r["margin"][0] == 0), None)
print(f"  its gap (median 4th - 5th score) first exactly 0 at step {z['step']}, lse {z['lse'][0]:.2f}" if z else "  gap never 0")
z = next((r for r in rows if all(q["margin"][0] == 0 for q in rows if q["step"] >= r["step"])), None)
print(f"  exactly 0 at every step from step {z['step']}, lse {z['lse'][0]:.2f}" if z else "  never 0 for good")
print("  its busiest expert, mean over 50 steps:")
for x in (2, 5):
    hit = next((a for a in range(100, 551) if mean([r["layer_load_max"][0] for r in span(rows, a, a + 50)]) > x), None)
    print(f"    first above {x}x in steps {hit}-{hit + 49}, mean lse there {mean([r['lse'][0] for r in span(rows, hit, hit + 50)]):.2f}"
          if hit is not None else f"    never above {x}x")
win = [mean([r["layer_load_max"][0] for r in span(S[k], a, a + 50)]) for k in ("base", "base2") for a in range(100, 551)]
print(f"    (the bases' 50-step means from step 100: {min(win):.2f} to {max(win):.2f})")
r = next((r for r in rows if r["step"] >= 250 and r["layer_load_max"][0] > 5), None)
print(f"  a single step above 5x first at step {r['step']}, lse {r['lse'][0]:.2f}")
print(f"  layer 0 at step 600: lse {rows[-1]['lse'][0]:.2f}; busiest over steps 450-599: mean "
      f"{mean([r['layer_load_max'][0] for r in span(rows, 450, 600)]):.2f}, max "
      f"{max(r['layer_load_max'][0] for r in span(rows, 450, 600)):.2f}")

print("\nsteps 450-599, means:")
print(f"  {'run':13s} {'ce':>6s} {'lse L1-L4':>24s} {'load max L0':>11s} {'load max L1-L4':>26s} {'decides L0':>10s} {'decides L1-4':>12s}")
for k, rows in S.items():
    w = span(rows, 450, 600)
    l14 = [mean([r["lse"][i] for r in w]) for i in range(1, 5)]
    ld = [mean([r["layer_load_max"][i] for r in w]) for i in range(5)]
    dc = [mean([r["decides"][i] for r in w]) for i in range(5)]
    print(f"  {k:13s} {mean([r['ce'] for r in w]):6.3f} {' '.join(f'{x:5.2f}' for x in l14):>24s} {ld[0]:11.2f} "
          f"{' '.join(f'{x:5.2f}' for x in ld[1:]):>26s} {dc[0]:10.2f} {mean(dc[1:]):12.2f}")

print("\nvalidation ce:")
for k, rows in S.items():
    print(f"  {k:13s}", " ".join(f"{r['step']}:{r['val_ce']:.4f}" for r in rows if "val_ce" in r))

print("\nthe cross-entropy's push on each layer's level, d(ce)/d(a shift of all its logits), probes from step 300 "
      "(> 0: descent lowers the level):")
for k, probes in P.items():
    late = [p for p in probes if p["step"] >= 300]
    print(f"  {k:13s}", " ".join(f"L{i} {mean([p['ce_level_push'][i] for p in late]):+.1e} (lse {mean([p['lse'][i] for p in late]):.2f})"
                                  for i in range(5)), f"(n={len(late)})")

print("\nfloor term > 0 anywhere:", {k: any(r["floor"] > 0 for r in rows) for k, rows in S.items()})
print("max load of any layer, any step after 250:", {k: max(r["load_max"] for r in rows if r["step"] >= 250) for k, rows in S.items()})
