"""The trunk's numbers behind P43 (the ceiling for the router's level), from tronco4's turn logs.

* MoE 0's level by non-resume evaluation: lse, the gap (median 4th - 5th score), z, its spread over the tokens
  sqrt(z - lse²) (z is the mean of lse², so this is the standard deviation of lse over the tokens), the level plus
  3 spreads, the share of tokens whose experts the bias decides, and the rise over 2,000 steps.
* Every layer's spread and level + 3 spreads over the whole trunk: the thresholds of P43's new warning.
* The floor's term (P34, τ 1.5), by 1,000 steps: how often a micro-step's mean level dips under τ while the
  layers' evaluated level sits above it, i.e. how much the level moves between micro-steps.
usage (from the repo root): python results/diagnostico_moe/p43_tronco.py > results/diagnostico_moe/p43_tronco.txt"""
import glob
import json
import re
import statistics as st

files = sorted(glob.glob("results/tronco/tronco4/turno*_cuenta-1.jsonl"), key=lambda f: int(re.search(r"turno(\d+)", f).group(1)))
ev, steps, resumes = {}, {}, set()
for f in files:
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if r["type"] == "eval":
            ev[r["step"]] = r
        elif r["type"] == "step":
            steps[r["step"]] = r
        elif r["type"] == "resume":
            resumes.add(r["step"])
spread = lambda r, i: max(0.0, r["router_z"][i] - r["router_lse"][i] ** 2) ** 0.5
print(f"{len(files)} turns, {len(ev)} evaluations, {len(steps)} steps (last {max(steps)})\n")

print("MoE 0, evaluations every 500 steps from 9000 and every 250 from 12000 (r: the evaluation at a resume):")
print("   step   lse     gap      z   spread  lse+3sd  decides  rise over 2,000 steps")
for s in sorted(ev):
    if s < 9000 or (s < 12000 and s % 500) or (s >= 12000 and s % 250 and s not in resumes):
        continue
    r = ev[s]
    back = ev.get(s - 2000)
    rise = f"{r['router_lse'][0] - back['router_lse'][0]:+.2f}" if back and s % 250 == 0 else ""
    print(f"  {s:5d}{'r' if s in resumes else ' '} {r['router_lse'][0]:5.2f} {r['router_margin'][0]:.5f} {r['router_z'][0]:6.2f} "
          f"{spread(r, 0):6.2f} {r['router_lse'][0] + 3 * spread(r, 0):7.2f} {r['bias_decides'][0]:8.2f}  {rise}")
nr = [s for s in ev if s not in resumes and s > 0]
top = max(nr, key=lambda s: ev[s]["router_lse"][0])
low = min(nr, key=lambda s: ev[s]["router_margin"][0])
print(f"  highest non-resume lse: {ev[top]['router_lse'][0]:.4f} at {top}; lowest non-resume gap: "
      f"{ev[low]['router_margin'][0]:.6f} at {low}")
alls = max(ev, key=lambda s: ev[s]["router_lse"][0])
print(f"  highest lse of any evaluation: {ev[alls]['router_lse'][0]:.4f} at {alls}{' (resume)' if alls in resumes else ''}\n")

print("every MoE layer, every evaluation after step 0:")
cells = [(spread(r, i), r["router_lse"][i] + 3 * spread(r, i), s, i) for s, r in ev.items() if s > 0
         for i in range(len(r["router_lse"]))]
sp = max(cells)
tl = max(cells, key=lambda c: c[1])
m0 = max((c for c in cells if c[3] == 0), key=lambda c: c[1])
print(f"  largest spread over the tokens: {sp[0]:.2f} (MoE {sp[3]}, step {sp[2]})")
print(f"  largest level + 3 spreads: {tl[1]:.2f} (MoE {tl[3]}, step {tl[2]}); MoE 0's largest: {m0[1]:.2f} (step {m0[2]})")
busy = max((max(r["val_load_max_over_mean"]), s) for s, r in ev.items() if s > 0)
print(f"  busiest expert in a validation after step 0: {busy[0]:.3f}x the mean (step {busy[1]})")
for s in (6750, max(ev)):
    print(f"  spreads at step {s}:", " ".join(f"{spread(ev[s], i):.2f}" for i in range(len(ev[s]['router_lse']))))
print()

print("the floor's term (P34, tau 1.5) in the step rows, by 1,000 steps (it is the mean over the step's micro-steps;")
print("skipped spike steps left out):")
print("  steps     share > 0   median of those   max")
for k in range(0, max(steps) // 1000 + 1):
    v = [r["router_floor"] for s, r in steps.items() if s // 1000 == k and not r["skipped_spike"] and not r["skipped_inf"]]
    nz = [x for x in v if x > 0]
    if v:
        print(f"  {k * 1000:5d}+   {len(nz) / len(v):9.0%}   {st.median(nz) if nz else 0:15.1e}   {max(v):.1e}")
low_layers = sorted(range(len(ev[max(ev)]["router_lse"])), key=lambda i: ev[max(ev)]["router_lse"][i])[:4]
print(f"  the lowest layers at step {max(ev)}:", ", ".join(f"MoE {i} {ev[max(ev)]['router_lse'][i]:.2f}" for i in low_layers))
