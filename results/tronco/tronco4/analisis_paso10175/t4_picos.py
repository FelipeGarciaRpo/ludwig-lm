"""Loss spikes of tronco4, turn by turn, and what each stop rule would have done with them."""
import glob, io, json, sys
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
root = sys.argv[1]
allsp, turns = [], []
for f in sorted(glob.glob(root + "/turno*_cuenta-1.jsonl")):
    rows = [json.loads(l) for l in open(f, encoding="utf-8")]
    n = int(f.split("turno")[-1][:2])
    steps = {r["step"]: r for r in rows if r["type"] == "step"}
    cfg = next(r for r in rows if r["type"] == "config")
    end = next((r for r in rows if r["type"] == "end"), {})
    sp = [r for r in rows if r["type"] == "alarm" and r["alarm"] == "loss_spike_skipped"]
    first = min(steps) if steps else None
    info = []
    for r in sp:
        s = r["step"]
        z = (r["ce"] - r["mean"]) / max(r["std"], 0.01)
        nb = []
        for d in (-2, -1, 1, 2):
            q = steps.get(s + d)
            nb.append(None if q is None else round((q["ce"] - r["mean"]) / max(r["std"], 0.01), 1))
        info.append((s, round(r["ce"] - r["mean"], 3), round(r["std"], 3), round(z, 1), r["in_window"], nb,
                     steps[s]["grad_accum"]))
        allsp.append((n, s, z, r["ce"] - r["mean"], r["std"], nb, steps[s]["grad_accum"]))
    turns.append((n, first, len(steps), cfg["args"]["spike_stop"], end.get("status"), end.get("hours_this_session"),
                  [i[0] for i in info], info))
print("turn first steps stop status hours | spikes (step, ce-mean, std, z, in_window, z of steps -2,-1,+1,+2)")
for n, first, ns, stop, status, hours, sps, info in turns:
    print(f"{n:2d} {first} {ns:4d} stop={stop} {status} {hours} h | {len(sps)} spikes")
    if n >= 12:
        for i in info:
            print("     ", i[:5], "neighbours", i[5])
def cut(sps, first, count, window):
    """The step at which `count` spikes within `window` steps would stop this turn (None: never)."""
    for j in range(len(sps)):
        k = sum(1 for s in sps[: j + 1] if s > sps[j] - window)
        if k >= count:
            return sps[j]
    return None
print("\nwhat each rule does with the spikes of turns 12-27 (cut = the turn would stop there)")
for name, count, window in (("5 in 200", 5, 200), ("10 in 200", 10, 200), ("5 in 100", 5, 100), ("4 in 50", 4, 50),
                            ("3 in 20", 3, 20), ("3 in 10", 3, 10), ("2 in 5", 2, 5)):
    cuts = [(n, cut(sps, first, count, window)) for n, first, ns, stop, status, hours, sps, info in turns if n >= 12]
    print(f"  {name:10}: cuts in turns {[c for c in cuts if c[1] is not None]}")
late = [x for x in allsp if x[0] >= 12]
z = np.array([x[2] for x in late]); d = np.array([x[3] for x in late])
print(f"\nturns 12-27: {len(late)} spikes; z min {z.min():.1f} median {np.median(z):.1f} max {z.max():.1f}; "
      f"ce-mean min {d.min():.3f} median {np.median(d):.3f} max {d.max():.3f}")
nbz = [v for x in late for v in x[5] if v is not None]
print(f"neighbour steps (2 before, 2 after): {len(nbz)} values, above 4 sigma: {sum(v > 4 for v in nbz)}, above 3: "
      f"{sum(v > 3 for v in nbz)}, above 2: {sum(v > 2 for v in nbz)}; median {np.median(nbz):.2f}")
gaps = []
for n, first, ns, stop, status, hours, sps, info in turns:
    if n >= 12:
        gaps += [b - a for a, b in zip(sps, sps[1:])]
gaps = np.array(gaps)
print(f"gaps between consecutive spikes inside a turn: n {len(gaps)}, min {gaps.min()}, <=5: {(gaps <= 5).sum()}, "
      f"<=10: {(gaps <= 10).sum()}, <=20: {(gaps <= 20).sum()}, median {np.median(gaps):.0f}")
for lo, hi, label in ((12, 18, "turns 12-18 (262K-token steps until 7630)"), (19, 27, "turns 19-27 (524K-token steps)")):
    st = sum(ns for n, first, ns, *_ in turns if lo <= n <= hi)
    k = sum(len(sps) for n, first, ns, stop, status, hours, sps, info in turns if lo <= n <= hi)
    sd = [x[4] for x in allsp if lo <= x[0] <= hi]
    print(f"{label}: {k} spikes in {st} steps = 1 per {st / max(k, 1):.0f}; std at the spikes median {np.median(sd):.3f}")
# the steps of turns 12-27 follow one another without gaps (a cut turn saves, and the next one goes on from the
# step after), so a rule can also be counted without the fresh start that each turn gives its counter
import math
sp = sorted(x[1] for x in late)
first12 = min(first for n, first, *_ in turns if n == 12)
last = max(first + ns - 1 for n, first, ns, *_ in turns)
print(f"\nturns 12-27 as one run: steps {first12} to {last}, {len(sp)} skipped")
for w in (10, 20, 50, 100, 200):
    best = max(sum(1 for s in sp if a <= s < a + w) for a in sp)
    print(f"  the most skipped steps in any {w} steps in a row: {best}")
run = longest = 1
for a, b in zip(sp, sp[1:]):
    run = run + 1 if b == a + 1 else 1
    longest = max(longest, run)
print(f"  the longest run of skipped steps one after another: {longest}")
rate = len(sp) / (last - first12 + 1)
def tail(mean, k):                       # P(X >= k), X Poisson
    return 1 - sum(math.exp(-mean) * mean ** i / math.factorial(i) for i in range(k))
print(f"\nif the skipped steps came at random at the measured rate ({rate * 100:.2f} per 100 steps), the chance that a "
      "given stretch of 200 steps holds")
for mult in (1, 2, 3):
    m = rate * mult * 200
    print(f"  at {mult}x the rate ({m:.2f} expected): 5 or more {tail(m, 5):.2%}, 10 or more {tail(m, 10):.4%}")
m = rate * 268
print(f"  a whole turn (268 steps, {m:.2f} expected): 5 or more {tail(m, 5):.1%}, 10 or more {tail(m, 10):.3%}")
