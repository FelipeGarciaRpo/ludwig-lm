"""P44: what a cap on the QK-norm gains does once a weight reaches it.

Run from results/diag_qk:  python p44_simulacion.py > p44_simulacion.txt

The bound on a layer's attention logits is sqrt(head_dim) times the largest
product of a q weight and a k weight that can meet (one channel in a global
layer, one RoPE pair in a local one). Two ways to cap it at G:

  product cap (Gemini's A and B): when a pair's product a * b passes G,
      scale a and b by sqrt(G / (a * b)). The product stays at G, but the
      ratio a / b is free.
  elementwise clamp (Gemini's C): clamp every weight to |w| <= sqrt(G).
      Any product is then at most G, and each weight is capped on its own.

Each step adds a fixed push to a and to b, as AdamW does when the gradient
keeps its sign. The pushes and the starting weights come from the two
checkpoints in diag_qk_15551_15814.json; the start (4.10, 3.05) is Gemini's
example of a pair that has just reached 12.5.
"""
import json
import math
from pathlib import Path

G = 12.5
CAP = math.sqrt(G)
END = 46800

report = json.loads(Path(__file__).with_name("diag_qk_15551_15814.json").read_text(encoding="utf-8"))
old, new = report["checkpoints"]
steps = new["step"] - old["step"]


def push(layer, side):
    a, b = old["layers"][layer], new["layers"][layer]
    assert a[f"{side}_channel"] == b[f"{side}_channel"], "the largest channel changed"
    return b[f"{side}_max"], (b[f"{side}_max"] - a[f"{side}_max"]) / steps, b[f"{side}_channel"]


def product_cap(a, b, da, db, n):
    for _ in range(n):
        a, b = a + da, b + db
        if a * b > G:
            f = math.sqrt(G / (a * b))
            a, b = a * f, b * f
    return a, b


def clamp(a, b, da, db, n):
    for _ in range(n):
        a, b = min(a + da, CAP), min(b + db, CAP)
    return a, b


print(f"G = {G}, cap per weight = sqrt(G) = {CAP:.4f}, bound = 8 G = {8 * G:.0f}")
print(f"pushes measured between steps {old['step']} and {new['step']} ({steps} steps)\n")

q25, dq25, cq = push(25, "q")
k25, dk25, ck = push(25, "k")
print(f"layer 25: q ch{cq} {q25:.4f} (+{dq25:.3e}/step), k ch{ck} {k25:.4f} (+{dk25:.3e}/step)\n")

n = 27000
print(f"product cap from (4.10, 3.05), q pushed {dq25:.2e}/step, {n} steps:")
for db in (dk25, 0.3e-4, 0.0):
    a, b = product_cap(4.10, 3.05, dq25, db, n)
    print(f"  k pushed {db:.2e}/step: q {a:.2f}, k {b:.2f}, q/k {a / b:.2f}, product {a * b:.2f}")
a, b = clamp(4.10, 3.05, dq25, dk25, n)
print(f"elementwise clamp, same start and pushes: q {a:.3f}, k {b:.3f}, product {a * b:.2f}\n")

print(f"steps until a weight reaches {CAP:.4f} at its current push (elementwise clamp):")
for layer in (24, 25):
    for side in ("q", "k"):
        w, dw, ch = push(layer, side)
        m = (CAP - w) / dw
        print(f"  layer {layer} {side} ch{ch}: {w:.4f} + {dw:.3e}/step -> {m:.0f} steps, step ~{new['step'] + m:.0f}")

t_old, t_new = old["layers"][25]["tight_bound"], new["layers"][25]["tight_bound"]
rate = (t_new - t_old) / steps
print(f"\nlayer 25's tight bound {t_old:.2f} -> {t_new:.2f} ({rate:.5f}/step), linear:")
for target in (80, 100):
    print(f"  {target} at step ~{new['step'] + (target - t_new) / rate:.0f}")
k_pair = t_new / 8 / q25
print(f"\nif the tight pair is q ch{cq}'s, its k weight is {t_new:.2f} / 8 / {q25:.4f} = {k_pair:.3f}")
m = (CAP - q25) / dq25
print(f"when q ch{cq} reaches the cap (step ~{new['step'] + m:.0f}), that k would be {k_pair + dk25 * m:.3f}"
      f" (pushed like ch{ck}) and the pair's bound {8 * CAP * (k_pair + dk25 * m):.1f}")
