"""Repetition in tronco4's stored samples, evaluation by evaluation, with the measure demo_greedy.py uses:
the continuation's text is tokenized again with the repo's tokenizer.

Usage: python -I rep_ludwig.py <repo> [<pasted step json>] > out"""
import glob
import json
import sys
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

sys.stdout.reconfigure(encoding="utf-8")
repo = Path(sys.argv[1])
tok = Tokenizer.from_file(str(repo / "tokenizer" / "tokenizer.json"))


def rep4(ids):
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    if not grams:
        return 0.0, False
    c = Counter(grams)
    return 1 - len(c) / len(grams), max(c.values()) >= 3


sets = []
for f in sorted(glob.glob(str(repo / "results" / "tronco" / "tronco4" / "turno*_cuenta-*.jsonl"))):
    for line in open(f, encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            if r.get("type") == "samples":
                sets.append((r["step"], r["tokens"], r["samples"], Path(f).name))
if len(sys.argv) > 2:
    p = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    sets.append((p["step"], p["step"] * 262144, p["samples"], "pegado en el chat"))

for step, tokens, samples, src in sets:
    out = []
    for s in samples:
        ids = tok.encode(s["text"], add_special_tokens=False).ids
        share, loop = rep4(ids)
        out.append((len(ids), share, loop, s["ended"]))
    print(f"step {step:5d}  tokens {tokens / 1e9:.3f}B  loops {sum(o[2] for o in out)} of {len(out)}  "
          f"rep4 mean {sum(o[1] for o in out) / len(out):.3f}  per prompt "
          + " ".join(f"{o[1]:.2f}{'L' if o[2] else ''}{'.' if o[3] else ''}" for o in out)
          + f"  lengths {[o[0] for o in out]}  ({src})")
