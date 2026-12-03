"""Text report of demo_greedy.py's outputs. Usage: python -I demo_report.py <out.txt> <demo.json>..."""
import json
import sys
from pathlib import Path

LOOP = 0.2          # a continuation counts as looping when a fifth of its 4-grams repeat an earlier one
lines = []
for f in sys.argv[2:]:
    r = json.loads(Path(f).read_text(encoding="utf-8"))
    lines.append(f"===== {r['model']}  {r['params'] / 1e6:.0f}M parameters  starts with {r['starts_with']}")
    gc = {k: v for k, v in r["generation_config"].items()
          if k in ("repetition_penalty", "temperature", "top_p", "top_k", "do_sample", "no_repeat_ngram_size")}
    lines.append(f"its own generation config (not used here): {gc}")
    for key, m in r["modes"].items():
        n = sum(s["rep4"] >= LOOP for s in m["samples"])
        lines.append(f"--- {key}: looping {n} of {len(m['samples'])}  rep4 mean {m['rep4_mean']:.3f}  "
                     f"per prompt {' '.join(format(s['rep4'], '.2f') for s in m['samples'])}  ({m['seconds']} s)")
        for s in m["samples"]:
            p = s["prompt"].replace("\n", "\\n")
            t = s["text"].replace("\n", "\\n")
            lines.append(f"  [{p}] >> {t}{' <EOS>' if s['ended'] else ''}")
Path(sys.argv[1]).write_text("\n".join(lines) + "\n", encoding="utf-8")
print("written", sys.argv[1], len(lines), "lines")
