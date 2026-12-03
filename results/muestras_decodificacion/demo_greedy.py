"""The trunk's 8 prompts continued by a public, finished model, 64 tokens each, with the decoding the trunk's
samples use (greedy: always the most likely token) and with ordinary sampling, to see which one loops.

The decoding is written out here, so nothing a model's generation config carries (a repetition penalty, a
temperature) can change it. No KV cache: every token is one forward of the whole row, as in scripts/train.py.

Usage: python -I demo_greedy.py <model id> <prompts.json> <out.json>"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NEW = 64


def rep4(ids):
    """(share of the 4-grams that repeat an earlier one, whether some 4-gram comes three times or more)"""
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    if not grams:
        return 0.0, False
    c = Counter(grams)
    return 1 - len(c) / len(grams), max(c.values()) >= 3


@torch.no_grad()
def continue_(model, ids, eos, mode, seed=0, temp=0.8, top_k=40, top_p=0.95, penalty=1.3):
    g = torch.Generator().manual_seed(seed)
    row, new = list(ids), []
    for _ in range(NEW):
        logits = model(input_ids=torch.tensor([row])).logits[0, -1].float()
        if mode == "greedy":
            nxt = int(logits.argmax())
        elif mode == "greedy_penalty":              # the usual repetition penalty: tokens already there cost more
            seen = torch.tensor(sorted(set(row)))
            logits[seen] = torch.where(logits[seen] > 0, logits[seen] / penalty, logits[seen] * penalty)
            nxt = int(logits.argmax())
        else:                                       # temperature, then top-k, then top-p
            logits = logits / temp
            kth = torch.topk(logits, top_k).values[-1]
            logits[logits < kth] = float("-inf")
            p, idx = torch.softmax(logits, -1).sort(descending=True)
            p[(p.cumsum(0) - p) >= top_p] = 0
            nxt = int(idx[torch.multinomial(p / p.sum(), 1, generator=g)])
        if nxt == eos:
            return new, True
        row.append(nxt)
        new.append(nxt)
    return new, False


def main():
    name, prompts_file, out = sys.argv[1], sys.argv[2], sys.argv[3]
    prompts = json.loads(Path(prompts_file).read_text(encoding="utf-8"))["prompts"]
    t = time.time()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    eos = tok.eos_token_id
    start = [tok.bos_token_id] if tok.bos_token_id is not None else ([eos] if eos is not None else [])
    res = {"model": name, "params": params, "new_tokens": NEW, "load_s": round(time.time() - t, 1),
           "starts_with": start, "generation_config": model.generation_config.to_dict(), "modes": {}}
    modes = [("greedy", 0), ("greedy_penalty", 0), ("sample", 0), ("sample", 1)]
    for mode, seed in modes:
        key = mode if mode != "sample" else f"sample_seed{seed}"
        t, rows = time.time(), []
        for p in prompts:
            ids = start + tok(p, add_special_tokens=False)["input_ids"]
            new, ended = continue_(model, ids, eos, mode, seed)
            share, loop = rep4(new)
            rows.append({"prompt": p, "text": tok.decode(new), "ended": ended, "tokens": len(new),
                         "rep4": round(share, 3), "loop": loop})
        res["modes"][key] = {"seconds": round(time.time() - t, 1), "samples": rows,
                             "loops": sum(r["loop"] for r in rows),
                             "rep4_mean": round(sum(r["rep4"] for r in rows) / len(rows), 3)}
        print(name, key, "loops", res["modes"][key]["loops"], "of", len(rows), "rep4", res["modes"][key]["rep4_mean"],
              f"({res['modes'][key]['seconds']} s)", flush=True)
    Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
