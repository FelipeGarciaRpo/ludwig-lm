#!/usr/bin/env python3
"""How close the attention logits of a trunk checkpoint are to their ceiling. CPU only: it reads checkpoints and
validation windows, and writes nothing but its report.

``qk_gain_max`` (scripts/train.py, logged at every evaluation) is the largest max|q_norm.w| × max|k_norm.w| over
the layers. With QK-norm (an RMSNorm over head_dim on q and on k, then the head_dim**-0.5 scaling) it bounds every
attention logit of a layer: |logit| <= sqrt(head_dim) × max|q_norm.w| × max|k_norm.w| (RoPE rotates without
changing lengths). A bound is not a logit; this measures both:

1. Weights, from every --ckpt (DCP; only these tensors are read): per layer, the largest |w| of q_norm and k_norm
   and its channel, the bound, and a tighter bound that pairs the channels the way the dot product can use them
   (the same channel in the layers without RoPE; in the others, the RoPE pair i, i + head_dim/2). With two or more
   checkpoints, the change of each layer's gain.
2. With --logits, the real logits: each checkpoint's model runs the same validation windows on the CPU, and in
   every layer each head records its largest logit (and where), and over its rows (a row is one query, from row r0
   on, since the first rows see few keys) the mean of the rows' largest logits, their mean entropy, the share of
   rows whose top key takes more than 99% of the attention, and the mean attention on the window's first key (the
   sink). The model's output is SDPA's, unchanged. On the first window the attention output is also recomputed from
   the recorded logits and compared with SDPA's: a check of the mask, the scaling and the KV heads.

    python scripts/diag_qk.py --ckpt CKPT_A --ckpt CKPT_B --config configs/ludwig2_afmoe_d3_rs4.json \\
        --shards MANIFEST --shard-roots /kaggle/input --windows 2 --logits --out diag_qk.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ludwig_lm.afmoe import LudwigAfmoe, load_config  # noqa: E402  (importing it patches transformers' AFMoE)
from ludwig_lm.data import eos_id_of, expand, load_tokenizer, val_windows  # noqa: E402
from ludwig_lm.shards import val_sets  # noqa: E402
from transformers.integrations.sdpa_attention import sdpa_attention_forward  # noqa: E402
from transformers.modeling_utils import AttentionInterface  # noqa: E402
from transformers.models.afmoe.modeling_afmoe import repeat_kv  # noqa: E402

KEY = "lm.model.layers.{}.self_attn.{}.weight"
_KAGGLE_OWNER = re.compile(r"(/kaggle/input/(?:notebooks|datasets|models)/)[^/\"\s]+")


def public(text: str) -> str:
    """As scripts/train.py: a path under another account's Kaggle dataset loses the username."""
    return _KAGGLE_OWNER.sub(r"\1<usuario>", text)


def one_process_group():
    """dcp.load runs inside a process group: a single CPU process makes its own."""
    if dist.is_available() and not dist.is_initialized():
        store = Path(tempfile.mkdtemp(prefix="diag_qk_")) / "store"
        dist.init_process_group("gloo", init_method=store.as_uri(), rank=0, world_size=1)


def read_meta(path: Path) -> dict:
    return json.loads((path / "meta.json").read_text())


# --------------------------------------------------------------------------- 1. weights
def norm_weights(path: Path, cfg) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(q_norm.w, k_norm.w) of every layer, read alone from the checkpoint."""
    import torch.distributed.checkpoint as dcp

    want = {KEY.format(i, n): torch.empty(cfg.head_dim) for i in range(cfg.num_hidden_layers) for n in ("q_norm", "k_norm")}
    dcp.load({"model": want}, checkpoint_id=str(path))
    return [(want[KEY.format(i, "q_norm")].double(), want[KEY.format(i, "k_norm")].double())
            for i in range(cfg.num_hidden_layers)]


def layer_bounds(wq: torch.Tensor, wk: torch.Tensor, rope: bool, head_dim: int) -> dict:
    aq, ak = wq.abs(), wk.abs()
    if rope:   # RoPE rotates channel i with i + head_dim/2 (rotate_half): a pair can carry its larger gain
        h = head_dim // 2
        tight = float((torch.maximum(aq[:h], aq[h:]) * torch.maximum(ak[:h], ak[h:])).max())
    else:      # without RoPE, channel i of q only meets channel i of k
        tight = float((aq * ak).max())
    s, gain = math.sqrt(head_dim), float(aq.max() * ak.max())
    return {"rope": rope, "q_max": round(float(aq.max()), 4), "q_channel": int(aq.argmax()),
            "k_max": round(float(ak.max()), 4), "k_channel": int(ak.argmax()),
            "q_mean": round(float(aq.mean()), 4), "k_mean": round(float(ak.mean()), 4),
            "gain": round(gain, 6), "bound": round(s * gain, 2), "tight_bound": round(s * tight, 2)}


# --------------------------------------------------------------------------- 2. real logits
class LogitProbe:
    """Per layer and head: the largest logit and where it was; and sums over the rows from r0 on of each row's
    largest logit, its entropy (nats), whether its top key takes > 99%, and its attention on key 0."""

    def __init__(self, n_layers: int, n_heads: int, r0: int, heads_per_chunk: int = 4):
        self.max_logit = torch.full((n_layers, n_heads), -math.inf, dtype=torch.float64)
        self.at = [[None] * n_heads for _ in range(n_layers)]
        self.row_max, self.entropy, self.one_hot, self.sink = (
            torch.zeros(n_layers, n_heads, dtype=torch.float64) for _ in range(4))
        self.rows = torch.zeros(n_layers, dtype=torch.float64)
        self.r0, self.chunk = r0, heads_per_chunk
        self.window = ""          # label of the window that runs, e.g. "es:1"
        self.window_max: dict[str, float] = {}
        self.check = False        # recompute the attention output from the logits on this window
        self.check_err = 0.0

    @torch.no_grad()
    def record(self, module, query, key, value, mask, scaling, out):
        li = module.layer_idx
        b, h, t, _ = query.shape
        s = key.shape[2]
        q = query.float()
        k = repeat_kv(key, module.num_key_value_groups).float()
        v = repeat_kv(value, module.num_key_value_groups).float() if self.check else None
        if mask is None:                                   # SDPA ran with is_causal
            i = torch.arange(t, device=q.device)[:, None] + (s - t)
            valid = (torch.arange(s, device=q.device)[None, :] <= i)[None, None]
        else:                                              # transformers' mask: bool (True attends) or additive
            valid = mask if mask.dtype == torch.bool else mask > torch.finfo(mask.dtype).min / 2
        r0 = min(self.r0, t - 1)
        rows = slice(r0, t)
        for h0 in range(0, h, self.chunk):
            hs = slice(h0, min(h, h0 + self.chunk))
            lg = (q[:, hs] @ k[:, hs].transpose(-1, -2)) * scaling                 # [b, c, t, s]
            lg = lg.masked_fill(~valid, -math.inf)
            row_max = lg.amax(-1)                                                 # [b, c, t]
            lse = torch.logsumexp(lg, -1)
            logp = lg - lse[..., None]
            p = logp.exp()
            ent = -(p * logp.masked_fill(~valid, 0.0)).sum(-1)
            top = (row_max - lse).exp()                                           # the top key's share
            flat = row_max.permute(1, 0, 2).reshape(row_max.shape[1], -1)         # [c, b*t]
            vals, idx = flat.max(-1)
            for j in range(flat.shape[0]):
                if float(vals[j]) > self.max_logit[li, h0 + j]:
                    bi, ti = divmod(int(idx[j]), t)
                    self.max_logit[li, h0 + j] = float(vals[j])
                    self.at[li][h0 + j] = {"window": self.window, "query": ti, "key": int(lg[bi, j, ti].argmax())}
            self.window_max[self.window] = max(self.window_max.get(self.window, -math.inf), float(vals.max()))
            self.row_max[li, hs] += row_max[:, :, rows].double().sum((0, 2))
            self.entropy[li, hs] += ent[:, :, rows].double().sum((0, 2))
            self.one_hot[li, hs] += (top[:, :, rows] > 0.99).double().sum((0, 2))
            self.sink[li, hs] += p[:, :, rows, 0].double().sum((0, 2))
            if self.check:
                ref = p @ v[:, hs]                                                # [b, c, t, d]
                got = out[:, :, hs].float().transpose(1, 2)                       # SDPA's output is [b, t, h, d]
                self.check_err = max(self.check_err, float((ref - got).abs().max()))
        self.rows[li] += b * (t - r0)

    def summary(self) -> dict:
        n = self.rows.clamp_min(1.0)[:, None]

        def r(x, d):
            return [[round(float(v), d) for v in row] for row in x]
        return {"max_logit": r(self.max_logit, 3), "at": self.at, "mean_row_max": r(self.row_max / n, 3),
                "mean_entropy": r(self.entropy / n, 4), "one_hot_share": r(self.one_hot / n, 4),
                "sink": r(self.sink / n, 4), "rows_per_layer": [int(x) for x in self.rows], "r0": self.r0,
                "window_max": {w: round(m, 3) for w, m in self.window_max.items()}, "check_err": self.check_err}


PROBE: LogitProbe | None = None


def probed_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    out, weights = sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                          **kwargs)
    if PROBE is not None:
        PROBE.record(module, query, key, value, attention_mask, scaling, out)
    return out, weights


def load_model(path: Path, cfg, model: LudwigAfmoe | None = None) -> LudwigAfmoe:
    """The model part of a checkpoint (no optimizer state), in place into ``model`` (FP32, CPU)."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import FileSystemReader

    model = model if model is not None else LudwigAfmoe(cfg)
    model.eval()
    saved = set(FileSystemReader(str(path)).read_metadata().state_dict_metadata)
    sd = model.state_dict()
    want = {k: v for k, v in sd.items() if "model." + k in saved}
    got = {v.data_ptr() for v in want.values()}
    left = [k for k, v in sd.items() if k not in want and v.data_ptr() not in got]   # tied copies are fine
    if left:
        raise SystemExit(f"{public(str(path))}: the checkpoint lacks {len(left)} of the model's tensors, e.g. {left[:3]}")
    dcp.load({"model": want}, checkpoint_id=str(path))
    return model


def val_order(a, tok, eos: int) -> list[tuple[str, int, torch.Tensor, int]]:
    """(domain, index, window, UTF-8 bytes of its targets), round-robin over the domains: a time limit still
    leaves every domain measured."""
    if a.shards:
        sets = {d: w for d, (w, _) in val_sets(a.shards, tok, a.seq, a.windows, 0, 1, a.shard_roots).items()}
    else:
        sets = {"val": val_windows(expand(a.val), tok, a.seq, a.windows, 0, 1, eos)[0]}
    out = []
    for i in range(a.windows):
        for d, w in sets.items():
            out.append((d, i, w[i], len(tok.decode(w[i][1:].tolist(), skip_special_tokens=True).encode("utf-8"))))
    return out


def measure(model, cfg, order, a) -> dict:
    global PROBE
    probe = LogitProbe(cfg.num_hidden_layers, cfg.num_attention_heads, r0=min(128, a.seq // 4))
    per: dict[str, list[float]] = {}
    t0, done = time.time(), 0
    PROBE = probe
    try:
        for n, (dom, i, w, n_bytes) in enumerate(order):
            if time.time() - t0 > a.max_minutes * 60:
                print(f"  time limit ({a.max_minutes} min): {done} of {len(order)} windows", flush=True)
                break
            probe.window, probe.check = f"{dom}:{i}", n == 0
            tw = time.time()
            with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=a.amp == "bf16"):
                _, mets = model(w[None])
            nats = float(mets["ce"]) * (w.numel() - 1)
            acc = per.setdefault(dom, [0.0, 0.0, 0.0])
            acc[0], acc[1], acc[2] = acc[0] + nats, acc[1] + w.numel() - 1, acc[2] + n_bytes
            done += 1
            print(f"  window {n + 1}/{len(order)} {dom}:{i}  ce {float(mets['ce']):.4f}  "
                  f"largest logit {probe.window_max[probe.window]:.2f}  {time.time() - tw:.0f} s", flush=True)
    finally:
        PROBE = None
    res = probe.summary()
    res["windows"], res["seconds"] = done, round(time.time() - t0, 1)
    res["by_domain"] = {d: {"windows": sum(1 for o in order[:done] if o[0] == d), "ce": round(x[0] / x[1], 5),
                            "bpb": round(x[0] / math.log(2.0) / x[2], 5) if x[2] else None}
                        for d, x in per.items()}
    for d in res["by_domain"]:
        res["by_domain"][d]["max_logit"] = max(m for w, m in probe.window_max.items() if w.split(":")[0] == d)
    return res


# --------------------------------------------------------------------------- report
def print_weights(c: dict, before: dict | None):
    print(f"\nstep {c['step']} ({c['tag']}): qk_gain_max {c['qk_gain_max']:.4f}, bound {c['bound']:.1f}, "
          f"tightest layer bound {c['tight_bound']:.1f}")
    print("layer | rope | max|q| ch | max|k| ch | mean|q| mean|k| |  gain  | bound | tight" +
          (f" | gain change since {before['step']}" if before else ""))
    for i, x in enumerate(c["layers"]):
        line = (f"{i:5d} | {'yes' if x['rope'] else ' no'}  | {x['q_max']:6.3f} {x['q_channel']:2d} | "
                f"{x['k_max']:6.3f} {x['k_channel']:2d} |  {x['q_mean']:5.3f}  {x['k_mean']:5.3f} | "
                f"{x['gain']:6.3f} | {x['bound']:5.1f} | {x['tight_bound']:5.1f}")
        if before:
            line += f" | {x['gain'] - before['layers'][i]['gain']:+.4f}"
        print(line)


def print_logits(c: dict, res: dict):
    print(f"\nstep {c['step']}: real logits on {res['windows']} windows of {res['seq']} tokens "
          f"(rows from {res['r0']} on for the means), {res['seconds']:.0f} s; check: the attention recomputed from "
          f"the logits differs from SDPA's by at most {res['check_err']:.2e}")
    print("layer | rope | bound | tight | largest logit (head, query->key, window) | of the bound | "
          "row max | entropy | rows >99% | sink")
    for i, x in enumerate(c["layers"]):
        row = res["max_logit"][i]
        hd = max(range(len(row)), key=lambda j: row[j])
        at = res["at"][i][hd]
        print(f"{i:5d} | {'yes' if x['rope'] else ' no'}  | {x['bound']:5.1f} | {x['tight_bound']:5.1f} | "
              f"{row[hd]:6.2f} (h{hd:02d}, {at['query']}->{at['key']}, {at['window']}) | {row[hd] / x['bound']:6.0%} | "
              f"{max(res['mean_row_max'][i]):7.2f} | {min(res['mean_entropy'][i]):7.3f} | "
              f"{max(res['one_hot_share'][i]):9.0%} | {max(res['sink'][i]):4.0%}")
    print("  (row max: the head with the largest mean; entropy: the head with the smallest; rows >99% and sink: "
          "the head with the largest)")
    for d, x in res["by_domain"].items():
        print(f"  {d}: {x['windows']} windows, ce {x['ce']}, bpb {x['bpb']}, largest logit {x['max_logit']:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", action="append", required=True, help="a checkpoint directory (with .metadata); repeat")
    ap.add_argument("--config", required=True)
    ap.add_argument("--tokenizer", default=str(ROOT / "tokenizer" / "tokenizer.json"))
    ap.add_argument("--logits", action="store_true", help="also run the model and measure the real logits")
    ap.add_argument("--shards", help="the shards' manifest.json: validation windows per domain, as the evaluation")
    ap.add_argument("--shard-roots", nargs="*", default=[])
    ap.add_argument("--val", nargs="+", help="or validation parquet files")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--windows", type=int, default=2, help="windows per domain")
    ap.add_argument("--amp", choices=["none", "bf16"], default="none", help="none: FP32, the most faithful")
    ap.add_argument("--max-minutes", type=float, default=45.0, help="per checkpoint: stop taking windows after this")
    ap.add_argument("--threads", type=int, default=0, help="0: every CPU")
    ap.add_argument("--eos-id", type=int, default=-1)
    ap.add_argument("--out", default="diag_qk.json")
    a = ap.parse_args()
    if a.logits and not (a.shards or a.val):
        ap.error("--logits needs --shards or --val")
    torch.set_num_threads(a.threads or os.cpu_count() or 1)
    one_process_group()
    cfg = load_config(a.config)
    rope = [t == "sliding_attention" for t in cfg.layer_types]
    ckpts = sorted((Path(p) for p in a.ckpt), key=lambda p: read_meta(p)["step"])
    report = {"config": a.config, "head_dim": cfg.head_dim, "torch": torch.__version__, "threads": torch.get_num_threads(),
              "checkpoints": []}
    print(f"torch {torch.__version__}, {torch.get_num_threads()} threads; {len(ckpts)} checkpoints", flush=True)
    for p in ckpts:
        t = time.time()
        meta = read_meta(p)
        layers = [layer_bounds(wq, wk, rope[i], cfg.head_dim) for i, (wq, wk) in enumerate(norm_weights(p, cfg))]
        c = {"path": public(str(p)), "step": meta["step"], "tag": meta.get("tag"),
             "qk_gain_max": max(x["gain"] for x in layers), "bound": max(x["bound"] for x in layers),
             "tight_bound": max(x["tight_bound"] for x in layers), "layers": layers, "read_s": round(time.time() - t, 1)}
        report["checkpoints"].append(c)
        print_weights(c, report["checkpoints"][0] if len(report["checkpoints"]) > 1 else None)
    Path(a.out).write_text(json.dumps(report, indent=1))
    if a.logits:
        AttentionInterface.register("sdpa", probed_sdpa)
        tok = load_tokenizer(a.tokenizer)
        eos = a.eos_id if a.eos_id >= 0 else eos_id_of(tok, cfg.eos_token_id)
        order = val_order(a, tok, eos)
        print(f"\nvalidation: {len(order)} windows ({a.windows} per domain) of {a.seq} tokens; FP32"
              if a.amp == "none" else f"\nvalidation: {len(order)} windows; bf16 autocast", flush=True)
        model = None
        for c, p in zip(report["checkpoints"], ckpts):
            t = time.time()
            model = load_model(p, cfg, model)
            print(f"\nstep {c['step']}: model read in {time.time() - t:.0f} s", flush=True)
            res = measure(model, cfg, order, a)
            res["seq"], res["amp"] = a.seq, a.amp
            c["logits"] = res
            print_logits(c, res)
            Path(a.out).write_text(json.dumps(report, indent=1))
    print(f"\nreport: {a.out}")


if __name__ == "__main__":
    main()
