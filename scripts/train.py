#!/usr/bin/env python3
"""Ludwig 2's training loop: the AFMoE model on 2×T4 with FSDP2. T0.3/T2 use it now, the trunk later.

The model, sharding, precision and optimizers are the ones T0.2 v2 measured (scripts/bench_afmoe.py). The
defaults are the pieces it selected: one matmul per expert (``grouped_mm``, which is a loop on the T4), FP32
residual stream, FP16 gradient reduce-scatter, FSDP2 prefetch, and Muon's momentum in CPU RAM, which keeps
the reserved memory under the G0 limit of 13.5 GiB. What a real run adds:

  data         --shards: T1's pre-tokenized shards (ludwig_lm.shards.ShardReader; MeCo tags left out of the
               loss with --meta mask), with validation per domain; or --train/--val: parquet read by
               ludwig_lm.data.PackedReader (T0.3/T2). Both resume exactly
  schedule     WSD: linear warm-up, constant, optional 1−√ decay over the last --decay-steps steps;
               optional batch ramp (--ramp-tokens)
  evaluation   validation loss and bits per byte on fixed held-out windows, per domain with --shards; with
               --samples, the model then continues a few fixed prompts, greedily, and prints them (P38), and
               with --sample-temperature it continues them again, sampling (P39)
  alarms       the design's table (5.4): a loss spike above mean + 4σ is skipped, 3 within 200 steps stop
               the run; with --balance-stop, so does a broken expert balance (P30). Both stops save. Everything
               else is logged as an alarm row
  router       every step logs the router's health (P29): its mean level (z_router; --z-router-alarm warns when
               it stays low, P30) and the smallest median gap between each token's k-th and (k+1)-th expert score;
               each evaluation logs it per MoE layer, with the level as z and signed lse, and flags a layer near
               the first trunk's broken ones (P31). It also logs what the expert bias has to cancel (P35): the part
               of the router's input common to all tokens and the offset it gives each expert
  attention    with --qk-gain-cap G (P44), every optimizer step that runs ends by clamping each weight of every
               layer's q_norm and k_norm to [−√G, √G], so that no attention logit can pass √head_dim × G; each
               evaluation logs those weights per layer, with the gain they allow and how many sit at the cap
  checkpoints  ludwig_lm.checkpoint: the full state; each resume checks the state bit for bit and the first
               batch against its saved hash
  time limit   --max-hours: save and stop cleanly, before Kaggle's 12 h

Kaggle 2×T4: notebooks/t0_3_t2_lr_2xT4.ipynb
CPU logic:   python scripts/test_train_cpu.py
Writes one JSON row per event to --out: config, step, eval, alarm, save, resume, end.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
from collections import deque
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
# P31: an evaluation flags an MoE layer near the first trunk's broken ones (its probe: the healthy layers
# reached 66%, 17x and 1.85x; the broken ones started at 92%, 22x and 4.49x)
WATCH_DECIDES, WATCH_RANGE_OVER_GAP, WATCH_BUSIEST = 0.8, 20.0, 2.0
# P43: a level within WATCH_BELOW_CEILING of the ceiling, and a tail of tokens that reaches WATCH_TAIL_LSE, where
# the top-k starts to pick between equal FP32 scores (level + 3 spreads over the tokens: at most 10.06 in the
# tronco4 up to step 13000, MoE 3 at 6750; MoE 0's highest 8.88, at 13000)
WATCH_BELOW_CEILING, WATCH_TAIL_LSE = 1.0, 13.0
sys.path.insert(0, str(ROOT))
import ludwig_lm  # noqa: E402
from ludwig_lm import checkpoint as ckpt  # noqa: E402
from ludwig_lm.afmoe import (ExpertBalancer, LossWeights, LudwigAfmoe, count_params,  # noqa: E402
                             flops_per_token, load_config, shard_model)
from ludwig_lm.data import (PackedReader, batch_hash, eos_id_of, expand, load_tokenizer,  # noqa: E402
                            peek_batch, val_windows)
from ludwig_lm.muon import DynamicLossScaler, build_optimizers  # noqa: E402
from ludwig_lm.sampling import rep4, sample_candidates  # noqa: E402
from ludwig_lm.shards import ShardReader, TokenStream, loss_mask, val_sets  # noqa: E402

T4_PEAK_TFLOPS = 65.0
LN2 = math.log(2.0)


def parse(argv=None):
    ap = argparse.ArgumentParser(description="Ludwig 2 training loop (AFMoE, FSDP2)")
    a = ap.add_argument
    g = ap.add_argument_group("model and speed pieces (defaults: what T0.2 v2 selected)")
    g.add_argument("--config", default=str(ROOT / "configs" / "ludwig2_afmoe.json"))
    g.add_argument("--moe-impl", default="grouped_mm", choices=["grouped_mm", "padded_bmm", "eager"])
    g.add_argument("--residual", default="fp32", choices=["fp32", "fp16"])
    g.add_argument("--reduce", default="fp16", choices=["fp16", "fp32"])
    g.add_argument("--no-prefetch", action="store_true")
    g.add_argument("--momentum-device", default="cpu", choices=["cpu", "gpu"])
    g.add_argument("--ce-chunk", type=int, default=1024)
    g.add_argument("--seed", type=int, default=0, help="model initialisation")
    g = ap.add_argument_group("data")
    g.add_argument("--tokenizer", required=True, help="tokenizer.json")
    g.add_argument("--shards", default="", help="T1: the build's manifest.json (instead of --train/--val)")
    g.add_argument("--shard-roots", nargs="*", default=["/kaggle/input"],
                   help="where to look for shards not next to the manifest (one Kaggle dataset per batch)")
    g.add_argument("--meta", default="mask", choices=["mask", "keep", "strip"],
                   help="MeCo tags in the shards: out of the loss (mask), trained (keep) or removed (strip)")
    g.add_argument("--eval-domains", nargs="*", default=[], help="with --shards: these domains (default: all)")
    g.add_argument("--train", nargs="+", default=[], help="parquet files or globs")
    g.add_argument("--val", nargs="+", default=[], help="parquet files or globs, never trained on")
    g.add_argument("--text-column", default="text")
    g.add_argument("--rows-per-slice", type=int, default=1024)
    g.add_argument("--data-seed", type=int, default=0)
    g.add_argument("--eos-id", type=int, default=-1, help="-1: the tokenizer's <|endoftext|>")
    g.add_argument("--seq", type=int, default=2048)
    g.add_argument("--micro", type=int, default=8, help="sequences per GPU per micro-step")
    g.add_argument("--tokens-per-step", type=int, default=262144, help="0.25M tokens (design 5.1)")
    g.add_argument("--ramp-tokens", type=float, default=0, help="from this many tokens on, --tokens-per-step-after")
    g.add_argument("--tokens-per-step-after", type=int, default=524288)
    g = ap.add_argument_group("schedule and optimizers")
    g.add_argument("--steps", type=int, required=True, help="optimizer steps of the whole schedule")
    g.add_argument("--warmup", type=int, default=2000, help="design: 2,000 steps (Ludwig 1: 1,000 of 131K tokens)")
    g.add_argument("--decay-steps", type=int, default=0, help="1−√ decay over the last N steps (0: constant LR)")
    g.add_argument("--lr", type=float, default=1.5e-3,
                   help="Muon peak LR (Ludwig 1: 3x the base; its A/B of Oct 31 chose x3 over x1)")
    g.add_argument("--adamw-lr", type=float, default=5e-4, help="AdamW peak LR: Ludwig 1's base")
    g.add_argument("--lr-mult", type=float, default=1.0, help="multiplies both peaks (the T2 sweep)")
    g.add_argument("--weight-decay", type=float, default=0.1)
    g.add_argument("--muon-wd-lr", default="adamw", choices=["adamw", "muon"],
                   help="the LR Muon's weight decay follows. adamw (Ludwig 1): each step removes adamw_lr x wd "
                        "of every matrix; muon: lr x wd, 3x faster with these peaks")
    g.add_argument("--clip", type=float, default=1.0)
    g.add_argument("--qk-gain-cap", type=float, default=0.0,
                   help="P44: G. After every optimizer step that runs (none on an FP16 overflow or a skipped loss "
                        "spike), each weight of every layer's q_norm and k_norm is clamped to [−√G, √G], in place on "
                        "each process's shard. An attention logit is then within ±√head_dim × G (8 × 12.5 = 100 in "
                        "the trunk). 0: off")
    g.add_argument("--balance", default="smebu", choices=["smebu", "sign", "quantile"],
                   help="how the expert bias follows the load. smebu and sign take steps of a fixed size (--lam, "
                        "--gamma); quantile (P35) moves the bias toward the value that would balance a sample of the "
                        "step's tokens, and ignores both")
    g.add_argument("--balance-damp", type=float, default=0.5,
                   help="quantile: the fraction of the way to that value the bias moves each step")
    g.add_argument("--balance-sample", type=int, default=512,
                   help="quantile: tokens per GPU and micro-step in its sample (2 GPUs × 8 micro-steps: 8,192 a step)")
    g.add_argument("--router-offsets", default="free", choices=["free", "equal"],
                   help="equal (P35): after each optimizer step, take from the router's rows part of the differences "
                        "between the experts' offsets along the step's mean router input, which the bias otherwise "
                        "has to cancel while they move")
    g.add_argument("--router-offsets-rate", type=float, default=0.1,
                   help="the part taken per step. 1 takes it all with one step's mean, and then the rows follow what "
                        "is particular to each step's text; 0.1 removes what persists in ~10 steps")
    g.add_argument("--bias-reset-step", type=int, default=-1,
                   help="at the end of this step the offsets are equalised in full and the expert bias is set to zero "
                        "instead of updated (-1: never). For the step where --router-offsets equal first applies to "
                        "a run that had offsets (P35: tronco3's 790): its bias was cancelling them. A step, not an "
                        "event of the resume: once the run is past it, it does nothing, and a resumed run equals an "
                        "uninterrupted one")
    g.add_argument("--lam", type=float, default=1e-2, help="SMEBU step (T0.2 v2: 0.01 balanced best)")
    g.add_argument("--lam-final", type=float, default=None,
                   help="SMEBU step from --lam-steps on (P30: 0.01 balances the start fast, then DeepSeek-V3's 0.001)")
    g.add_argument("--lam-steps", type=int, default=0, help="steps with --lam before --lam-final")
    g.add_argument("--gamma", type=float, default=1e-3, help="sign-update step")
    g.add_argument("--seq-aux", type=float, default=1e-4)
    g.add_argument("--router-z", type=float, default=0.0,
                   help="router z-loss. 0 (P30): made for softmax routers; with sigmoid scores it pushed the logits "
                        "down until SMEBU's bias decided every token, and the trunk's balance broke at step ~1250")
    g.add_argument("--router-floor", type=float, default=0.0,
                   help="P33, plan B: weight of a floor for each MoE layer's level, (τ − mean lse)² below τ (0: off)")
    g.add_argument("--router-floor-lse", type=float, default=1.2,
                   help="τ of --router-floor, in signed lse: 1.2 ≈ the z_router alarm's 1.5 (1.2² ≈ 1.5)")
    g.add_argument("--router-ceiling", type=float, default=0.0,
                   help="P43: weight of a ceiling for each MoE layer's level, (mean lse − τ)² above τ (0: off)")
    g.add_argument("--router-ceiling-lse", type=float, default=8.0,
                   help="τ of --router-ceiling, in signed lse: 8, well below the ~13 where the top-k starts to "
                        "choose between equal FP32 scores")
    g.add_argument("--output-z", type=float, default=1e-4)
    g = ap.add_argument_group("evaluation and alarms")
    g.add_argument("--eval-every", type=int, default=50, help="0: only at the start, before the decay and at the end")
    g.add_argument("--eval-windows", type=int, default=64, help="held-out windows per GPU (per domain with --shards)")
    g.add_argument("--samples", default="",
                   help="P38: a JSON file with a list of prompts under 'prompts'; after each evaluation the model "
                        "continues every one greedily, and rank 0 logs and prints the text (empty: no samples)")
    g.add_argument("--sample-tokens", type=int, default=64, help="tokens each continuation gets")
    g.add_argument("--sample-temperature", type=float, default=0.0,
                   help="P39: above 0, each evaluation continues the prompts a second time, drawing every token "
                        "with this temperature from what top-k, top-p and min-p leave (llama.cpp's default chain); "
                        "0: only the greedy samples")
    g.add_argument("--sample-top-k", type=int, default=40)
    g.add_argument("--sample-top-p", type=float, default=0.95)
    g.add_argument("--sample-min-p", type=float, default=0.05)
    g.add_argument("--sample-seed", type=int, default=0,
                   help="prompt j draws from its own generator, seeded with seed x 1000 + j at every evaluation")
    g.add_argument("--spike-sigma", type=float, default=4.0)
    g.add_argument("--spike-window", type=int, default=200)
    g.add_argument("--spike-min-history", type=int, default=50)
    g.add_argument("--spike-stop", type=int, default=3, help="skipped spikes within --spike-window that stop the run")
    g.add_argument("--balance-stop", type=float, default=0.0,
                   help="stop and save when the busiest expert is above this many times the mean in --balance-frac "
                        "of the last --balance-window steps (0: never; P30: 3)")
    g.add_argument("--balance-window", type=int, default=50)
    g.add_argument("--balance-frac", type=float, default=0.8)
    g.add_argument("--balance-min-step", type=int, default=200, help="a run from scratch balances first")
    g.add_argument("--z-router-alarm", type=float, default=0.0,
                   help="alarm when the mean router z-loss value stays below this for --z-router-window steps "
                        "(0: never; P30: 1.5, the level the first trunk crossed ~250 steps before its break). With "
                        "the floor on (P34) it says the floor is not holding; with the quantile rule a low level "
                        "does not threaten the balance (P35)")
    g.add_argument("--z-router-window", type=int, default=50)
    g = ap.add_argument_group("checkpoints and time")
    g.add_argument("--save-dir", default="", help="empty: never save")
    g.add_argument("--save-every-hours", type=float, default=0)
    g.add_argument("--save-at", type=int, nargs="*", default=[], help="also save before these steps")
    g.add_argument("--save-final", action="store_true")
    g.add_argument("--keep", type=int, default=2, help="periodic checkpoints kept (pre-decay and final stay)")
    g.add_argument("--resume", default="", help="a checkpoint directory, or 'latest' in --save-dir")
    g.add_argument("--max-hours", type=float, default=0, help="save and stop before this many hours (0: no limit)")
    g.add_argument("--pause-at-step", type=int, default=-1, help="save and stop before this step, like the time limit")
    g.add_argument("--eval-only", action="store_true",
                   help="with --resume: evaluate the checkpoint once (validation and the router per layer) and stop")
    a("--log-every", type=int, default=10, help="print every N steps (every step goes to --out)")
    a("--tag", default="run")
    a("--out", default=str(ROOT / "results" / "train.jsonl"))
    args = ap.parse_args(argv)
    if bool(args.shards) == bool(args.train or args.val):
        ap.error("give either --shards or both --train and --val")
    if not args.shards and not (args.train and args.val):
        ap.error("--train and --val go together")
    if args.eval_only and not args.resume:
        ap.error("--eval-only evaluates a checkpoint: give --resume")
    if not (args.qk_gain_cap >= 0 and math.isfinite(args.qk_gain_cap)):
        ap.error("--qk-gain-cap is G, a finite number of at least 0 (0: off)")
    return args


def lr_factor(step: int, warmup: int, steps: int, decay: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    start = steps - decay
    if decay and step >= start:
        return 1.0 - math.sqrt((step - start) / decay)
    return 1.0


QK_NORM_WEIGHTS = (".self_attn.q_norm.weight", ".self_attn.k_norm.weight")


def qk_norm_weights(model, cfg) -> list:
    """P44: the (q_norm, k_norm) weights of every layer, in layer order. They are found twice, by name among the
    model's parameters and through each layer's attention module, and both must give the same 2 per layer: a
    renamed module stops the run here instead of leaving the cap on nothing or on another RMSNorm. Each one is
    the FP32 parameter the optimizer steps (with FSDP2, its sharded DTensor), with head_dim weights."""
    named = [p for n, p in model.named_parameters() if n.endswith(QK_NORM_WEIGHTS)]
    pairs = [(layer.self_attn.q_norm.weight, layer.self_attn.k_norm.weight) for layer in model.lm.model.layers]
    found = [w for pair in pairs for w in pair]
    want = 2 * cfg.num_hidden_layers
    if not (len(named) == len(found) == len({id(w) for w in found}) == want
            and {id(w) for w in named} == {id(w) for w in found}):
        raise RuntimeError(f"P44: {cfg.num_hidden_layers} layers have {want} q_norm and k_norm weights; found "
                           f"{len(named)} by name and {len(found)} through the layers")
    bad = [i for i, w in enumerate(found) if w.dtype != torch.float32 or tuple(w.shape) != (cfg.head_dim,)]
    if bad:
        raise RuntimeError(f"P44: the q_norm and k_norm weights are FP32 with {cfg.head_dim} values; not "
                           f"{', '.join(QK_NORM_WEIGHTS[i % 2][1:] + f' of layer {i // 2}' for i in bad)}")
    return pairs


@torch.no_grad()
def cap_qk_norm_weights(pairs, cap: float) -> None:
    """P44: clamp every q_norm and k_norm weight to [−cap, cap], in place. With FSDP2 it works on this process's
    shard: the local FP32 tensor the optimizer has just stepped, which the next all-gather reads. Elementwise,
    so nothing is gathered or reduced, and a weight within the range keeps every bit."""
    for pair in pairs:
        for w in pair:
            (w.to_local() if hasattr(w, "to_local") else w).clamp_(-cap, cap)


def qk_tight_gain(wq, wk, rope: bool) -> float:
    """P44: one layer's tight gain, the largest product of a q_norm weight and a k_norm weight that meet in a
    logit, so that √head_dim × it bounds the layer's attention logits. Without RoPE, channel i of q only meets
    channel i of k. With it, rotate_half turns channel i with i + head_dim/2, so either channel of q's pair meets
    either channel of k's."""
    q, k = wq.detach().double().abs(), wk.detach().double().abs()
    if rope:
        h = q.shape[-1] // 2
        q, k = torch.maximum(q[:h], q[h:]), torch.maximum(k[:h], k[h:])
    return float((q * k).max())


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=5).stdout.strip() or None
    except Exception:  # noqa: BLE001 - the code may come as a Kaggle dataset, without .git
        return None


_KAGGLE_OWNER = re.compile(r"(/kaggle/input/(?:notebooks|datasets|models)/)[^/\"\s]+")


def public(text: str) -> str:
    """Kaggle mounts another account's notebook output under its username (/kaggle/input/notebooks/<user>/...):
    logs and checkpoints keep the path without it."""
    return _KAGGLE_OWNER.sub(r"\1<usuario>", text)


class Log:
    def __init__(self, path, enabled: bool, tag: str):
        self.enabled, self.tag, self.f = enabled, tag, None
        if enabled:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.f = open(path, "a")

    def row(self, kind, **kw):
        if self.f:
            self.f.write(public(json.dumps({"type": kind, "tag": self.tag, "time": round(time.time(), 1), **kw})) + "\n")
            self.f.flush()

    def say(self, msg):
        if self.enabled:
            print(public(msg), flush=True)


class Alarms:
    """The design's alarm table (5.4). Loss spikes are handled in the loop; the rest are logged once."""

    def __init__(self, log: Log):
        self.log = log
        self.count = 0
        self.inf = deque(maxlen=1000)
        self.imbalanced = self.weak = 0
        self.last = {}

    def _fire(self, step, kind, every, **kw):
        if step - self.last.get(kind, -10**9) < every:
            return
        self.last[kind] = step
        self.count += 1
        self.log.row("alarm", step=step, alarm=kind, **kw)
        self.log.say(f"[alarm] step {step}: {kind} {kw}")

    def check(self, step, found_inf, scale, bal, tps, peak_reserved):
        self.inf.append(bool(found_inf))
        if sum(self.inf) > 10:
            self._fire(step, "non_finite_gradients", 1000, last_1000=sum(self.inf))
        if scale < 1:
            self._fire(step, "loss_scale_below_1", 1000, scale=scale)
        self.imbalanced = self.imbalanced + 1 if bal["load_max_over_mean"] > 3 else 0
        if self.imbalanced >= 500:
            self._fire(step, "expert_load_max_over_mean_above_3_for_500_steps", 500)
        self.weak = self.weak + 1 if bal["load_min_over_mean"] < 0.1 else 0
        if self.weak >= 1000:
            self._fire(step, "expert_below_10pct_of_mean_for_1000_steps", 1000)
        if not bal.get("bias_ranks_equal", True):          # each GPU updates its own copy of the bias (P35)
            self._fire(step, "expert_bias_differs_between_gpus", 1000)
        if tps is not None and tps < 2500:
            self._fire(step, "tokens_per_s_below_2500", 200, tokens_per_s=round(tps))
        if peak_reserved > 13.5:
            self._fire(step, "peak_reserved_above_13.5_GiB_G0", 10**9, peak_reserved_GiB=peak_reserved)
        if peak_reserved > 14.3:
            self._fire(step, "peak_reserved_above_14.3_GiB", 10**9, peak_reserved_GiB=peak_reserved)


def main(argv=None):
    args = parse(argv)
    t_proc = time.time()
    use_cuda = torch.cuda.is_available()
    # cpu:gloo next to cuda:nccl so Muon's momentum can live on a CPU mesh
    dist.init_process_group("cpu:gloo,cuda:nccl" if use_cuda else "gloo", timeout=timedelta(minutes=20))
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    log = Log(args.out, rank == 0, args.tag)
    try:
        code = Trainer(args, log, rank, world, device, use_cuda, t_proc).run()
    except Exception:
        err = traceback.format_exc()
        print(public(f"[rank {rank}] {err}"), flush=True)
        log.row("end", status="error", error=err[-3000:])
        os._exit(1)        # without destroy_process_group: the other rank may be inside a collective; torchrun ends it
    dist.destroy_process_group()
    sys.exit(code)


class Trainer:
    def __init__(self, args, log, rank, world, device, use_cuda, t_proc):
        self.args, self.log, self.rank, self.world = args, log, rank, world
        self.device, self.use_cuda, self.t_proc = device, use_cuda, t_proc

    # ------------------------------------------------------------------ setup
    def build(self):
        a, device = self.args, self.device
        from torch.distributed.device_mesh import init_device_mesh
        try:
            from torch.distributed.fsdp import MixedPrecisionPolicy
        except ImportError:  # torch < 2.6
            from torch.distributed._composable.fsdp import MixedPrecisionPolicy

        cfg = self.cfg = load_config(a.config)
        cfg._experts_implementation = a.moe_impl
        self.tok = load_tokenizer(a.tokenizer)
        if self.tok.get_vocab_size() > cfg.vocab_size:
            raise ValueError(f"tokenizer has {self.tok.get_vocab_size()} tokens, the model {cfg.vocab_size}")
        self.eos = a.eos_id if a.eos_id >= 0 else eos_id_of(self.tok, cfg.eos_token_id)
        self.prompts, self.prompt_ids = [], []
        if a.samples:                                   # both ranks read the same file: they agree on the outcome
            try:
                self.prompts = [str(p) for p in json.loads(Path(a.samples).read_text(encoding="utf-8"))["prompts"]]
                # each prompt starts a document, as after the EOS that ends the one before
                self.prompt_ids = [[self.eos] + self.tok.encode(p, add_special_tokens=False).ids for p in self.prompts]
            except Exception as e:  # noqa: BLE001 - a bad prompt file costs the samples, never the run
                self.prompts, self.prompt_ids = [], []
                self.log.say(f"[sample] no samples: {a.samples} could not be read ({type(e).__name__}: {e})")

        mesh = init_device_mesh(device.type, (self.world,))
        cpu_mesh = init_device_mesh("cpu", (self.world,)) if (self.use_cuda and a.momentum_device == "cpu") else None
        self.fp32_residual = a.residual == "fp32"
        half = torch.float16 if self.use_cuda else torch.float32
        reduce = torch.float16 if (self.use_cuda and a.reduce == "fp16") else torch.float32
        mp = MixedPrecisionPolicy(param_dtype=half, reduce_dtype=reduce, cast_forward_inputs=not self.fp32_residual)
        torch.manual_seed(a.seed)
        with torch.device(device):          # built straight on each GPU, then sharded
            self.model = LudwigAfmoe(cfg, fp32_residual=self.fp32_residual)
        self.model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        shard_model(self.model, mesh, mp, prefetch=not a.no_prefetch)
        if self.use_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        self.counts = count_params(self.model)
        # lr_mult and the schedule scale both LRs alike, so this keeps Muon's decay at adamw_lr(t) x wd
        self.muon_wd = a.weight_decay * a.adamw_lr / a.lr if a.muon_wd_lr == "adamw" else a.weight_decay
        self.muon, self.adamw = build_optimizers(
            self.model, lr=a.lr, weight_decay=a.weight_decay, n_heads=cfg.num_attention_heads, head_dim=cfg.head_dim,
            fused_qgate=False, adamw_lr=a.adamw_lr, momentum_device="cpu" if a.momentum_device == "cpu" else None,
            cpu_mesh=cpu_mesh, muon_weight_decay=self.muon_wd)
        self.opts = [self.muon, self.adamw]
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        # P44: the weights the cap clamps, checked at every start with the cap on or off: AdamW steps them all
        self.qk_pairs = qk_norm_weights(self.model, cfg)
        stepped = {id(p) for group in self.adamw.param_groups for p in group["params"]}
        if not all(id(w) in stepped for pair in self.qk_pairs for w in pair):
            raise RuntimeError("P44: AdamW does not step every q_norm and k_norm weight")
        self.qk_cap = math.sqrt(a.qk_gain_cap) if a.qk_gain_cap > 0 else math.inf
        self.scaler = DynamicLossScaler(init_scale=2.0 ** 15 if self.use_cuda else 1.0)
        self.balancer = ExpertBalancer(self.model, rule=a.balance, lam=a.lam, gamma=a.gamma, damp=a.balance_damp,
                                       sample=a.balance_sample, offsets=a.router_offsets,
                                       offsets_rate=a.router_offsets_rate)
        self.weights = LossWeights(output_z=a.output_z, seq_aux=a.seq_aux, router_z=a.router_z,
                                   router_floor=a.router_floor, router_floor_lse=a.router_floor_lse,
                                   router_ceiling=a.router_ceiling, router_ceiling_lse=a.router_ceiling_lse)
        self.amp_dtype = torch.float16 if self.use_cuda else torch.bfloat16   # bf16 only exercises the CPU path

        if a.shards:
            self.stream = TokenStream(a.shards, a.shard_roots)
            man = self.stream.manifest
            sha1 = hashlib.sha1(Path(a.tokenizer).read_bytes()).hexdigest()
            if sha1 != man["tokenizer_sha1"]:
                raise ValueError(f"--tokenizer is {sha1[:12]}; the shards were built with {man['tokenizer_sha1'][:12]}")
            if self.eos != 0:
                raise ValueError(f"the shards end each document with id 0; this tokenizer's EOS is {self.eos}")
            self.mask_meta = a.meta == "mask" and man["meta"]["enabled"]
            domains = man["eval_domains"]
            if a.eval_domains:
                domains = {d: domains[d] for d in a.eval_domains}
            self.val_sets = val_sets(a.shards, self.tok, a.seq, a.eval_windows, self.rank, self.world,
                                     a.shard_roots, domains)
            self.train_files, self.val_files = [], []
        else:
            self.stream, self.mask_meta = None, False
            self.train_files, self.val_files = expand(a.train), expand(a.val)
            if set(self.train_files) & set(self.val_files):
                raise ValueError("a validation file is also a training file")
            self.val_sets = {"val": val_windows(self.val_files, self.tok, a.seq, a.eval_windows, self.rank,
                                                self.world, self.eos, a.rows_per_slice, a.text_column)}

    def make_reader(self, state):
        a = self.args
        if self.stream is not None:
            return ShardReader(self.stream, a.seq, a.micro, self.rank, self.world, state=state, meta=a.meta)
        return PackedReader(**self.reader_args(), state=state)

    def peek(self, state):
        """The batch a reader restarted from ``state`` gives first."""
        if self.stream is not None:
            return self.reader.peek(state)
        return peek_batch(**self.reader_args(), state=state)

    def reader_args(self):
        a = self.args
        return dict(files=self.train_files, tok=self.tok, seq=a.seq, micro=a.micro, rank=self.rank, world=self.world,
                    seed=a.data_seed, eos_id=self.eos, rows_per_slice=a.rows_per_slice, column=a.text_column)

    def tokens_per_step(self, tokens_seen):
        a = self.args
        tps = a.tokens_per_step_after if (a.ramp_tokens and tokens_seen >= a.ramp_tokens) else a.tokens_per_step
        per_micro = self.world * a.micro * a.seq
        if tps % per_micro:
            raise ValueError(f"--tokens-per-step {tps} is not a multiple of GPUs × micro × seq = {per_micro}")
        return tps, tps // per_micro

    # ------------------------------------------------------------------ one step
    def micro_step(self, ids, ga):
        mask = loss_mask(ids) if self.mask_meta else None
        with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.fp32_residual):
            loss, mets = self.model(ids, self.weights, ce_chunk=self.args.ce_chunk, loss_mask=mask)
        (loss * (self.scaler.scale / ga)).backward()
        self.balancer.accumulate(mets["chosen"], mets["router_logits"], mets["router_xsum"])
        self.health += torch.stack([mets["router_margin"], mets["bias_decides"]])
        return torch.stack([mets["ce"], mets["z_out"], mets["seq_aux"], mets["z_router"], mets["router_entropy"],
                            mets["router_floor"], mets["router_ceiling"]])

    def lam_at(self, step):
        a = self.args
        if a.balance == "quantile":                       # no step size: logged as 0, and λ over the gap with it
            return 0.0
        return a.lam_final if (a.lam_final is not None and step >= a.lam_steps) else a.lam

    def router_health(self):
        """The step's router health: the MoE layer with the smallest score gap, and the one where the bias
        decides most often (P29). λ over that gap is the balancing loop's gain: above ~5, unstable."""
        mg, dc = self.health[0], self.health[1]
        if not mg.numel():                                # no MoE layer
            return {}
        im, idc = int(mg.argmin()), int(dc.argmax())
        lam = self.balancer.lam
        return {"lam": lam, "margin_min": round(float(mg[im]), 6), "margin_min_layer": im,
                "lam_over_margin": round(lam / max(float(mg[im]), 1e-12), 2),
                "bias_decides_max": round(float(dc[idc]), 4), "bias_decides_max_layer": idc}

    def zero_grad(self):
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)

    def opt_step(self, mult, step):
        a = self.args
        found_inf = self.scaler.unscale_and_check(self.params)
        gnorm = None
        if not found_inf:
            gn = torch.nn.utils.clip_grad_norm_(self.params, a.clip)
            gnorm = float(gn.full_tensor() if hasattr(gn, "full_tensor") else gn)
            for opt, base in ((self.muon, a.lr), (self.adamw, a.adamw_lr)):
                for group in opt.param_groups:
                    group["lr"] = base * mult
            self.muon.step()
            self.adamw.step()
            if a.qk_gain_cap > 0:              # P44: only after a step that ran; an overflow or a spike never gets here
                cap_qk_norm_weights(self.qk_pairs, self.qk_cap)
        self.scaler.update(found_inf)
        self.zero_grad()
        reset = step == a.bias_reset_step
        self.balancer.equalise_offsets(full=reset)         # P35: after the optimizers moved the router's rows
        return gnorm, found_inf, self.balancer.step(reset=reset)

    # ------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def evaluate(self, step, tokens, **extra):
        a = self.args
        t = time.time()
        self.model.eval()
        names = list(self.val_sets)
        per = torch.zeros(len(names), 3, dtype=torch.float64, device=self.device)      # nats, tokens, bytes
        ent = torch.zeros((), dtype=torch.float64, device=self.device)
        n_moe, n_exp = len(self.balancer.blocks), self.cfg.num_experts
        health = torch.zeros(4, n_moe, dtype=torch.float64, device=self.device)        # margin, bias decides, z, lse
        load = torch.zeros(n_moe, n_exp, dtype=torch.float64, device=self.device)      # tokens per expert
        # P35, per MoE layer: each expert's sums of logit, logit², score and score² over the tokens; and the
        # router's input: its sum over the tokens, its summed squared norm, and the number of tokens
        d_model = self.cfg.hidden_size
        probe = torch.zeros(n_moe, 4, n_exp, dtype=torch.float64, device=self.device)
        xin = torch.zeros(n_moe, d_model + 2, dtype=torch.float64, device=self.device)
        n_mb = 0
        for j, name in enumerate(names):
            val_ids, val_bytes = self.val_sets[name]
            for i in range(0, val_ids.shape[0], a.micro):
                ids = val_ids[i:i + a.micro].to(self.device)
                with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.fp32_residual):
                    _, mets = self.model(ids, self.weights, ce_chunk=a.ce_chunk)
                n = ids.shape[0] * (ids.shape[1] - 1)
                per[j, 0] += mets["ce"].double() * n
                per[j, 1] += n
                ent += mets["router_entropy"].double()
                health += torch.stack([mets["router_margin"], mets["bias_decides"], mets["router_z_layers"],
                                       mets["router_lse_layers"]]).double()
                for li, c in enumerate(mets["chosen"]):
                    load[li] += torch.bincount(c.reshape(-1), minlength=n_exp).double()
                    lg = mets["router_logits"][li].double()
                    sc = torch.sigmoid(lg)
                    probe[li] += torch.stack([lg.sum(0), lg.pow(2).sum(0), sc.sum(0), sc.pow(2).sum(0)])
                    xin[li, :d_model] += mets["router_xsum"][li].double()
                    xin[li, d_model] += mets["router_xsq"][li].double()
                    xin[li, d_model + 1] += lg.shape[0]
                n_mb += 1
            per[j, 2] += val_bytes
        self.model.train()
        if hasattr(self.model, "reshard"):
            self.model.reshard()                       # the root stays unsharded after a forward without backward
        tot = torch.cat([per.reshape(-1), (ent / max(1, n_mb)).reshape(1), (health / max(1, n_mb)).reshape(-1),
                         load.reshape(-1)])
        dist.all_reduce(tot)
        dist.all_reduce(probe)
        dist.all_reduce(xin)
        k = per.numel()
        per, ent_all = tot[:k].reshape(len(names), 3), float(tot[k])
        health = tot[k + 1:k + 1 + 4 * n_moe].reshape(4, n_moe) / self.world
        load = tot[k + 1 + 4 * n_moe:].reshape(n_moe, n_exp)
        load = load / load.mean(1, keepdim=True).clamp_min(1.0)
        bias_range = [float(b.expert_bias.max() - b.expert_bias.min()) for b in self.balancer.blocks]
        # P35: a router logit is w_i · x. The part of x common to all tokens (its mean) gives expert i the same
        # extra on every token, its offset w_i · x_mean = its mean logit; the bias is there to cancel the
        # differences between the experts' offsets.
        n_in = xin[:, d_model + 1].clamp_min(1.0)
        common = (xin[:, :d_model] / n_in[:, None]).pow(2).sum(1) / (xin[:, d_model] / n_in).clamp_min(1e-30)
        offset = probe[:, 0] / n_in[:, None]                                          # (layers, experts)
        specific = (probe[:, 1] / n_in[:, None] - offset.pow(2)).clamp_min(0).sqrt()   # spread over the tokens
        s_mean = probe[:, 2] / n_in[:, None]
        s_sd = (probe[:, 3] / n_in[:, None] - s_mean.pow(2)).clamp_min(0).sqrt()
        if n_moe:
            bias = torch.stack([b.expert_bias.double() for b in self.balancer.blocks])
            b_c, s_c = bias - bias.mean(1, keepdim=True), s_mean - s_mean.mean(1, keepdim=True)
            corr = (b_c * s_c).sum(1) / (b_c.norm(dim=1) * s_c.norm(dim=1)).clamp_min(1e-30)
        else:
            corr = common
        lam = self.balancer.lam
        nats, n_tok, n_bytes = (float(x) for x in per.sum(0))
        ce = nats / n_tok
        qk = self.qk_norm_stats()
        row = {"step": step, "tokens": tokens, "val_ce": round(ce, 5), "val_bpb": round(nats / LN2 / n_bytes, 5),
               "val_tokens": int(n_tok), "val_bytes": int(n_bytes), "router_entropy": round(ent_all / self.world, 4),
               "qk_gain_max": round(self.qk_gain_max(), 3), **qk, "eval_s": round(time.time() - t, 1),
               **self.balancer.window_stats(),
               "router_margin": [round(float(x), 6) for x in health[0]],
               "bias_decides": [round(float(x), 4) for x in health[1]],
               "bias_range": [round(x, 5) for x in bias_range],
               "router_z": [round(float(x), 4) for x in health[2]],
               "router_lse": [round(float(x), 4) for x in health[3]],
               "router_common": [round(float(x), 4) for x in common],
               "router_offset_std": [round(float(x), 4) for x in offset.std(1)] if n_exp > 1 else [],
               "router_specific_std": [round(float(x), 4) for x in specific.mean(1)],
               "score_mean_min": [round(float(x), 4) for x in s_mean.min(1).values],
               "score_mean_max": [round(float(x), 4) for x in s_mean.max(1).values],
               "score_sd_min": [round(float(x), 4) for x in s_sd.min(1).values],
               "score_sd_max": [round(float(x), 4) for x in s_sd.max(1).values],
               "bias_score_corr": [round(float(x), 3) for x in corr],
               "val_load_max_over_mean": [round(float(x), 3) for x in load.max(1).values], "lam": lam, **extra}
        if names != ["val"]:
            row["val_bpb_by_domain"] = {n: round(float(per[j, 0] / LN2 / per[j, 2]), 5) for j, n in enumerate(names)}
        self.log.row("eval", **row)
        by = "".join(f"  {k} {v:.4f}" for k, v in row.get("val_bpb_by_domain", {}).items())
        self.log.say(f"[eval] step {step}: val bpb {row['val_bpb']:.4f}{by}  ce {ce:.4f}  router entropy "
                     f"{row['router_entropy']:.3f}  qk gain {row['qk_gain_max']:.2f}  dead experts "
                     f"{row['dead_experts_window']}  ({row['eval_s']:.0f} s)")
        tight = row["qk_gain_tight"]
        top = max(range(len(tight)), key=tight.__getitem__)
        at = sum(row["qk_q_at_cap"]) + sum(row["qk_k_at_cap"])
        self.log.say(f"[eval] qk: tight gain up to {tight[top]:.3f} in layer {top} (its logits within "
                     f"±{math.sqrt(self.cfg.head_dim) * tight[top]:.1f}); |w| up to {max(row['qk_q_max']):.4f} in q "
                     f"and {max(row['qk_k_max']):.4f} in k" +
                     (f"; cap ±{self.qk_cap:.4f} (P44): {at} weights at it, {row['qk_over_cap']} above"
                      if a.qk_gain_cap > 0 else ""))
        if n_moe:
            lse, zl, dec, busy = row["router_lse"], row["router_z"], row["bias_decides"], row["val_load_max_over_mean"]
            over = [bias_range[i] / max(row["router_margin"][i], 1e-12) for i in range(n_moe)]
            low = min(range(n_moe), key=lambda i: lse[i])
            self.log.say(f"[eval] router: level (lse) {min(lse):.2f} to {max(lse):.2f} by layer, lowest in MoE layer "
                         f"{low}; z {min(zl):.2f} to {max(zl):.2f}; the bias decides {min(dec):.0%} to {max(dec):.0%} "
                         f"of tokens; bias range up to {max(over):.0f}× the gap; busiest expert {max(busy):.2f}× the mean")
            com, ofs, spe = row["router_common"], row["router_offset_std"], row["router_specific_std"]
            cor = row["bias_score_corr"]
            self.log.say(f"[eval] router input: {min(com):.0%} to {max(com):.0%} of it is common to all tokens; the "
                         f"experts' offsets spread {min(ofs):.2f} to {max(ofs):.2f} logits, against {min(spe):.2f} to "
                         f"{max(spe):.2f} between tokens; bias and mean score correlate {min(cor):+.2f} to "
                         f"{max(cor):+.2f}")
            # P31's thresholds, from the probe of the first trunk: healthy layers reached 66%, 17× and 1.85×,
            # the broken ones started at 92%, 22× and 4.49×. A layer near them is worth a look before the stop.
            # P43 adds two: a level within WATCH_BELOW_CEILING of the ceiling, before it acts; and the tail of the
            # tokens, the level plus 3 spreads over the tokens (sqrt(z - lse²)): the ceiling sees the mean, which a
            # tail far above it would barely move.
            spread = [max(0.0, zl[i] - lse[i] ** 2) ** 0.5 for i in range(n_moe)]
            tail = [lse[i] + 3 * spread[i] for i in range(n_moe)]
            near = a.router_ceiling_lse - WATCH_BELOW_CEILING if a.router_ceiling > 0 else float("inf")
            watch = [i for i in range(n_moe) if dec[i] > WATCH_DECIDES or over[i] > WATCH_RANGE_OVER_GAP
                     or busy[i] > WATCH_BUSIEST or lse[i] > near or tail[i] > WATCH_TAIL_LSE] \
                if step >= a.balance_min_step else []
            for i in watch:
                self.log.say(f"[eval] watch: MoE layer {i}: the bias decides {dec[i]:.0%} of tokens (> "
                             f"{WATCH_DECIDES:.0%}?), bias range {over[i]:.0f}× the gap (> {WATCH_RANGE_OVER_GAP:.0f}?), "
                             f"busiest expert {busy[i]:.2f}× the mean (> {WATCH_BUSIEST}?), level {lse[i]:.2f} (> "
                             f"{near:.1f}?), level + 3 spreads over the tokens {tail[i]:.2f} (> {WATCH_TAIL_LSE:.0f}?)")
            if watch:
                self.log.row("alarm", step=step, alarm="router_layer_watch", layers=watch,
                             bias_decides=[dec[i] for i in watch], range_over_gap=[round(over[i], 1) for i in watch],
                             busiest=[busy[i] for i in watch], lse=[lse[i] for i in watch],
                             lse_spread=[round(spread[i], 3) for i in watch])
        self.sample(step, tokens)
        return row

    def sample(self, step, tokens):
        """P38: the model, as it is at this step, continues each prompt of --samples greedily, and rank 0 logs
        and prints what it wrote. P39: with --sample-temperature above 0, it then continues them again, drawing
        each token at random from llama.cpp's default chain.

        Both ranks run the same forwards, because FSDP2 gathers every layer's weights for both; each continues
        its share of the prompts, and a rank with fewer adds an empty one. Every row is padded on the right, which
        a causal model never reads, and grows by one token per forward. Nothing the run carries moves: no
        gradient, optimizer, balancer or loss scale, and no random generator but each prompt's own."""
        a, n = self.args, len(self.prompt_ids)
        if not a.samples or a.sample_tokens <= 0:
            return
        both = torch.tensor([n, -n], device=self.device)     # every rank read the same prompts, or none runs
        dist.all_reduce(both, op=dist.ReduceOp.MIN)
        if int(both[0]) != n or int(both[1]) != -n:
            self.log.say(f"[sample] step {step}: no samples, the processes read different prompt files")
            return
        if not n:
            return
        per = -(-n // self.world)
        mine = list(range(self.rank, n, self.world))           # the prompts this rank continues, by index
        mine += list(range(n + self.rank * per, n + self.rank * per + per - len(mine)))   # empty rows past them
        passes = []
        self.model.eval()
        for temperature in [0.0] + ([a.sample_temperature] if a.sample_temperature > 0 else []):
            t = time.time()
            buf = self.continue_rows(mine, temperature)
            passes.append((temperature, buf, time.time() - t))
        self.model.train()
        if hasattr(self.model, "reshard"):
            self.model.reshard()
        gathered = []
        for temperature, buf, secs in passes:
            every = [torch.empty_like(buf) for _ in range(self.world)]
            dist.all_gather(every, buf)
            gathered.append((temperature, every, secs))
        if self.rank != 0:
            return
        try:                                            # only rank 0 is left: nothing here can stop the run
            def line(s):                                # one line per sample in the notebook's log
                return s.replace("\r", "").replace("\n", "⏎")

            for temperature, every, secs in gathered:
                out = []
                for j, (prompt, ids) in enumerate(zip(self.prompts, self.prompt_ids)):
                    new = every[j % self.world][j // self.world, len(ids):len(ids) + a.sample_tokens].tolist()
                    ended = self.eos in new
                    if ended:
                        new = new[:new.index(self.eos)]
                    out.append({"prompt": prompt, "text": self.tok.decode(new, skip_special_tokens=False),
                                "ended": ended, "rep4": rep4(new)})
                mean = round(sum(s["rep4"] for s in out) / len(out), 3)
                if temperature > 0:
                    how = {"decoding": "sampled", "temperature": temperature, "top_k": a.sample_top_k,
                           "top_p": a.sample_top_p, "min_p": a.sample_min_p, "seed": a.sample_seed}
                    tag, said = "[sampled]", (f"temperature {temperature:g}, top-k {a.sample_top_k}, top-p "
                                              f"{a.sample_top_p:g}, min-p {a.sample_min_p:g}, seed {a.sample_seed}")
                else:
                    how, tag, said = {"decoding": "greedy"}, "[sample]", "greedy"
                self.log.row("samples", step=step, tokens=tokens, new_tokens=a.sample_tokens, **how,
                             seconds=round(secs, 1), rep4_mean=mean, samples=out)
                self.log.say(f"{tag} step {step}: each prompt continued for {a.sample_tokens} tokens, {said} "
                             f"({secs:.0f} s), rep4 {mean:.2f}")
                for s in out:
                    end = " ⟨EOS⟩" if s["ended"] else ""
                    self.log.say(f"{tag} {line(s['prompt'])} ▸ {line(s['text'])}{end}")
        except Exception as e:  # noqa: BLE001
            self.log.say(f"[sample] step {step}: the samples could not be written "
                         f"({type(e).__name__}: {ascii(str(e))[:300]})")

    def continue_rows(self, mine, temperature):
        """One pass of the samples over this rank's rows (``mine``: prompt indices; past the file's prompts, an
        empty row), each padded on the right and grown by --sample-tokens forwards. With temperature 0 each new
        token is the most likely one; above 0 it is drawn, on the CPU in FP32, from the tokens llama.cpp's default
        chain leaves (P39), with the prompt's own generator, seeded anew at each evaluation."""
        a, n = self.args, len(self.prompt_ids)
        ids = [self.prompt_ids[j] if j < n else [self.eos] for j in mine]
        width = max(len(p) for p in self.prompt_ids)          # the same shapes on every rank
        buf = torch.full((len(mine), width + a.sample_tokens), self.eos, dtype=torch.long, device=self.device)
        for i, p in enumerate(ids):
            buf[i, :len(p)] = torch.tensor(p, dtype=torch.long)
        pos = torch.tensor([len(p) for p in ids], dtype=torch.long, device=self.device)
        rows = torch.arange(len(mine), device=self.device)
        gens = [torch.Generator().manual_seed(a.sample_seed * 1000 + j) for j in mine] if temperature > 0 else []
        with torch.no_grad():
            for i in range(a.sample_tokens):
                with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.fp32_residual):
                    logits = self.model(buf[:, :width + i], next_at=pos - 1)
                if temperature > 0:
                    cpu, nxt = logits.float().cpu(), []
                    for r, g in enumerate(gens):
                        vals, idx = sample_candidates(cpu[r], a.sample_top_k, a.sample_top_p, a.sample_min_p)
                        nxt.append(int(idx[torch.multinomial(torch.softmax(vals / temperature, -1), 1, generator=g)]))
                    buf[rows, pos] = torch.tensor(nxt, dtype=torch.long, device=self.device)
                else:
                    buf[rows, pos] = logits.argmax(-1)
                pos += 1
        return buf

    def peak_memory(self):
        """(allocated, reserved) GiB: the largest since the start on any GPU (G0 counts reserved)."""
        if not self.use_cuda:
            return (0.0, 0.0)
        pk = torch.tensor([torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30],
                          device=self.device)
        dist.all_reduce(pk, op=dist.ReduceOp.MAX)
        return (round(float(pk[0]), 2), round(float(pk[1]), 2))

    def qk_gain_max(self):
        """Largest |q_norm.w| × |k_norm.w| over the layers: with QK-norm it bounds the attention logits."""
        best = 0.0
        for layer in self.model.lm.model.layers:
            q, k = layer.self_attn.q_norm.weight, layer.self_attn.k_norm.weight
            q = q.full_tensor() if hasattr(q, "full_tensor") else q
            k = k.full_tensor() if hasattr(k, "full_tensor") else k
            best = max(best, float(q.abs().max() * k.abs().max()))
        return best

    @torch.no_grad()
    def qk_norm_stats(self):
        """P44, per layer: the largest and the mean |w| of q_norm and of k_norm; the tight gain (qk_tight_gain),
        with RoPE where the layer's attention applies it, read from the same flag its forward reads; and how many
        weights of each sit at the cap, as clamp_ rounds it to FP32. qk_over_cap counts the weights above it in
        all the layers: none after a step that ran with the cap on."""
        cap = torch.tensor(self.qk_cap, dtype=torch.float32)
        out = {k: [] for k in ("qk_q_max", "qk_k_max", "qk_q_mean", "qk_k_mean", "qk_gain_tight", "qk_q_at_cap",
                               "qk_k_at_cap")}
        over = 0
        for (wq, wk), layer in zip(self.qk_pairs, self.model.lm.model.layers):
            q = (wq.full_tensor() if hasattr(wq, "full_tensor") else wq).detach().abs().cpu()
            k = (wk.full_tensor() if hasattr(wk, "full_tensor") else wk).detach().abs().cpu()
            for name, x in (("q", q), ("k", k)):
                out[f"qk_{name}_max"].append(round(float(x.max()), 6))
                out[f"qk_{name}_mean"].append(round(float(x.double().mean()), 6))
                out[f"qk_{name}_at_cap"].append(int((x == cap).sum()))
                over += int((x > cap).sum())
            # AfmoeAttention applies RoPE only where is_local_attention (layer_types "sliding_attention")
            out["qk_gain_tight"].append(round(qk_tight_gain(q, k, layer.self_attn.is_local_attention), 6))
        return {**out, "qk_over_cap": over}

    # ------------------------------------------------------------------ checkpoints
    def save(self, step, tokens, reason, hist):
        a = self.args
        t = time.time()
        path = Path(a.save_dir) / f"step_{step:06d}"
        try:
            rstate, nxt = self.reader.state_dict(), []
            if not ckpt.all_ok(ckpt.local_step(lambda: nxt.append(self.peek(rstate)))):
                raise RuntimeError("could not read the batch that follows the checkpoint on every rank")
            meta = {"step": step, "tokens": tokens, "reason": reason, "tag": a.tag, "world": self.world,
                    "micro": a.micro, "seq": a.seq, "tokens_per_step": a.tokens_per_step, "lr_mult": a.lr_mult,
                    "loss_history": list(hist), "train_hours": self.hours_before + (time.time() - self.t_loop) / 3600,
                    "args": json.loads(public(json.dumps(vars(a)))), "code": self.code, "saved_at": time.time()}
            ckpt.save(path, self.model, self.opts, self.scaler, self.balancer, self.rank,
                      {"reader": rstate, "next_batch_sha": batch_hash(nxt[0])}, meta)
            if self.rank == 0:
                ckpt.rotate(a.save_dir, a.keep, self.protected)
            dt = time.time() - t
            size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**30 if self.rank == 0 else 0
            self.log.row("save", step=step, tokens=tokens, reason=reason, path=str(path), seconds=round(dt, 1),
                         GiB=round(size, 2))
            self.log.say(f"[save] step {step} ({reason}) -> {path}  {size:.2f} GiB in {dt:.0f} s")
            self.last_save = time.time()
            self.save_s = max(self.save_s, dt)
            return path
        except Exception:  # a failed save must not end a run that is otherwise fine
            err = traceback.format_exc()
            print(public(f"[rank {self.rank}] checkpoint failed:\n{err}"), flush=True)
            self.log.row("alarm", step=step, alarm="checkpoint_failed", error=err[-2000:])
            return None

    def resume(self):
        a = self.args
        path = ckpt.resolve(a.resume, a.save_dir)
        t = time.time()
        meta, extra, exact = ckpt.load(path, self.model, self.opts, self.scaler, self.balancer, self.rank)
        if meta["world"] != self.world:
            raise ValueError(f"checkpoint written by {meta['world']} GPUs, this run has {self.world}")
        ok = torch.tensor(float(exact), device=self.device)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        self.expected_sha = extra["next_batch_sha"] if meta.get("micro") == a.micro else None
        # both sides without the Kaggle username: the same dataset attached from another account is not a change
        # (and a checkpoint written before the paths were redacted compares the same way)
        then, now = (json.loads(public(json.dumps(d))) for d in (meta["args"], vars(a)))
        info = {"path": str(path), "step": meta["step"], "tokens": meta["tokens"], "from_tag": meta.get("tag"),
                "reason": meta.get("reason"), "state_exact": bool(ok.item()), "seconds": round(time.time() - t, 1),
                "changed_args": {k: [then[k], v] for k, v in now.items() if k in then and then[k] != v
                                 and k not in ("resume", "out", "tag", "max_hours", "save_dir")},
                # P43: arguments the checkpoint's code did not have, with their value in this run
                "new_args": {k: v for k, v in now.items() if k not in then}}
        self.log.row("resume", **info)
        self.log.say(f"[resume] {path} at step {meta['step']}: state bit-exact = {info['state_exact']} "
                     f"({info['seconds']:.0f} s)")
        return meta, extra["reader"]

    # ------------------------------------------------------------------ the loop
    def run(self) -> int:
        a = self.args
        self.build()
        self.code = {"version": ludwig_lm.__version__, "commit": git_commit()}
        self.protected = set()
        if a.decay_steps:
            self.protected.add(f"step_{a.steps - a.decay_steps:06d}")
        start, tokens, hist, self.hours_before, reader_state = 0, 0, deque(maxlen=a.spike_window), 0.0, None
        self.expected_sha, resumed = None, False
        if a.resume:
            meta, reader_state = self.resume()
            start, tokens, resumed = meta["step"], meta["tokens"], True
            hist.extend(meta.get("loss_history", []))
            self.hours_before = meta.get("train_hours", 0.0)
        self.reader = self.make_reader(reader_state)
        self.balancer.lam = self.lam_at(start)
        tps_now, ga = self.tokens_per_step(tokens)
        flops_tok = flops_per_token(self.cfg, self.counts["active"], a.seq)
        gpu = torch.cuda.get_device_name(0) if self.use_cuda else "cpu"
        if self.stream is not None:
            man = self.stream.manifest
            data = {"build_id": man["build_id"], "recipe": man["recipe"], "shards": len(man["shards"]),
                    "tokens_available": self.stream.total, "start_token": self.reader.offset, "meta": a.meta,
                    "eval_domains": {k: v for k, v in man["eval_domains"].items() if k in self.val_sets}}
        else:
            data = {"train_files": [Path(f).name for f in self.train_files],
                    "val_files": [Path(f).name for f in self.val_files], "train_slices": self.reader.src.n_slices}
        self.log.row("config", args=vars(a), world=self.world, gpu=gpu, torch=torch.__version__, code=self.code,
                     params_total=self.counts["total"], params_active=self.counts["active"], vocab=self.tok.get_vocab_size(),
                     eos_id=self.eos, grad_accum=ga, muon_weight_decay=self.muon_wd, **data,
                     val_tokens_per_rank={k: int(v[0].numel()) for k, v in self.val_sets.items()},
                     start_step=start, resumed=resumed)
        self.log.say(f"[model] AFMoE {self.counts['total']/1e9:.3f}B total, {self.counts['active']/1e9:.3f}B active | "
                     f"moe={a.moe_impl} residual={a.residual} reduce={a.reduce} momentum={a.momentum_device} | "
                     f"{self.world} × {gpu}")
        if self.stream is not None:
            what = (f"build {data['build_id']}: {data['shards']} shards, {self.stream.total / 1e9:.2f}B tokens "
                    f"(from token {self.reader.offset:,}), meta={a.meta}, val {', '.join(self.val_sets)}")
        else:
            what = (f"{len(self.train_files)} train files ({self.reader.src.n_slices} slices), "
                    f"{len(self.val_files)} val files")
        self.log.say(f"[data] {what} | vocab {self.tok.get_vocab_size()} | eos {self.eos} | "
                     f"{tps_now} tokens per step = {self.world} GPUs × {a.micro} × {a.seq} × {ga} micro-steps")

        self.t_loop = self.last_save = time.time()
        if a.eval_only:
            row = self.evaluate(start, tokens, after_resume=True, eval_only=True)
            self.reader.close()
            self.log.row("end", status="evaluated", steps_done=start, steps_this_session=0, tokens=tokens,
                         val_bpb_last=row["val_bpb"])
            self.log.say(f"[end] evaluated: step {start}, val bpb {row['val_bpb']}")
            return 0
        self.save_s = 60.0 if self.use_cuda else 1.0      # updated by the first save
        alarms = Alarms(self.log)
        spikes, spikes_total = deque(), 0
        broken = deque(maxlen=max(1, a.balance_window))   # steps with the busiest expert above --balance-stop
        steep = deque(maxlen=50)                          # steps with λ above 5× the smallest score gap
        zlow = deque(maxlen=max(1, a.z_router_window))    # steps with the router's mean level below --z-router-alarm
        times = deque(maxlen=20)                           # recent step times
        hour = deque()                                     # (time, tokens) over the last hour
        decay_start = a.steps - a.decay_steps if a.decay_steps else None
        last_eval, status = None, "done"
        evals = {}
        step_tps = []
        peak = (0.0, 0.0)
        step = start
        for step in range(start, a.steps):
            first = step == start
            # ---- time limit, checkpoints and evaluation happen before step `step` runs. Nothing is saved
            # before this process has taken a step: the state is the initialisation or the checkpoint it loaded
            # (and a save before any optimizer step would store the zero step that creates the optimizer state).
            can_save = bool(a.save_dir) and not first
            est = (np.mean(times) if times else 0.0) + self.save_s + 30.0
            if (a.max_hours and (time.time() - self.t_proc + est) / 3600 > a.max_hours) or step == a.pause_at_step:
                if can_save:
                    self.save(step, tokens, "time" if step != a.pause_at_step else "pause", hist)
                status = "paused"
                break
            if self.stream is not None and self.reader.tokens_left() < self.tokens_per_step(tokens)[0]:
                if can_save:                              # the next shards are not attached: stop in order
                    self.save(step, tokens, "out_of_data", hist)
                self.log.row("alarm", step=step, alarm="out_of_data", tokens_left=self.reader.tokens_left())
                self.log.say(f"[alarm] step {step}: the attached shards end here; attach the next ones")
                status = "out_of_data"
                break
            if can_save:
                if step == decay_start:
                    self.save(step, tokens, "pre_decay", hist)
                elif step in a.save_at:
                    self.save(step, tokens, "requested", hist)
                elif a.save_every_hours and time.time() - self.last_save > a.save_every_hours * 3600:
                    self.save(step, tokens, "periodic", hist)
            if (first or step == decay_start or (a.eval_every and step % a.eval_every == 0)) and last_eval != step:
                evals[step] = self.evaluate(step, tokens, after_resume=first and resumed,
                                            pre_decay=step == decay_start)
                last_eval = step

            # ---- the step
            tps_now, ga = self.tokens_per_step(tokens)
            mult = lr_factor(step, a.warmup, a.steps, a.decay_steps) * a.lr_mult
            t0 = time.time()
            acc = torch.zeros(7, device=self.device)
            self.health = torch.zeros(2, len(self.balancer.blocks), device=self.device)
            self.balancer.lam = self.lam_at(step)
            self.balancer.at_step = step                   # the quantile rule's sample follows the step, not chance
            sha = None
            for m in range(ga):
                ids = self.reader.next()
                if m == 0:
                    sha = batch_hash(ids)
                    if first and self.expected_sha is not None:
                        same = torch.tensor(float(sha == self.expected_sha), device=self.device)
                        dist.all_reduce(same, op=dist.ReduceOp.MIN)
                        self.log.row("resume_check", step=step, batch_exact=bool(same.item()))
                        self.log.say(f"[resume] first batch identical to the saved hash = {bool(same.item())}")
                acc += self.micro_step(ids.to(self.device, non_blocking=True), ga)
            acc /= ga
            dist.all_reduce(acc)
            acc /= self.world
            self.health /= ga
            dist.all_reduce(self.health)
            self.health /= self.world
            ce = float(acc[0])
            spike = bool(math.isfinite(ce) and len(hist) >= a.spike_min_history
                         and ce > float(np.mean(hist)) + a.spike_sigma * max(float(np.std(hist)), 0.01))
            if spike:
                self.zero_grad()
                if step == a.bias_reset_step:              # the switch does not depend on this step's gradient
                    self.balancer.equalise_offsets(full=True)
                    self.balancer.reset_bias()
                self.balancer.skip()
                gnorm, found_inf, bal = None, False, {"load_max_over_mean": 0.0, "load_min_over_mean": 1.0,
                                                      "dead_experts": 0, "bias_abs_max": 0.0, "bias_step_max": 0.0,
                                                      "bias_ranks_equal": True}
                spikes.append(step)
                spikes_total += 1
                while spikes and spikes[0] <= step - a.spike_window:
                    spikes.popleft()
            else:
                gnorm, found_inf, bal = self.opt_step(mult, step)
                if math.isfinite(ce):
                    hist.append(ce)
            tokens += tps_now
            dt = time.time() - t0
            now = time.time()
            if not first:
                times.append(dt)
                step_tps.append(tps_now / dt)
            hour.append((now, tokens))
            while hour and hour[0][0] < now - 3600:
                hour.popleft()
            tps_hour = ((hour[-1][1] - hour[0][1]) / (hour[-1][0] - hour[0][0])
                        if len(hour) > 2 and hour[-1][0] > hour[0][0] else None)
            peak = self.peak_memory()
            row = {"step": step, "tokens": tokens, "lr_mult": round(mult, 6), "lr_muon": a.lr * mult,
                   "ce": round(ce, 5), "z_out": round(float(acc[1]), 3), "seq_aux": round(float(acc[2]), 5),
                   "z_router": round(float(acc[3]), 3), "router_entropy": round(float(acc[4]), 4),
                   "router_floor": round(float(acc[5]), 6),
                   "router_ceiling": float(f"{float(acc[6]):.3g}"),     # 3 figures: 0 only while it does not act
                   "grad_norm": None if gnorm is None else round(gnorm, 4), "scale": self.scaler.scale,
                   "skipped_inf": found_inf, "skipped_spike": spike,
                   **{k: (round(v, 6 if k == "bias_step_max" else 4) if isinstance(v, float) else v)
                      for k, v in bal.items()},
                   **self.router_health(),
                   "step_s": round(dt, 2), "tokens_per_s": round(tps_now / dt), "grad_accum": ga,
                   "peak_alloc_GiB": peak[0], "peak_reserved_GiB": peak[1], "batch_sha": sha}
            self.log.row("step", **row)
            if spike:
                self.log.row("alarm", step=step, alarm="loss_spike_skipped", ce=ce, mean=float(np.mean(hist)),
                             std=float(np.std(hist)), in_window=len(spikes))
                self.log.say(f"[alarm] step {step}: loss spike {ce:.3f} skipped ({len(spikes)} in the last "
                             f"{a.spike_window} steps)")
            if step % a.log_every == 0 or first or step == a.steps - 1:
                self.log.say(f"[train] step {step:5d}  ce {ce:.4f}  lr×{mult:.3f}  gnorm "
                             f"{'-' if gnorm is None else f'{gnorm:.3f}'}  scale {self.scaler.scale:.0f}  load max/mean "
                             f"{bal['load_max_over_mean']:.2f}  z_router {row['z_router']:.2f}  "
                             f"λ/gap {row.get('lam_over_margin', 0):.1f}  {tps_now / dt:,.0f} tok/s  peak {peak[1]:.2f} GiB")
            alarms.check(step, found_inf, self.scaler.scale, bal, tps_hour if step >= start + 20 else None, peak[1])
            steep.append(row.get("lam_over_margin", 0) > 5)
            if len(steep) == steep.maxlen and all(steep):
                alarms._fire(step, "router_gap_below_lambda_over_5_for_50_steps", 500,
                             margin_min=row["margin_min"], layer=row["margin_min_layer"], lam=row["lam"])
            if a.z_router_alarm:                           # P30: the precursor of the first trunk's break
                zlow.append(row["z_router"] < a.z_router_alarm)
                if len(zlow) == zlow.maxlen and all(zlow):
                    alarms._fire(step, "z_router_below_alarm", 500, z_router=row["z_router"],
                                 threshold=a.z_router_alarm, window=zlow.maxlen)
            if len(spikes) >= a.spike_stop:            # an orderly stop: the status is in the end row
                status = "stopped_spikes"
                step += 1
                break
            if a.balance_stop and not spike and step >= a.balance_min_step:
                broken.append(bal["load_max_over_mean"] > a.balance_stop)
                if len(broken) == broken.maxlen and sum(broken) >= a.balance_frac * broken.maxlen:
                    self.log.row("alarm", step=step, alarm="expert_balance_broke", above=sum(broken),
                                 window=broken.maxlen, threshold=a.balance_stop, margin_min=row.get("margin_min"),
                                 layer=row.get("margin_min_layer"))
                    self.log.say(f"[alarm] step {step}: the busiest expert was above {a.balance_stop}× the mean in "
                                 f"{sum(broken)} of the last {broken.maxlen} steps: stopping")
                    status = "stopped_balance"
                    step += 1
                    break
        else:
            step = a.steps
        if status in ("stopped_spikes", "stopped_balance") and a.save_dir and step > start:
            self.save(step, tokens, status, hist)        # the state where it stopped, to study or resume from
        if status == "done":
            if last_eval != step:
                evals[step] = self.evaluate(step, tokens, final=True)
            if a.save_dir and a.save_final:
                self.save(step, tokens, "final", hist)
        self.reader.close()
        peak = self.peak_memory()                         # evaluation and saving included

        hours = (time.time() - self.t_loop) / 3600
        tps_mean = float(np.mean(step_tps)) if step_tps else None
        tps_hour = ((hour[-1][1] - hour[0][1]) / (hour[-1][0] - hour[0][0])
                    if len(hour) > 2 and hour[-1][0] > hour[0][0] else tps_mean)
        pre = evals.get(decay_start) if decay_start is not None else None
        fin = evals.get(a.steps)
        summary = {"status": status, "steps_done": step, "steps_this_session": step - start, "tokens": tokens,
                   "hours_this_session": round(hours, 3), "train_hours_total": round(self.hours_before + hours, 3),
                   "tokens_per_s_mean": None if tps_mean is None else round(tps_mean),
                   "tokens_per_s_last_hour": None if tps_hour is None else round(tps_hour),
                   "mfu": None if tps_hour is None else round(flops_tok * tps_hour / (self.world * T4_PEAK_TFLOPS * 1e12), 4),
                   "hours_for_25B": None if not tps_hour else round(25e9 / tps_hour / 3600),
                   "peak_alloc_GiB": peak[0], "peak_reserved_GiB": peak[1], "loss_scale_skips": self.scaler.skipped,
                   "loss_scale_last": self.scaler.scale, "spikes_skipped": spikes_total, "spikes_in_window": len(spikes),
                   "alarms": alarms.count,
                   "val_bpb_pre_decay": pre and pre["val_bpb"], "val_bpb_final": fin and fin["val_bpb"],
                   "val_bpb_last": evals[max(evals)]["val_bpb"] if evals else None}
        self.log.row("end", **summary)
        self.log.say(f"[end] {status}: step {step}, {tokens/1e6:.1f}M tokens, {hours:.2f} h, "
                     f"{summary['tokens_per_s_last_hour']} tok/s (last hour), peak {peak[1]} GiB reserved, "
                     f"{self.scaler.skipped} FP16 skips, val bpb {summary['val_bpb_last']}")
        return 0


if __name__ == "__main__":
    main()
