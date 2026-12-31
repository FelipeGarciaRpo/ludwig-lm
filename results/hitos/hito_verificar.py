"""Checks a trunk checkpoint without the 2 GPUs and without loading the whole state at once (the PC has 16 GB).

1. Structure: every model parameter and persistent buffer of the trunk's model, every optimizer state the
   training creates (Muon's momentum, AdamW's exp_avg, exp_avg_sq and step), the scaler and the balancer are in
   .metadata with the right shape and dtype; every chunk's bytes lie inside its .distcp file.
2. Content: rank{r}.pt holds the fingerprint ludwig_lm.checkpoint.fingerprint computed on each GPU when it
   saved: float64 sums of that GPU's shards, in a fixed order. Each tensor is read here in full, cut as FSDP2 cuts
   it (dim 0 in two chunks of ceil(n/2)), and summed again. On the GPU the sums ran in another order, so they are
   compared against the summation error's bound, a tiny multiple of the sum of |x|; a damaged byte, a truncated
   file or a wrong tensor moves them by far more.
3. qk_gain_max from the q_norm and k_norm weights, as train.py computes it.
usage: python -I hito_verificar.py <checkpoint dir> <repo>"""
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

CKPT, REPO = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed.checkpoint as dcp  # noqa: E402
from torch.distributed.checkpoint.metadata import BytesStorageMetadata, TensorStorageMetadata  # noqa: E402

from ludwig_lm.afmoe import LudwigAfmoe, load_config, moe_blocks  # noqa: E402
from ludwig_lm.muon import split_params  # noqa: E402

# DCP pickles its .metadata. Written on Kaggle with Python 3.13 or later, it names pathlib._local, which Python
# 3.12 does not have; and a PosixPath cannot be built on Windows. Only for reading it here: the pure classes.
if sys.version_info < (3, 13) and "pathlib._local" not in sys.modules:
    import pathlib
    import types
    shim = types.ModuleType("pathlib._local")
    shim.PosixPath, shim.WindowsPath, shim.Path = pathlib.PurePosixPath, pathlib.PureWindowsPath, pathlib.PurePath
    shim.PurePosixPath, shim.PureWindowsPath, shim.PurePath = pathlib.PurePosixPath, pathlib.PureWindowsPath, pathlib.PurePath
    sys.modules["pathlib._local"] = shim

t0 = time.time()
meta = json.loads((CKPT / "meta.json").read_text(encoding="utf-8"))
args = meta["args"]
print(f"meta.json: step {meta['step']}, tokens {meta['tokens']:,}, reason {meta['reason']}, tag {meta['tag']}, "
      f"world {meta['world']}, code {meta['code']}, loss history {len(meta['loss_history'])} values, "
      f"{meta['train_hours']:.2f} training hours")

# ---- the per-rank files: weights_only, with numpy's RNG state allowed by name
safe = [np.ndarray, np.dtype, type(np.dtype("uint32"))]
for mod in ("numpy._core.multiarray", "numpy.core.multiarray"):
    try:
        safe.append(__import__(mod, fromlist=["_reconstruct"])._reconstruct)
        break
    except ImportError:
        pass
extras = []
for r in range(meta["world"]):
    with torch.serialization.safe_globals(safe):
        extras.append(torch.load(CKPT / f"rank{r}.pt", weights_only=True))
for r, e in enumerate(extras):
    rng = e["rng"]
    print(f"rank{r}.pt: keys {sorted(e)}; fingerprint of {e['fingerprint'].numel()} sums ({e['fingerprint'].dtype}); "
          f"scaler {e['scaler']}; next batch {e['next_batch_sha'][:16]}…; RNG {sorted(rng)}")
print("reader state, rank 0:", json.dumps(extras[0]["reader"], default=str)[:300])
print("reader state, rank 1:", json.dumps(extras[1]["reader"], default=str)[:300])

# ---- the model the trunk builds, on the meta device: names, shapes and the optimizers' order
cfg = load_config(REPO / args["config"])
cfg._experts_implementation = args.get("moe_impl", "grouped_mm")
with torch.device("meta"):
    model = LudwigAfmoe(cfg, fp32_residual=args.get("residual", "fp32") == "fp32")
params = list(model.named_parameters())
muon_p, decay_p, no_decay_p = split_params(model)
names = {id(p): n for n, p in params}
blocks = moe_blocks(model.lm)
bias_names = [n for n, b in model.named_buffers() if n.endswith("expert_bias")]
order = [("model." + n, n) for n, _ in params]                                    # fingerprint order
order += [(f"optim.state.{n}.momentum_buffer", n) for n, _ in muon_p]
for group in (decay_p, no_decay_p):
    for p in group:
        order += [(f"optim.state.{names[id(p)]}.{k}", names[id(p)]) for k in ("exp_avg", "exp_avg_sq", "step")]
order += [("model." + n, n) for n in bias_names]
order.append(("balancer.momentum", None))
print(f"model: {len(params)} parameters ({sum(p.numel() for _, p in params) / 1e9:.3f}B), Muon {len(muon_p)}, "
      f"AdamW {len(decay_p)} with decay and {len(no_decay_p)} without, {len(blocks)} MoE layers: "
      f"{len(order)} sums expected")

# ---- 1. structure
md = dcp.FileSystemReader(str(CKPT)).read_metadata()
sdm = md.state_dict_metadata
problems = []
for key, n in order:
    m = sdm.get(key)
    if not isinstance(m, TensorStorageMetadata):
        problems.append(f"missing or not a tensor: {key}")
        continue
    if n is not None and not key.endswith(".step"):
        ref = dict(params).get(n)
        if ref is None:
            ref = dict(model.named_buffers())[n]
        want = torch.bfloat16 if key.endswith("momentum_buffer") else ref.dtype
        if tuple(m.size) != tuple(ref.shape) or m.properties.dtype != want:
            problems.append(f"{key}: {tuple(m.size)} {m.properties.dtype}, expected {tuple(ref.shape)} {want}")
model_keys = {k for k in sdm if k.startswith("model.")}
expected_model = {"model." + n for n in model.state_dict()}
extra_model = sorted(model_keys - expected_model)
missing_model = sorted(expected_model - model_keys)
sizes = {f.name: f.stat().st_size for f in CKPT.glob("*.distcp")}
ends = Counter()
for idx, info in md.storage_data.items():
    ends[info.relative_path] = max(ends[info.relative_path], info.offset + info.length)
outside = {f: (ends[f], sizes.get(f)) for f in ends if sizes.get(f) is None or ends[f] > sizes[f]}
kinds = Counter(type(v).__name__ for v in sdm.values())
print(f".metadata: {len(sdm)} entries ({dict(kinds)}); {len(md.storage_data)} stored chunks in {sorted(sizes)}")
print(f"  model entries: {len(model_keys)}, missing {missing_model[:5]}, unexpected {extra_model[:5]}")
print(f"  the last byte each file is read up to, against its size: "
      f"{ {f: (ends[f], sizes.get(f)) for f in sorted(ends)} }")
print("  problems:", problems[:10] or "none", "| chunks outside their file:", outside or "none")
for k in sorted(sdm):
    if isinstance(sdm[k], BytesStorageMetadata) and (k.startswith("scaler") or k.startswith("balancer")):
        print("  non-tensor entry:", k)

# ---- 2. content: read each tensor once, in batches of ~1 GiB, and redo both ranks' sums
fp = [e["fingerprint"].double() for e in extras]
if any(f.numel() != len(order) for f in fp):
    print(f"FINGERPRINT LENGTH: saved {[f.numel() for f in fp]}, expected {len(order)}")
got = [[None] * len(order) for _ in fp]
scale = [[None] * len(order) for _ in fp]
qk = {}
batch, batch_bytes = [], 0


def flush():
    global batch, batch_bytes
    if not batch:
        return
    want = {}
    for i, (key, _) in enumerate(batch):
        m = sdm[key]
        want[key] = torch.empty(tuple(m.size), dtype=m.properties.dtype)
    dcp.load(want, checkpoint_id=str(CKPT), no_dist=True)
    for i, key in batch_index:
        t = want[key]
        if key.endswith(".step") or key.endswith("expert_bias") or key == "balancer.momentum":
            parts = [t, t]                                   # replicated: the same whole tensor on both ranks
        else:
            c = -(-t.shape[0] // 2)
            parts = [t[:c], t[c:]]
        for r in range(2):
            x = parts[r].double()
            got[r][i] = float(x.sum())
            scale[r][i] = float(x.abs().sum())
        if key.endswith("q_norm.weight") or key.endswith("k_norm.weight"):
            if key.startswith("model."):
                qk[key] = t.clone()
    batch, batch_bytes = [], 0


batch_index = []
for i, (key, n) in enumerate(order):
    if key not in sdm or not isinstance(sdm[key], TensorStorageMetadata):
        continue
    m = sdm[key]
    nbytes = math.prod(m.size) * torch.empty((), dtype=m.properties.dtype).element_size()
    if batch and batch_bytes + nbytes > 1 << 30:
        flush()
        batch_index = []
    batch.append((key, n))
    batch_index.append((i, key))
    batch_bytes += nbytes
flush()
read_s = time.time() - t0
worst, exact, bad = 0.0, 0, []
for r in range(2):
    for i, (key, _) in enumerate(order):
        a, b, s = got[r][i], float(fp[r][i]) if i < fp[r].numel() else float("nan"), scale[r][i]
        if a is None:
            bad.append((r, key, "not read"))
            continue
        if a == b:
            exact += 1
            continue
        ratio = abs(a - b) / max(s, 1e-300)
        worst = max(worst, ratio)
        if not ratio < 1e-9:
            bad.append((r, key, a, b, s))
print(f"fingerprint: {exact} of {2 * len(order)} sums equal bit for bit; the rest within {worst:.1e} of the sum "
      f"of |x| (the bound for a rounding difference is ~1e-9); outside it: {len(bad)}")
for x in bad[:10]:
    print("  ", x)

# ---- 3. qk_gain_max as train.py logs it
best = 0.0
for i in range(cfg.num_hidden_layers):
    q = qk[f"model.lm.model.layers.{i}.self_attn.q_norm.weight"]
    k = qk[f"model.lm.model.layers.{i}.self_attn.k_norm.weight"]
    best = max(best, float(q.abs().max() * k.abs().max()))
qmax = max((float(qk[f"model.lm.model.layers.{i}.self_attn.q_norm.weight"].abs().max()), i)
           for i in range(cfg.num_hidden_layers))
kmax = max((float(qk[f"model.lm.model.layers.{i}.self_attn.k_norm.weight"].abs().max()), i)
           for i in range(cfg.num_hidden_layers))
print(f"qk_gain_max {best:.6f}; largest |w| q {qmax[0]:.4f} (layer {qmax[1]}), k {kmax[0]:.4f} (layer {kmax[1]}); "
      f"cap of P44, sqrt(12.5) = {math.sqrt(12.5):.4f}")
steps = [got[0][i] for i, (k, _) in enumerate(order) if k.endswith(".step")]
print(f"AdamW's step count: {sorted(set(steps))}; balancer momentum sum {got[0][-1]:.6f}")
print(f"done in {time.time() - t0:.0f} s (reading {read_s:.0f} s)")
