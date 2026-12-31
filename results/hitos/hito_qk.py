"""qk_gain_max of a trunk checkpoint, as train.py logs it, reading only the q_norm and k_norm weights (and AdamW's
step count of one of them). usage: python -I -X utf8 hito_qk.py <checkpoint dir>"""
import math
import sys
import types
import pathlib
import torch
import torch.distributed.checkpoint as dcp

if sys.version_info < (3, 13):          # .metadata pickled by Python 3.13+ on Kaggle: see hito_verificar.py
    shim = types.ModuleType("pathlib._local")
    shim.PosixPath, shim.WindowsPath, shim.Path = pathlib.PurePosixPath, pathlib.PureWindowsPath, pathlib.PurePath
    sys.modules["pathlib._local"] = shim
ck = sys.argv[1]
key = "model.lm.model.layers.{}.self_attn.{}.weight"
want = {key.format(i, n): torch.empty(64) for i in range(26) for n in ("q_norm", "k_norm")}
want["optim.state.lm.model.layers.25.self_attn.q_norm.weight.step"] = torch.empty(())
dcp.load(want, checkpoint_id=ck, no_dist=True)
best = max(float(want[key.format(i, "q_norm")].abs().max() * want[key.format(i, "k_norm")].abs().max()) for i in range(26))
q = max((float(want[key.format(i, "q_norm")].abs().max()), i, int(want[key.format(i, "q_norm")].abs().argmax())) for i in range(26))
k = max((float(want[key.format(i, "k_norm")].abs().max()), i, int(want[key.format(i, "k_norm")].abs().argmax())) for i in range(26))
print(f"qk_gain_max {best:.6f} (rounded as train.py logs it: {round(best, 3)})")
print(f"largest |w|: q {q[0]:.4f} (layer {q[1]}, channel {q[2]}), k {k[0]:.4f} (layer {k[1]}, channel {k[2]}); "
      f"P44's cap sqrt(12.5) = {math.sqrt(12.5):.4f}: {sum(int((w.abs() > math.sqrt(12.5)).sum()) for w in want.values() if w.dim())} weights above it")
print(f"AdamW steps taken by layer 25's q_norm: {float(want['optim.state.lm.model.layers.25.self_attn.q_norm.weight.step']):.0f}")
