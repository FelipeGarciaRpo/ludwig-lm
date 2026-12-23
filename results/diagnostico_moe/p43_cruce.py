"""P43 as it enters the trunk: a checkpoint written by the code before P43, resumed by the code with it and the
ceiling on at the trunk's values (weight 0.05, τ 7, above the tiny model's level). Steps 3-7 and the evaluations must
equal the old code's own run bit for bit, and the resume must log the two arguments the old code did not have.
It takes the suite's tokenizer and parquet files from <new checkout>/work/test_train_cpu: run
scripts/test_train_cpu.py there first. On Windows it launches the 2 processes by hand (torchrun needs libuv).
usage: python p43_cruce.py <old checkout> <new checkout> <out dir> > p43_cruce.txt"""
import json, os, socket, subprocess, sys
from pathlib import Path

OLD, NEW, OUT = (Path(p).resolve() for p in sys.argv[1:4])
OUT.mkdir(parents=True, exist_ok=True)
WORK = NEW / "work" / "test_train_cpu"          # the suite's tokenizer and parquet files


def run(root, tag, out, *extra):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    args = [str(root / "scripts" / "train.py"), "--config", str(root / "configs" / "tiny_afmoe.json"),
            "--tokenizer", str(WORK / "tokenizer.json"), "--train", str(WORK / "train-*.parquet"),
            "--val", str(WORK / "val-000.parquet"), "--seq", "64", "--micro", "2", "--tokens-per-step", "512",
            "--rows-per-slice", "16", "--steps", "8", "--warmup", "2", "--decay-steps", "3", "--eval-every", "4",
            "--eval-windows", "4", "--log-every", "1", "--tag", tag, "--out", str(out), *extra]
    procs = []
    for rank in range(2):
        env = dict(os.environ, OMP_NUM_THREADS="1", RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2",
                   LOCAL_WORLD_SIZE="2", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), USE_LIBUV="0", PYTHONUTF8="1")
        procs.append(subprocess.Popen([sys.executable, *args], cwd=root, env=env, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL))
    codes = [p.wait(timeout=900) for p in procs]
    return codes, [json.loads(l) for l in open(out, encoding="utf-8")]


keys = ["step", "tokens", "ce", "grad_norm", "scale", "lr_mult", "batch_sha", "load_max_over_mean", "bias_abs_max",
        "margin_min", "bias_decides_max", "lam"]
c1, old = run(OLD, "A", OUT / "a_old.jsonl", "--save-dir", str(OUT / "ckpt_old"), "--save-at", "3")
c2, new = run(NEW, "A", OUT / "cr_new.jsonl", "--resume", str(OUT / "ckpt_old" / "step_000003"),
              "--router-ceiling", "0.05", "--router-ceiling-lse", "7")
so = {r["step"]: r for r in old if r["type"] == "step"}
sn = {r["step"]: r for r in new if r["type"] == "step"}
eo = {r["step"]: r for r in old if r["type"] == "eval"}
en = {r["step"]: r for r in new if r["type"] == "eval"}
res = [r for r in new if r["type"] == "resume"]
chk = [r for r in new if r["type"] == "resume_check"]
print("exit codes", c1, c2)
print("old code steps", sorted(so), "| new code steps", sorted(sn))
print("resume: state_exact", res and res[0]["state_exact"], "| changed_args", res and res[0]["changed_args"],
      "| new_args", res and res[0].get("new_args"), "| first batch identical", chk and chk[0]["batch_exact"])
print("steps 3-7 equal on", len(keys), "fields:", all(all(so[s][k] == sn[s][k] for k in keys) for s in sn),
      "| ceiling term in every new step:", sorted({sn[s]["router_ceiling"] for s in sn}))
print("evaluations equal (val_bpb and router_lse) at", sorted(en), ":",
      all(eo[s]["val_bpb"] == en[s]["val_bpb"] and eo[s]["router_lse"] == en[s]["router_lse"] for s in en if s in eo))
print("mean lse at step 8:", sum(en[8]["router_lse"]) / len(en[8]["router_lse"]))
