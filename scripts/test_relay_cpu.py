#!/usr/bin/env python3
"""CPU test of the relay (ludwig_lm/relay.py): the lock, its fence, the store, the Kaggle backup, the purge of
rotated checkpoints, and a whole relay of three sessions on the tiny model. No network: Hugging Face is a
LocalStore and Kaggle a folder.

    python scripts/test_relay_cpu.py            # ~2–4 min; prints PASS or what failed

1. Lock: free → taken; a second session is refused while the lease lives; once it expires another
   session takes it, and the first one's next commit fails (the fence); releasing frees it.
2. Store: a commit on an old head fails; squashing keeps only the newest tree and frees the rest.
3. Backup: two datasets take turns (the empty one first, then the older). The fake Kaggle does what Kaggle
   does: it unpacks checkpoint.tar into checkpoint/step_XXXXXX/ and leaves it read-only, and the copy found
   is that directory, .metadata included. A copy still packed extracts to the same files, and an unpacked
   copy without .metadata does not count.
4. Purge (P37): right after the commit that rotates a checkpoint out, its stored files are deleted, but only
   those the new tree does not use: a kept checkpoint or another run with the same content keeps a file, and
   the first trunk's untagged checkpoints and the logs are never touched. A tree that can't be read, or is not
   the one just committed, purges nothing; any failure is an event and the next commit works; a head that
   moves anyway is adopted while its lock is this session's, and not when another session holds it.
   Hugging Face's side (HFStore over a fake HfApi): the tree comes from each file's metadata at that exact
   commit, and the delete does not rewrite the history. Two whole turns with a stand-in for train.py that
   saves 4 checkpoints: with every purge failing, and with every purge moving the head, each turn trains to
   the end, uploads every checkpoint and releases the lock.
5. Relay on the tiny model (2 processes on CPU, T1 shards of scripts/test_shards_cpu.py's small Hub):
   R  12 steps without stopping (the reference);
   1  "cuenta 1": from scratch, saves at step 3 (uploaded while it trains) and stops at 6 like a time limit;
   2  "cuenta 2": resumes from the backup on disk (it ties with Hugging Face), reading it where it is
      unpacked, saves at 9, ends at 12;
   3  "cuenta 3": without the backup, downloads step 12 from the store and finds the run finished.
   Steps 6–11 must equal R's bit for bit, each resume must be exact, the store keeps the newest two
   checkpoints, session 2 purges exactly the two it rotates out (3 and 6), and after the squash the store
   holds nothing else.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
WORK = ROOT / "work" / "test_relay_cpu"
FAILS: list[str] = []

from ludwig_lm.relay import (INDEX, LOCK, Busy, Conflict, HFStore, KaggleBackup, LocalStore, Lock,  # noqa: E402
                             Session, StoredFile, purgeable, train_command)


def check(cond, what):
    print(("  ok    " if cond else "  FAIL  ") + what, flush=True)
    if not cond:
        FAILS.append(what)


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def test_lock():
    print("lock", flush=True)
    st = LocalStore(WORK / "store_lock")
    clk = Clock()
    a, b = Lock(st, "cuenta 1", "sa", lease_s=100, clock=clk), Lock(st, "cuenta 2", "sb", lease_s=100, clock=clk)
    ha = a.acquire()
    check(json.loads(st.read(LOCK, ha))["holder"] == "cuenta 1", "a free lock is taken")
    try:
        b.acquire()
        check(False, "a second session is refused while the lease lives")
    except Busy:
        check(True, "a second session is refused while the lease lives")
    clk.t += 50
    ha = a.renew(ha)
    clk.t += 120
    hb = b.acquire()
    check(json.loads(st.read(LOCK, hb))["holder"] == "cuenta 2", "once the lease expires, another session takes it")
    try:
        a.renew(ha)
        check(False, "the first session's next commit fails (the fence)")
    except Conflict:
        check(True, "the first session's next commit fails (the fence)")
    hb = b.release(hb)
    check(a.acquire() != hb, "a released lock can be taken at once")


def test_store():
    print("store", flush=True)
    st = LocalStore(WORK / "store_squash")
    h0 = st.head()
    h1 = st.commit({"a/x.bin": b"1" * 1000}, [], h0, "one")
    try:
        st.commit({"b": b"2"}, [], h0, "stale")
        check(False, "a commit on an old head fails")
    except Conflict:
        check(True, "a commit on an old head fails")
    h2 = st.commit({"c/y.bin": b"3" * 1000}, ["a/"], h1, "rotate")
    before = st.stored_bytes()
    h3 = st.squash("squash")
    check(st.history() == 1 and st.read("c/y.bin", h3) and st.read("a/x.bin", h3) is None and st.stored_bytes() < before,
          "squashing keeps the newest tree and frees what was rotated out")
    check(h2 == h3, "the head keeps its content after squashing")


def _rmtree(path: Path):
    """shutil.rmtree, also for the read-only files and folders the fake Kaggle leaves."""
    if path.exists():
        for p in [path, *path.rglob("*")]:
            os.chmod(p, 0o777 if p.is_dir() else 0o666)
        shutil.rmtree(path)


def fake_kaggle(root: Path, unpack: bool = True):
    """``kaggle datasets version`` as Kaggle does it (G0-0, 2026-11-17): the dataset gets checkpoint.json and the
    tar unpacked into checkpoint/, with no .tar left, read-only like /kaggle/input. unpack=False keeps the tar."""
    def run(cmd, capture_output=True, text=True):
        stage = Path(cmd[cmd.index("-p") + 1])
        slug = json.loads((stage / "dataset-metadata.json").read_text())["id"]
        owner, name = slug.split("/")
        dest = root / "datasets" / owner / name
        _rmtree(dest)
        dest.mkdir(parents=True)
        shutil.copy(stage / "checkpoint.json", dest / "checkpoint.json")
        if unpack:
            with tarfile.open(stage / "checkpoint.tar") as t:
                t.extractall(dest / "checkpoint", filter="data")
            for p in dest.rglob("*"):
                os.chmod(p, 0o555 if p.is_dir() else 0o444)
        else:
            shutil.copy(stage / "checkpoint.tar", dest / "checkpoint.tar")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    return run


def test_backup():
    print("backup", flush=True)
    ck = WORK / "unit_ckpt"
    for step in (5, 8, 11):
        d = ck / f"step_{step:06d}"
        d.mkdir(parents=True, exist_ok=True)
        (d / ".metadata").write_bytes(b"m" * 10)
        (d / "__0_0.distcp").write_bytes(bytes(range(256)) * 4)
        (d / "meta.json").write_text(json.dumps({"step": step, "tag": "t", "tokens": step * 10}))

    def same(a: Path, b: Path) -> bool:
        return sorted(p.name for p in a.iterdir()) == sorted(p.name for p in b.iterdir()) and all(
            (a / p.name).read_bytes() == p.read_bytes() for p in b.iterdir())

    slugs = ["dueno/respaldo-a", "dueno/respaldo-b"]
    for unpack in (True, False):
        how = "unpacked" if unpack else "packed"
        root = WORK / f"kaggle_unit_{how}"
        _rmtree(root)
        bk = KaggleBackup(slugs, roots=[root], tag="t", run=fake_kaggle(root, unpack))
        for step in (5, 8, 11):
            bk.upload(ck / f"step_{step:06d}", bk.target(), f"step {step}", WORK / "stage")
        have = bk.copies()
        check({s: v[0] for s, v in have.items()} == {"dueno/respaldo-a": 11, "dueno/respaldo-b": 8},
              f"{how}: two datasets take turns, empty first, then the one with the older checkpoint")
        path = have.get("dueno/respaldo-a", (None, None))[1]
        if path is None:
            check(False, f"{how}: the copy in dataset A is found")
        elif unpack:
            check(path.is_dir() and path.name == "step_000011" and same(path, ck / "step_000011"),
                  "unpacked as Kaggle does: the copy found is the checkpoint's directory, .metadata included")
        else:
            out = bk.extract(path, WORK / "extracted")
            check(path.name == "checkpoint.tar" and same(out, ck / "step_000011"),
                  "still packed: the tar extracts to the same files, .metadata included")
    gone = WORK / "kaggle_unit_unpacked" / "datasets" / "dueno" / "respaldo-a" / "checkpoint" / "step_000011" / ".metadata"
    os.chmod(gone.parent, 0o777)
    os.chmod(gone, 0o666)
    gone.unlink()
    bk = KaggleBackup(slugs, roots=[WORK / "kaggle_unit_unpacked"], tag="t")
    check({s: v[0] for s, v in bk.copies().items()} == {"dueno/respaldo-b": 8},
          "an unpacked copy without DCP's .metadata does not count (it could not be loaded)")

    def refused(cmd, capture_output=True, text=True):          # like turns 6 and 7: the upload ends, the version fails
        bars = "".join(f"\r {p}%|{'#' * (p // 10):<10}| {p / 10:.1f}G/11.3G [02:17<00:01, 95.8MB/s]" for p in range(0, 100, 3))
        return subprocess.CompletedProcess(cmd, 1, "Starting upload for file checkpoint.tar\nUpload successful\n"
                                           "403 - Forbidden - Permission 'datasets.update' was denied\n", bars)
    try:
        KaggleBackup(slugs, roots=[root], tag="t", run=refused).upload(ck / "step_000011", "dueno/respaldo-a", "step 11",
                                                                      WORK / "stage")
        said = ""
    except RuntimeError as e:
        said = str(e)
    check("403 - Forbidden" in said and "%|" not in said and len(said) < 700,
          "a refused backup reports kaggle's own error, not its progress bars")


# ----------------------------------------------------------------------------- the purge (P37)
class Faulty(LocalStore):
    """A LocalStore whose purge goes wrong the ways Hugging Face's could, one ``fault`` at a time: "tree" (the
    tree can't be read), "stale" (it gives the tree before the last commit), "list" (the stored files can't be
    listed), "keeps" (the commit leaves the rotated folder in the tree), "delete" (a ValueError, which the turn's
    loop would not catch), "badsize" (the listing gives sizes as text: the delete goes, and then the purge's own
    event fails), "moves" (the delete also makes a commit, as rewriting the history would), "unread"
    (that, and lock.json at the new head can't be read once), "half" (it moves the head, then fails), "taken"
    (the new head carries another session's lock) or "nohead" (the head can't be read once after the delete).
    Each commit marks the steps its index lists, for the stand-in of train.py."""

    def __init__(self, root, fault=None):
        super().__init__(root)
        self.fault, self.unread, self.nohead = fault, None, False

    def commit(self, adds, deletes, parent, message):
        sha = super().commit(adds, [] if self.fault == "keeps" else deletes, parent, message)
        if INDEX in adds:
            for c in json.loads(adds[INDEX])["checkpoints"]:
                (self.root / f"indexed_{c['tag']}_{c['step']}").touch()
        return sha

    def head(self):
        if self.nohead:
            self.nohead = False
            raise OSError("timed out")
        return super().head()

    def read(self, path, rev):
        if path == LOCK and rev == self.unread:
            self.unread = None
            raise OSError("timed out")
        return super().read(path, rev)

    def lfs_tree(self, rev):
        if self.fault == "tree":
            raise OSError("503 Service Unavailable")
        return super().lfs_tree(self._commits()[-2]["sha"] if self.fault == "stale" else rev)

    def lfs_files(self):
        if self.fault == "list":
            raise RuntimeError("500 Internal Server Error")
        if self.fault == "badsize":
            return [StoredFile(f.file_oid, f.filename, str(f.size)) for f in super().lfs_files()]
        return super().lfs_files()

    def delete_lfs(self, files):
        if self.fault == "delete":
            raise ValueError("unexpected answer from lfs-files/batch")
        super().delete_lfs(files)
        if self.fault in ("moves", "unread", "half", "taken"):
            head = super().head()
            other = dict(json.loads(super().read(LOCK, head)), holder="cuenta 9", session="otra-sesion")
            moved = self.commit({LOCK: json.dumps(other).encode()} if self.fault == "taken" else {}, [], head,
                                "history rewritten")
            self.unread = moved if self.fault == "unread" else None
        self.nohead = self.fault == "nohead"
        if self.fault == "half":
            raise OSError("connection reset after the delete")


def ckpt_dir(root: Path, tag: str, step: int, reader: bytes | None = None, pad: int = 0) -> Path:
    """A small checkpoint laid out as train.py writes one: DCP's .metadata, a shard, rank 0's extras and
    meta.json. Its .metadata has the same bytes in every step, so the purge meets a file kept steps share."""
    d = root / tag / f"step_{step:06d}"
    d.mkdir(parents=True, exist_ok=True)
    (d / ".metadata").write_bytes(b"the same layout")
    (d / "__0_0.distcp").write_bytes(f"{tag} weights, step {step} ".encode() * 64 + bytes(pad))
    (d / "rank0.pt").write_bytes(reader or f"{tag} reader, step {step}".encode())
    (d / "meta.json").write_text(json.dumps({"step": step, "tokens": step * 512, "tag": tag}))
    return d


def readable(store, rev) -> bool:
    """Every file of the tree at ``rev`` can still be read: no purge took a file the tree uses."""
    try:
        return all(store.read(p, rev) is not None for p in store._tree(rev))
    except OSError:
        return False


def test_purge():
    print("purge", flush=True)
    a, b, c, d, e = (ch * 64 for ch in "abcde")
    stored = [StoredFile(a, "checkpoints/t/step_100000/x", 5), StoredFile(b, "checkpoints/t/step_1000000/x", 5),
              StoredFile(c, "checkpoints/t/step_100000/y", 7), StoredFile(d, "checkpoints/t/step_100000/z", 9),
              StoredFile(e, None, 11)]
    tree = {"checkpoints/t/step_1000000/x": (5, b), "checkpoints/t/step_200000/y": (7, c), "logs/l.jsonl": (9, None)}
    doomed, shared = purgeable(stored, tree, "checkpoints/t/step_100000")
    check([f.file_oid for f in doomed] == [a] and shared == 2,
          "purgeable: only files listed under the folder itself (not step_1000000 beside step_100000), none whose "
          "content the tree still has, none of a size the tree has without a hash")

    st = Faulty(WORK / "store_purge")
    ck, log = WORK / "purge_ckpt", WORK / "purge.jsonl"
    log.write_text('{"type": "config"}\n')
    s = Session(st, None, "cuenta 1", "t", WORK / "purge_work", None, log, lease_s=3600)
    s.head = s.lock.acquire()
    old = {"checkpoints/step_000000/__0_0.distcp": b"the first trunk's weights", "checkpoints/step_000000/meta.json":
           b'{"step": 0, "tag": "t"}'}                 # the first trunk's layout: this run's oldest, untagged
    entry = {"step": 0, "tokens": 0, "path": "checkpoints/step_000000", "tag": "t",
             "files": {p.split("/")[-1]: len(v) for p, v in old.items()}}
    s.head = st.commit(dict(old) | {INDEX: json.dumps({"checkpoints": [entry]}).encode()}, [], s.head, "first trunk")

    def up(tag, step, fault=None, **kw):
        """Upload one checkpoint, the log one line longer, with ``fault`` on; returns the events it caused."""
        st.fault, n = fault, len(s.events)
        with open(log, "a") as f:
            f.write(json.dumps({"type": "step", "step": step}) + "\n")
        try:
            s.upload(ckpt_dir(ck, tag, step, **kw))
        finally:
            st.fault = None
        return s.events[n:]

    def kinds(ev):
        return [x["kind"] for x in ev]

    both = b"a reader state both runs have"
    up("t", 1, reader=both, pad=30_000_000)       # .metadata and rank0.pt are stored first under t's step 1
    up("otro", 1, reader=both)                     # another run, with a file of the same content
    before = {f.file_oid for f in st.lfs_files()}
    ev = up("t", 2)                                # t holds the untagged 0, 1 and 2: the 0 rotates out
    check(kinds(ev) == ["upload", "purge_skipped"] and ev[1]["step"] == 0 and not st.purged
          and before <= {f.file_oid for f in st.lfs_files()},
          "rotating out the first trunk's untagged checkpoints/step_XXXXXX deletes none of its stored files")
    ev = up("t", 3)                                # 1, 2, 3: the 1 rotates out
    gone = st.purged[0] if st.purged else []
    check({f.filename for f in gone} == {"checkpoints/t/step_000001/__0_0.distcp", "checkpoints/t/step_000001/meta.json"}
          and len(st.purged) == 1 and not any((st.root / "objects" / f.file_oid).exists() for f in gone),
          "after a rotation, exactly the rotated checkpoint's files are deleted at once: its .metadata (the kept "
          "steps have the same bytes) and the file another run shares stay")
    p = [x for x in ev if x["kind"] == "purge"]
    check(kinds(ev) == ["upload", "purge"] and p[0]["step"] == 1 and p[0]["path"] == "checkpoints/t/step_000001"
          and p[0]["files"] == 2 and p[0]["shared"] == 2 and p[0]["GB"] == round(sum(f.size for f in gone) / 1e9, 2) == 0.03,
          "the purge's event: the step, the path, the files and the GB deleted, and how many stay because they are shared")
    tree = st._tree(st.head())
    logs = [f for f in st.lfs_files() if (f.filename or "").startswith("logs/")]
    check(readable(st, st.head()) and all(any(q.startswith(f"checkpoints/{k}/") for q in tree)
                                          for k in ("t/step_000002", "t/step_000003", "otro/step_000001"))
          and len(logs) == kinds(s.events).count("upload"),
          "the kept checkpoints, the other run's and every version of the log stay stored, and read back")

    bad = {f: up("t", step, fault=f) for step, f in ((4, "tree"), (5, "stale"), (6, "list"), (7, "keeps"))}
    check(all(kinds(ev) == ["upload", "purge_failed"] for f, ev in bad.items() if f != "keeps") and len(st.purged) == 1
          and "not the one just committed" in bad["stale"][1]["error"] and kinds(bad["keeps"]) == ["upload", "purge_skipped"]
          and bad["keeps"][1]["why"] == "still in the tree" and readable(st, st.head()),
          "a tree that can't be read, a stale one, a listing that fails, or a commit that left the rotated folder: "
          "nothing is deleted, and an event says why")
    ev8 = up("t", 8, fault="delete")
    kept = [x["step"] for x in json.loads(st.read(INDEX, st.head()))["checkpoints"] if x["tag"] == "t"]
    ev9, ev10 = up("t", 9, fault="badsize"), up("t", 10)
    check(kinds(ev8) == ["upload", "purge_failed"] and "ValueError" in ev8[1]["error"] and kept == [7, 8]
          and kinds(ev9) == ["upload", "purge_failed"] and "TypeError" in ev9[1]["error"]
          and kinds(ev10) == ["upload", "purge"] and s.uploaded == 10 and s.head == st.head(),
          "a delete that raises, or a purge that fails after its delete, is an event: the upload stands, and the "
          "next one commits on the same head and purges")
    evm = {f: up("t", step, fault=f) + up("t", step + 1) for step, f in ((11, "moves"), (13, "unread"), (15, "half"))}
    moved = [x for ev in evm.values() for x in ev if x["kind"] == "purge_moved_head"]
    check(len(moved) == 3 and all(x["adopted"] for x in moved) and moved[1]["lock"].startswith("unread")
          and kinds(evm["half"])[:3] == ["upload", "purge_failed", "purge_moved_head"]
          and all(kinds(ev)[-2:] == ["upload", "purge"] for ev in evm.values()) and s.head == st.head()
          and readable(st, st.head()),
          "a delete that moves the head anyway, even one that then fails: the new head is adopted while its lock is "
          "this session's (or can't be read), and the next upload commits on it")
    ev17, ev18 = up("t", 17, fault="nohead"), up("t", 18)
    check(kinds(ev17) == ["upload", "purge", "purge_head_unknown"] and kinds(ev18) == ["upload", "purge"],
          "if the head can't be read after the delete, the session keeps its own and goes on")
    ev19 = up("t", 19, fault="taken")
    try:
        s.lock.renew(s.head)
        fenced = False
    except Conflict:
        fenced = True
    m = [x for x in ev19 if x["kind"] == "purge_moved_head"]
    check(m and not m[0]["adopted"] and m[0]["lock"] == "cuenta 9" and s.head != st.head() and fenced,
          "a moved head with another session's lock is not adopted: this session's next commit fails (the fence)")


def test_purge_hf():
    print("purge through Hugging Face's API (HFStore over a fake HfApi, no network)", flush=True)
    from huggingface_hub.hf_api import BlobLfsInfo, LFSFileInfo, RepoSibling

    class Info:
        def __init__(self, sha, siblings):
            self.sha, self.siblings = sha, siblings

    class Api:
        def __init__(self):
            self.calls, self.info, self.stored = [], None, []

        def repo_info(self, repo_id, revision=None, repo_type=None, files_metadata=False):
            self.calls.append(("repo_info", repo_id, revision, files_metadata))
            return self.info

        def list_lfs_files(self, repo_id, repo_type=None):
            yield from self.stored

        def permanently_delete_lfs_files(self, repo_id, lfs_files, *, rewrite_history=True, repo_type=None):
            self.calls.append(("delete", repo_id, [f.file_oid for f in lfs_files], rewrite_history))

    api = Api()
    st = HFStore.__new__(HFStore)                   # no HfApi and no token: only the methods under test
    st.repo, st.token, st.api = "org/relevo", None, api
    rev = "f" * 40
    shard = RepoSibling("checkpoints/t/step_000002/__0_0.distcp", 12, "b" * 40, BlobLfsInfo(12, "c" * 64, 134))
    meta = RepoSibling("checkpoints/t/step_000002/meta.json", 40, "d" * 40, None)
    api.info = Info(rev, [shard, meta])
    ok = (st.lfs_tree(rev) == {shard.rfilename: (12, "c" * 64), meta.rfilename: (40, None)}
          and api.calls[-1] == ("repo_info", "org/relevo", rev, True))
    refused = []
    for info in (Info("e" * 40, [shard, meta]), Info(rev, None), Info(rev, [shard, RepoSibling("lock.json")])):
        api.info = info
        try:
            st.lfs_tree(rev)
            refused.append(False)
        except RuntimeError:
            refused.append(True)
    check(ok and all(refused), "HFStore reads the tree from each file's metadata at that exact commit, and refuses "
          "another commit or a tree without metadata")
    api.stored = [LFSFileInfo(fileOid="a" * 64, filename="checkpoints/t/step_000001/__0_0.distcp", oid="0" * 40,
                              pushedAt="2026-11-29T00:00:00.000Z", size=12)]
    files = st.lfs_files()
    st.delete_lfs(f for f in files)
    check(isinstance(files, list) and api.calls[-1] == ("delete", "org/relevo", ["a" * 64], False),
          "HFStore deletes through permanently_delete_lfs_files with rewrite_history=False: no commit, the head stays")


FAKE_TRAIN = r'''"""A stand-in for scripts/train.py: saves checkpoints 1..N into save_dir as train.py lays them out, each one
only after the relay uploaded the one before (the store marks it), so the turn is the same on any machine."""
import json, os, sys, time
from pathlib import Path

save, marks, tag, steps = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
for step in range(1, steps + 1):
    d = save / f"step_{step:06d}"
    d.mkdir(parents=True)
    (d / ".metadata").write_bytes(b"the same layout")
    (d / "__0_0.distcp").write_bytes(b"weights, step %d " % step * 64)
    (d / "meta.tmp").write_text(json.dumps({"step": step, "tokens": step * 512, "tag": tag}))
    os.replace(d / "meta.tmp", d / "meta.json")      # the relay sees a checkpoint once its meta.json is there
    t = time.time()
    while step < steps and not (marks / f"indexed_{tag}_{step}").exists():
        if time.time() - t > 120:
            sys.exit(3)
        time.sleep(0.02)
'''


def test_purge_run():
    print("purge in whole turns (a stand-in for train.py saves 4 checkpoints; with keep 1, 3 rotate out)", flush=True)
    script = WORK / "fake_train.py"
    script.write_text(FAKE_TRAIN)
    for fault in ("delete", "moves"):
        st = Faulty(WORK / f"store_turn_{fault}", fault=fault)
        log = WORK / f"turn_{fault}.jsonl"
        log.write_text('{"type": "config"}\n')

        def cmd(resume, save_dir, root=st.root):
            return [sys.executable, str(script), save_dir, str(root), "t", "4"]

        r = Session(st, None, "cuenta 5", "t", WORK / f"turn-{fault}", cmd, log, lease_s=3600, renew_s=3600,
                    poll_s=0.05, keep=1).run()
        k = [x["kind"] for x in r["events"]]
        lock = json.loads(st.read(LOCK, st.head()))
        whole = (r["train_exit"] == 0 and r["lock_lost"] is None and "squash" in k and k[-1] == "release"
                 and [x["step"] for x in r["events"] if x["kind"] == "upload"] == [1, 2, 3, 4]
                 and lock["session"] == r["session"] and lock.get("released"))
        if fault == "delete":
            check(whole and k.count("purge_failed") == 3 and "purge" not in k,
                  "a purge that raises in every rotation does not stop the turn: it trains to the end, uploads every "
                  "checkpoint, squashes and releases the lock")
        else:
            moved = [x for x in r["events"] if x["kind"] == "purge_moved_head"]
            check(whole and k.count("purge") == 3 and len(moved) == 3 and all(x["adopted"] for x in moved),
                  "a purge that moves the head in every rotation: the turn adopts each new head, trains to the end, "
                  "uploads every checkpoint and releases the lock")


def make_shards():
    import test_shards_cpu as ts
    ts.WORK = WORK / "shards"
    ts.HUB = ts.WORK / "hub"
    ts.WORK.mkdir(parents=True, exist_ok=True)
    ts.make_hub()
    rec = ts.WORK / "recipe.json"
    rec.write_text(json.dumps(ts.recipe(), indent=1), encoding="utf-8")
    out = ts.WORK / "build"
    shutil.rmtree(out, ignore_errors=True)
    p = ts.run_build(["build", "--recipe", str(rec), "--tokenizer", str(ts.TOKENIZER), "--local-hub", str(ts.HUB),
                      "--out", str(out), "--shards", "10"])
    if p.returncode:
        print(p.stdout[-3000:], p.stderr[-3000:])
    return out / "manifest.json"


def train_args(manifest, out, tag):
    cfg = WORK / "tiny_64k.json"
    c = json.loads((ROOT / "configs" / "tiny_afmoe.json").read_text())
    c.update(vocab_size=65536, pad_token_id=1, bos_token_id=0)
    cfg.write_text(json.dumps(c))
    return {"config": str(cfg), "tokenizer": str(ROOT / "tokenizer" / "tokenizer.json"), "shards": str(manifest),
            "seq": 64, "micro": 2, "tokens_per_step": 512, "steps": 12, "warmup": 2, "eval_every": 6,
            "eval_windows": 2, "log_every": 1, "save_final": True, "tag": tag, "out": str(out)}


def rows(path, tag, kind):
    return [r for r in map(json.loads, open(path)) if r["tag"] == tag and r["type"] == kind] if Path(path).exists() else []


def test_echo():
    print("train.py's output, printed by the relay itself (P41)", flush=True)
    burst = "for i in range(6000):\n    print(f'line {i:05d} ' + 'x' * 90)\n"     # ~0.6 MB: ten times a pipe's buffer
    said = []

    def cmd(resume, save_dir):
        return [sys.executable, "-c", burst]

    r = Session(LocalStore(WORK / "store_echo"), None, "cuenta 6", "t", WORK / "turn-echo", cmd, WORK / "echo.jsonl",
                lease_s=3600, renew_s=3600, poll_s=0.05, say=said.append).run()
    lines = [x for x in said if x.startswith("line ")]
    check(r["train_exit"] == 0 and lines == [f"line {i:05d} " + "x" * 90 for i in range(6000)]
          and said.index(lines[-1]) < next(i for i, x in enumerate(said) if x.startswith("[relevo] squash")),
          "the relay reads the training process's output and prints every line itself, in order and before the turn's "
          "closing events: 6,000 lines (~0.6 MB), and the process never waits on a full pipe")


def test_relay():
    print("relay on the tiny model (2 processes on CPU)", flush=True)
    manifest = make_shards()
    os.environ["OMP_NUM_THREADS"] = "1"
    log = WORK / "train.jsonl"
    log.unlink(missing_ok=True)
    ref = train_args(manifest, log, "R")
    p = subprocess.run(train_command(ref, None, str(WORK / "ref_ckpt"), python=sys.executable), cwd=ROOT,
                       capture_output=True, text=True)
    if p.returncode:
        print(p.stdout[-2000:], p.stderr[-2000:])
    R = {r["step"]: r for r in rows(log, "R", "step")}
    check(p.returncode == 0 and len(R) == 12, "the reference runs 12 steps")

    store = LocalStore(WORK / "store")
    kroot = WORK / "kaggle"
    _rmtree(kroot)
    backup = KaggleBackup(["dueno/ludwig2-respaldo-a", "dueno/ludwig2-respaldo-b"], roots=[kroot], tag="tronco",
                          run=fake_kaggle(kroot))
    os.chdir(ROOT)

    def session(label, extra, use_backup=True):
        args = dict(train_args(manifest, log, "tronco"), **extra)
        cmd = lambda resume, save_dir: train_command(args, resume, save_dir, python=sys.executable)  # noqa: E731
        s = Session(store, backup if use_backup else None, label, "tronco", WORK / _slug(label), cmd, log,
                    lease_s=3600, renew_s=3600, poll_s=0.5)
        return s.run()

    from ludwig_lm.relay import _slug
    s1 = session("cuenta 1", {"save_at": [3], "pause_at_step": 6})
    ev1 = [e["kind"] for e in s1["events"]]
    check(s1["train_exit"] == 0 and ev1.count("upload") == 2 and "backup" in ev1 and "release" in ev1,
          "session 1: two uploads (step 3 while training, step 6 at the end), backup, squash, release")
    idx = json.loads(store.read(INDEX, store.head()))["checkpoints"]
    check([c["step"] for c in idx] == [3, 6], "the store's index lists steps 3 and 6")
    s2 = session("cuenta 2", {"save_at": [9]})
    check(s2["resumed_from"] == {"where": "kaggle", "step": 6}, "session 2 resumes from the backup on disk (a tie with the store)")
    check(any(e["kind"] == "in_place" for e in s2["events"]),
          "session 2 reads the backup where it is unpacked (read-only), without copying it")
    w2 = WORK / _slug("cuenta 2")
    freed = [e["what"] for e in s2["events"] if e["kind"] == "free"]
    check(not (w2 / "from_kaggle").exists() and [p.name for p in (w2 / "ckpt").glob("step_*")] == ["step_000012"]
          and "start" not in freed and "step_000009" in freed,
          "session 2 frees the disk: step 9 is gone before the backup, step 12 stays, and it copied nothing to start from")
    tr = {r["step"]: r for r in rows(log, "tronco", "step")}
    check(all(k in tr and tr[k]["ce"] == R[k]["ce"] and tr[k]["batch_sha"] == R[k]["batch_sha"] for k in range(12)),
          "steps 0–11 across two accounts equal the uninterrupted run bit for bit")
    res = rows(log, "tronco", "resume")
    chk = rows(log, "tronco", "resume_check")
    check(len(res) == 1 and res[0]["state_exact"] and chk and chk[0]["batch_exact"], "the resume is exact: state and first batch")
    idx = json.loads(store.read(INDEX, store.head()))["checkpoints"]
    check([c["step"] for c in idx] == [9, 12] and [c["by"] for c in idx] == ["cuenta 2", "cuenta 2"],
          "the store keeps the newest two checkpoints (9 and 12)")
    k2 = [e["kind"] for e in s2["events"]]
    pur = [(i, e) for i, e in enumerate(s2["events"]) if e["kind"].startswith("purge")]
    gone = [f.filename for batch in store.purged for f in batch]
    check([(e["kind"], e["step"]) for _, e in pur] == [("purge", 3), ("purge", 6)] and all(k2[i - 1] == "upload" for i, _ in pur)
          and all(e["files"] > 0 for _, e in pur) and len(store.purged) == 2 and gone
          and all(f.startswith(("checkpoints/tronco/step_000003/", "checkpoints/tronco/step_000006/")) for f in gone),
          "session 2 purges what each upload rotates out, steps 3 and 6, right after it and only their files")
    files = [p for p in json.loads((WORK / "store" / "commits.json").read_text())[-1]["tree"]]
    check(not any("step_000003" in f or "step_000006" in f for f in files) and store.history() == 2,
          "after the squash only the newest tree remains (and the release on top)")
    have = backup.copies()
    check({s: v[0] for s, v in have.items()} == {"dueno/ludwig2-respaldo-a": 6, "dueno/ludwig2-respaldo-b": 12},
          "the backups took turns: step 6 in A, step 12 in B")
    s3 = session("cuenta 3", {}, use_backup=False)
    check(s3["resumed_from"] == {"where": "hf", "step": 12} and s3["train_exit"] == 0,
          "session 3 downloads step 12 from the store and finds the run finished")
    lock = json.loads(store.read(LOCK, store.head()))
    check(lock["holder"] == "cuenta 3" and lock.get("released"), "the last session released the lock")
    logs = [f for f in json.loads((WORK / "store" / "commits.json").read_text())[-1]["tree"] if f.startswith("logs/")]
    check(logs and all("cuenta" in f for f in logs), "each session's log is in the store, named by its account label")

    # P30: the trunk restarts under a new tag in the same repository, and the first run's checkpoints stay
    args4 = dict(train_args(manifest, log, "tronco2"), steps=4, save_at=[2])
    s4 = Session(store, None, "cuenta 4", "tronco2", WORK / "cuenta-4",
                 lambda r, d: train_command(args4, r, d, python=sys.executable), log, lease_s=3600, renew_s=3600,
                 poll_s=0.5).run()
    idx = json.loads(store.read(INDEX, store.head()))["checkpoints"]
    tree = json.loads((WORK / "store" / "commits.json").read_text())[-1]["tree"]
    check(s4["resumed_from"]["where"] is None and s4["train_exit"] == 0
          and [(c["tag"], c["step"]) for c in idx] == [("tronco", 9), ("tronco", 12), ("tronco2", 2), ("tronco2", 4)],
          "a run with a new tag starts from scratch and rotates only its own checkpoints")
    check(all(c["path"] == f"checkpoints/{c['tag']}/step_{c['step']:06d}" for c in idx)
          and any(f.startswith("checkpoints/tronco/step_000012/") for f in tree),
          "each run's checkpoints live under checkpoints/<tag>/, and the first run's step 12 is still there")
    check(not any(e["kind"].startswith("purge") for e in s1["events"] + s3["events"] + s4["events"])
          and len(store.purged) == 2 and readable(store, store.head()),
          "sessions that rotate nothing out purge nothing (a new run's included), and every file of the store's "
          "tree still reads back")


def main():
    _rmtree(WORK)
    WORK.mkdir(parents=True)
    test_lock()
    test_store()
    test_backup()
    test_purge()
    test_purge_hf()
    test_purge_run()
    test_echo()
    test_relay()
    print("\nPASS" if not FAILS else f"\nFAIL ({len(FAILS)}):\n  " + "\n  ".join(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
