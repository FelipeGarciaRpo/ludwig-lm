"""Extracts a Kaggle backup zip into a new, empty directory, checking each member's CRC-32 as it is read (zipfile
raises BadZipFile on a mismatch) and writing SHA256SUMS with every file's size and SHA-256.
usage: python -I hito_extraer.py <archive.zip> <new empty dir>"""
import hashlib
import sys
import time
import zipfile
from pathlib import Path, PurePosixPath

src, dest = Path(sys.argv[1]), Path(sys.argv[2])
dest.mkdir(parents=True, exist_ok=False)          # never into a directory that already has something
z = zipfile.ZipFile(src)
lines, t0 = [], time.time()
for info in z.infolist():
    name = PurePosixPath(info.filename)
    if info.is_dir():
        continue
    if name.is_absolute() or ".." in name.parts:
        raise SystemExit(f"refusing a member outside the directory: {info.filename}")
    out = dest.joinpath(*name.parts)
    out.parent.mkdir(parents=True, exist_ok=True)
    h, n = hashlib.sha256(), 0
    with z.open(info) as f, open(out, "wb") as g:
        while True:
            chunk = f.read(16 << 20)
            if not chunk:
                break
            h.update(chunk)
            g.write(chunk)
            n += len(chunk)
    if n != info.file_size or out.stat().st_size != info.file_size:
        raise SystemExit(f"size mismatch for {info.filename}: zip {info.file_size}, read {n}, on disk {out.stat().st_size}")
    lines.append(f"{h.hexdigest()}  {n}  {info.filename}")
    print(f"ok  CRC-32 {info.CRC:08x}  {n:>14,} bytes  sha256 {h.hexdigest()[:16]}…  {info.filename}  "
          f"({time.time() - t0:.0f} s)", flush=True)
(dest / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"{len(lines)} files, {sum(int(l.split()[1]) for l in lines):,} bytes, {time.time() - t0:.0f} s")
