#!/usr/bin/env python3
"""
Download every file of a Zenodo record, one after another, resuming on failure.

    python download_zenodo.py                     # INCLUDE (record 4010759) -> ~/Documents/datasets/INCLUDE
    python download_zenodo.py 4010759 /some/dir   # any record, any folder
    python download_zenodo.py --list              # only show the files

- A partial file is kept as <name>.part and resumed with an HTTP Range request.
- Each finished file is checked against Zenodo's MD5; a bad file is deleted and downloaded again.
- Files already complete are skipped, so the script can be re-run any time.
"""
import hashlib
import sys
import time
from pathlib import Path

import requests

RECORD = "4010759"
OUT_DIR = Path.home() / "Documents" / "datasets" / "INCLUDE"
MAX_RETRIES = 50          # per file
CHUNK = 1 << 20           # 1 MB


def list_files(record):
    r = requests.get(f"https://zenodo.org/api/records/{record}", timeout=60)
    r.raise_for_status()
    files = []
    for f in r.json()["files"]:
        algo, _, digest = f.get("checksum", "").partition(":")
        files.append({"name": f["key"], "size": f["size"], "url": f["links"]["self"],
                      "md5": digest if algo == "md5" else None})
    return files


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def download(f, out_dir):
    dest = out_dir / f["name"]
    part = dest.with_name(dest.name + ".part")
    if dest.exists() and dest.stat().st_size == f["size"]:
        print(f"  already done: {f['name']}")
        return True

    for attempt in range(1, MAX_RETRIES + 1):
        have = part.stat().st_size if part.exists() else 0
        if have > f["size"]:
            part.unlink(); have = 0
        try:
            if have < f["size"]:
                headers = {"Range": f"bytes={have}-"} if have else {}
                with requests.get(f["url"], headers=headers, stream=True, timeout=(30, 120)) as r:
                    if have and r.status_code != 206:      # server ignored Range: start over
                        have = 0
                    r.raise_for_status()
                    with open(part, "ab" if have else "wb") as fh:
                        last = time.time()
                        for block in r.iter_content(CHUNK):
                            fh.write(block); have += len(block)
                            if time.time() - last > 2:
                                print(f"\r  {f['name']}: {human(have)} / {human(f['size'])} "
                                      f"({100 * have / f['size']:.1f}%)", end="", flush=True)
                                last = time.time()
                print()
            if part.stat().st_size != f["size"]:
                raise IOError(f"incomplete: {part.stat().st_size} of {f['size']} bytes")
            if f["md5"] and md5_of(part) != f["md5"]:
                part.unlink()
                raise IOError("MD5 mismatch, file deleted")
            part.rename(dest)
            print(f"  done: {f['name']}")
            return True
        except (requests.RequestException, IOError) as e:
            wait = min(5 * attempt, 60)
            print(f"\n  attempt {attempt} failed ({e}); retrying in {wait}s")
            time.sleep(wait)
    print(f"  GAVE UP on {f['name']} after {MAX_RETRIES} attempts")
    return False


def main():
    args = [a for a in sys.argv[1:] if a != "--list"]
    record = args[0] if args else RECORD
    out_dir = Path(args[1]).expanduser() if len(args) > 1 else OUT_DIR
    files = list_files(record)
    print(f"Record {record}: {len(files)} files, {human(sum(f['size'] for f in files))} total")
    for f in files:
        print(f"  {f['name']:40s} {human(f['size'])}")
    if "--list" in sys.argv:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    try:
        for i, f in enumerate(files, 1):
            print(f"[{i}/{len(files)}] {f['name']}")
            if not download(f, out_dir):
                failed.append(f["name"])
    except KeyboardInterrupt:
        print("\nStopped. Re-run to resume.")
        return
    print(f"Finished in {out_dir}. Failed: {failed or 'none'}")


if __name__ == "__main__":
    main()
