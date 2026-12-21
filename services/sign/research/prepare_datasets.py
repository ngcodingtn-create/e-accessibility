#!/usr/bin/env python3
"""
Convert every sign-language dataset into one common layout, straight from the zips.

    datasets/<dataset>/videos/<video_id>.mp4     H.264, shorter side <= 480 px, 25 fps, no audio
    datasets/metadata.csv                        one row per video (see COLUMNS)

Videos are read from the zips one at a time and re-encoded, so the full datasets never
need to be unzipped (they would not fit on disk). Originals are left untouched.
The script is resumable: finished videos are skipped.

    python prepare_datasets.py                 # all datasets
    python prepare_datasets.py slovo autsl     # only some
    python prepare_datasets.py --limit 20      # a few videos per dataset, for testing
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "datasets"
HOME = Path.home()

SOURCES = {
    "asl_citizen": HOME / "Downloads" / "ASL_Citizen.zip",
    "slovo": HOME / "Downloads" / "slovo.zip",
    "include": HOME / "Documents" / "datasets" / "INCLUDE",      # folder of category zips
    "tunsl_soosl": HOME / "Documents" / "signs",                 # plain folder of mp4 + checkpoint.json
}

COLUMNS = ["dataset", "video_id", "path", "sign", "gloss", "signer", "split", "source"]
VIDEO_EXTS = (".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v")
SHORT_SIDE, FPS, CRF = 480, 25, 23


def safe_id(text):
    return re.sub(r"[^\w\-.]+", "_", text, flags=re.UNICODE).strip("_.") or "video"


# ---------- per-dataset listings: each yields dict(video_id, sign, gloss, signer, split, zip, member | file) ----------
def list_asl_citizen(zpath):
    with zipfile.ZipFile(zpath) as z:
        members = {Path(n).name: n for n in z.namelist() if n.lower().endswith(".mp4")}
        for split in ("train", "val", "test"):
            rows = csv.DictReader(z.read(f"ASL_Citizen/splits/{split}.csv").decode("utf-8").splitlines())
            for r in rows:
                member = members.get(r["Video file"])
                if member is None:
                    continue
                yield dict(video_id=safe_id(Path(r["Video file"]).stem), sign=r["Gloss"], gloss=r["Gloss"],
                           signer=r["Participant ID"], split=split, zip=str(zpath), member=member)


def list_slovo(zpath):
    with zipfile.ZipFile(zpath) as z:
        members = {Path(n).stem: n for n in z.namelist() if n.lower().endswith(".mp4")}
        rows = csv.DictReader(z.read("annotations.csv").decode("utf-8").splitlines(), delimiter="\t")
        for r in rows:
            member = members.get(r["attachment_id"])
            if member is None:
                continue
            yield dict(video_id=safe_id(r["attachment_id"]), sign=r["text"], gloss=r["text"],
                       signer=r["user_id"], split="train" if r["train"] == "True" else "test",
                       zip=str(zpath), member=member)


def list_include(folder):
    for zpath in sorted(Path(folder).glob("*.zip")):
        with zipfile.ZipFile(zpath) as z:
            for n in z.namelist():
                parts = Path(n).parts
                if not n.lower().endswith(VIDEO_EXTS) or len(parts) < 3:
                    continue
                category, sign_dir = parts[0], parts[1]
                word = re.sub(r"^\d+\.\s*", "", sign_dir).strip()        # "61. Summer" -> "Summer"
                yield dict(video_id=safe_id(f"{category}_{sign_dir}_{Path(n).stem}"), sign=word, gloss=word,
                           signer="unknown", split="", zip=str(zpath), member=n)


def list_tunsl_soosl(folder):
    folder = Path(folder)
    ck = folder / "checkpoint.json"
    labels = {w["id"]: w["label"] for w in json.loads(ck.read_text("utf-8"))["words"]} if ck.exists() else {}
    for f in sorted(folder.glob("*.mp4")):
        sign_id = f.stem.rsplit("_", 1)[-1]
        yield dict(video_id=safe_id(sign_id), sign=sign_id, gloss=labels.get(sign_id, ""),
                   signer="soosl", split="", file=str(f))


LISTERS = {"asl_citizen": list_asl_citizen, "slovo": list_slovo,
           "include": list_include, "tunsl_soosl": list_tunsl_soosl}


# ---------- conversion ----------
def transcode(src, dst):
    vf = (f"scale='if(lt(iw,ih),min({SHORT_SIDE},iw),-2)':'if(lt(iw,ih),-2,min({SHORT_SIDE},ih))',"
          f"fps={FPS}")
    tmp = dst.with_suffix(".part.mp4")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-an",
                    "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", str(CRF),
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "1", str(tmp)],
                   check=True, capture_output=True, timeout=600)
    tmp.rename(dst)


_ZIPS = {}      # per worker process: opening a zip with 83k entries is slow, so keep it open


def convert_one(item, dst, tmp_root):
    if dst.exists():
        return None
    if "file" in item:
        transcode(Path(item["file"]), dst)
        return None
    z = _ZIPS.get(item["zip"]) or _ZIPS.setdefault(item["zip"], zipfile.ZipFile(item["zip"]))
    with tempfile.TemporaryDirectory(dir=tmp_root) as td:
        src = Path(td) / ("in" + Path(item["member"]).suffix.lower())
        with z.open(item["member"]) as fin, open(src, "wb") as fout:
            shutil.copyfileobj(fin, fout, 1 << 20)
        transcode(src, dst)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=list(SOURCES))
    ap.add_argument("--limit", type=int, default=0, help="videos per dataset (testing)")
    ap.add_argument("--workers", type=int, default=max(os.cpu_count() - 2, 1))
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    tmp_root = OUT / ".tmp"
    tmp_root.mkdir(exist_ok=True)
    meta_path = OUT / "metadata.csv"
    existing = []
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as fh:
            existing = [r for r in csv.DictReader(fh) if r["dataset"] not in args.datasets]

    rows, jobs = [], []
    for ds in args.datasets:
        src = SOURCES[ds]
        if not src.exists():
            print(f"[{ds}] source not found, skipped: {src}")
            continue
        vid_dir = OUT / ds / "videos"
        vid_dir.mkdir(parents=True, exist_ok=True)
        seen = set()
        items = []
        for item in LISTERS[ds](src):
            if item["video_id"] in seen:                     # keep ids unique within a dataset
                item["video_id"] += f"_{len(seen)}"
            seen.add(item["video_id"])
            items.append(item)
            if args.limit and len(items) >= args.limit:
                break
        print(f"[{ds}] {len(items)} videos")
        for item in items:
            dst = vid_dir / f"{item['video_id']}.mp4"
            source = item.get("file") or f"{item['zip']}:{item['member']}"
            rows.append(dict(dataset=ds, video_id=item["video_id"], path=str(dst.relative_to(OUT)),
                             sign=item["sign"], gloss=item["gloss"], signer=item["signer"],
                             split=item["split"], source=source))
            if not dst.exists():
                jobs.append((item, dst))

    print(f"{len(jobs)} videos to convert with {args.workers} workers")
    failed = set()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(convert_one, item, dst, tmp_root): dst for item, dst in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
            except Exception as e:
                failed.add(str(futures[fut].relative_to(OUT)))
                print(f"  FAILED {futures[fut].name}: {type(e).__name__}: {str(e)[:200]}")
            if i % 500 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} converted", flush=True)

    rows = [r for r in rows if r["path"] not in failed]
    with open(meta_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(existing + rows)
    shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"metadata: {meta_path} ({len(existing) + len(rows)} rows), failed: {len(failed)}")


if __name__ == "__main__":
    main()
