"""Vidéos -> keypoints MediaPipe -> séquences normalisées et découpées (cache/*.pkl).

    python extract.py                          # train : data/videos + data/recordings
    python extract.py --splits train val test  # tout ce qui existe
    python extract.py --pixel-variants 3       # +3 variantes "pixels" par vidéo (luminosité, zoom, rotation, flou)
"""
import argparse
import hashlib
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from tsl import config as C
from tsl.data_io import collect, save_cache
from tsl.features import SL_FACE, SL_LH, SL_RH, FrameExtractor, normalize_sequence, fill_gaps
from tsl.segmenter import activity_mask, trim_bounds


def pixel_params(rng):
    return dict(angle=rng.uniform(-6, 6), zoom=rng.uniform(0.9, 1.15), tx=rng.uniform(-0.04, 0.04),
                ty=rng.uniform(-0.04, 0.04), alpha=rng.uniform(0.75, 1.25), beta=rng.uniform(-25, 25),
                blur=int(rng.choice([0, 0, 3, 5])))


def apply_pixel(frame, p):
    h, w = frame.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), p["angle"], p["zoom"])
    M[:, 2] += (p["tx"] * w, p["ty"] * h)
    f = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    f = cv2.convertScaleAbs(f, alpha=p["alpha"], beta=p["beta"])
    if p["blur"]:
        f = cv2.GaussianBlur(f, (p["blur"], p["blur"]), 0)
    return f


def run_video(path, complexity, pix=None):
    """Renvoie (raw (T,P,2) en pixels, fps). Copie vers un chemin ASCII : OpenCV/Windows lit mal les noms arabes."""
    tmp = tempfile.mkdtemp()
    dst = os.path.join(tmp, "v" + Path(path).suffix.lower())
    shutil.copyfile(path, dst)
    cap = cv2.VideoCapture(dst)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    ext = FrameExtractor(complexity=complexity)
    frames = []
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            s = C.MAX_SIDE / max(fr.shape[:2])
            if s < 1:
                fr = cv2.resize(fr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            if pix:
                fr = apply_pixel(fr, pix)
            frames.append(ext.process(fr))
    finally:
        cap.release()
        ext.close()
        shutil.rmtree(tmp, ignore_errors=True)
    return (np.stack(frames) if frames else None), fps


def process(item, complexity, pix, tag):
    raw, fps = run_video(item["path"], complexity, pix)
    if raw is None:
        return None, "vidéo illisible"
    norm = normalize_sequence(raw)
    if norm is None:
        return None, "épaules non détectées (signeur pas visible jusqu'aux épaules ?)"
    seq = fill_gaps(norm)
    mask = activity_mask(seq)
    a, b, found = trim_bounds(mask)
    hand = float((~np.isnan(seq[:, SL_LH.start, 0]) | ~np.isnan(seq[:, SL_RH.start, 0])).mean())
    face = float((~np.isnan(seq[:, SL_FACE.start, 0])).mean())
    out = dict(item, seq=seq[a:b].copy(), tag=tag, n_frames=len(seq), fps=fps, trim=(a, b),
               trim_found=found, hand_ratio=hand, face_ratio=face)
    return out, None


def _job(args):
    """Un travail = (vidéo, variante). Résultat sauvegardé dans cache/parts/ (reprise après arrêt)."""
    it, complexity, v, seed, part = args
    if os.path.exists(part):
        with open(part, "rb") as f:
            return pickle.load(f), True
    pix = None if v == 0 else pixel_params(np.random.default_rng(seed))
    try:
        res, err = process(it, complexity, pix, v)
    except Exception as e:  # noqa: BLE001
        res, err = None, f"exception: {e!r}"
    payload = (res, err)
    tmp = part + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(payload, f)
    os.replace(tmp, part)
    return payload, False


def _bar(done, total, t0, cached, width=30):
    el = time.time() - t0
    fresh = max(done - cached, 0)
    rate = fresh / el if el > 0 else 0
    eta = (total - done) / rate if rate > 0 else 0
    fill = int(width * done / total)
    return (f"\r[{'#' * fill}{'.' * (width - fill)}] {done}/{total} ({done / total:5.1%}) "
            f"| {el / 60:5.1f} min | ETA {eta / 60:5.1f} min   ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train"], choices=["train", "val", "test"])
    ap.add_argument("--videos-dir", default=None, help="dossier SooSL (défaut : data/videos)")
    ap.add_argument("--pixel-variants", type=int, default=0, help="variantes pixels par vidéo (train seulement)")
    ap.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2])
    ap.add_argument("--limit", type=int, default=0, help="n'extraire que N vidéos (test rapide)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4),
                    help="processus MediaPipe en parallèle")
    ap.add_argument("--fresh", action="store_true", help="ignore les checkpoints (cache/parts) et recommence")
    a = ap.parse_args()
    C.REPORTS_DIR.mkdir(exist_ok=True, parents=True)

    for split in a.splits:
        todo, unlabeled = collect(split, a.videos_dir)
        if a.limit:
            todo = todo[: a.limit]
        if not todo:
            print(f"[{split}] aucune vidéo trouvée — rien à faire.")
            continue
        parts = C.CACHE_DIR / "parts" / split
        if a.fresh and parts.exists():
            shutil.rmtree(parts)
        parts.mkdir(parents=True, exist_ok=True)
        n_var = 1 + (a.pixel_variants if split == "train" else 0)
        jobs = []
        for k, it in enumerate(todo):
            h = hashlib.md5(f"{it['path']}|{a.complexity}".encode()).hexdigest()[:12]
            for v in range(n_var):
                seed = a.seed * 1_000_003 + k * 101 + v
                jobs.append((it, a.complexity, v, seed, str(parts / f"{h}_v{v}_s{a.seed}.pkl")))
        print(f"\n=== {split} : {len(todo)} vidéos x {n_var} = {len(jobs)} travaux | {a.workers} workers ===",
              flush=True)

        results, t0, cached, done = {}, time.time(), 0, 0
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_quiet) as ex:
            futs = {ex.submit(_job, j): j for j in jobs}
            for fu in as_completed(futs):
                j = futs[fu]
                (res, err), was_cached = fu.result()
                cached += was_cached
                done += 1
                results[j[4]] = (j[0], j[2], res, err)
                if res is not None and j[2] == 0 and not was_cached:
                    name = Path(j[0]["path"]).name[:40]
                    print(f"\r  {name:40s} {res['n_frames']:4d} img -> {len(res['seq']):3d} | "
                          f"mains {res['hand_ratio']:.0%} visage {res['face_ratio']:.0%}" + " " * 20)
                elif err:
                    print(f"\r  {Path(j[0]['path']).name[:40]}  ERREUR: {err}" + " " * 20)
                sys.stdout.write(_bar(done, len(jobs), t0, cached))
                sys.stdout.flush()
        print()

        out, issues = [], []
        for j in jobs:
            it, v, res, err = results[j[4]]
            if res is None:
                if v == 0:
                    issues.append((it["path"], err))
                continue
            out.append(res)
            if v == 0:
                if res["hand_ratio"] < 0.3:
                    issues.append((it["path"], f"mains détectées {res['hand_ratio']:.0%}"))
                if not res["trim_found"]:
                    issues.append((it["path"], "aucun geste actif détecté"))
        save_cache(split, out)
        print(f"[{split}] {len(out)} séquences sauvegardées  ({time.time() - t0:.0f}s, {cached} depuis checkpoint)"
              f"  -> cache/{split}.pkl")
        if issues:
            rep = C.REPORTS_DIR / f"extract_issues_{split}.txt"
            rep.write_text("\n".join(f"{p}\t{e}" for p, e in issues), encoding="utf-8")
            print(f"[!] {len(issues)} points à vérifier -> {rep}")


def _quiet():
    """Coupe les logs C++ de MediaPipe/TFLite et limite les threads par processus."""
    os.environ["GLOG_minloglevel"] = "2"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    cv2.setNumThreads(1)
    try:
        fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(fd, 2)
    except OSError:
        pass


if __name__ == "__main__":
    main()
