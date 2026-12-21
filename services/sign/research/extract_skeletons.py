"""Fast, parallel, resumable skeleton extraction for sign_skeleton_cvae.ipynb.

Same output as the notebook's cell 12:  skeletons/<dataset>/<video_id>.npz
    kp (T, 59, 3) float32 | present (T, 3) bool [pose, left hand, right hand] | fps (of the stored frames)

Why it is fast (notebook: ~200 s/video, single process):
  * N worker processes, each builds the MediaPipe landmarkers ONCE (not once per video)
  * pose_landmarker_lite instead of full (same 33 points)
  * --stride 2: every 2nd frame (12.5 fps); clips are resampled to 64 frames afterwards anyway
  * hand detection skipped while both wrists rest below the hips (no signing happening)
  * --max-per-sign: keep up to N videos per sign, picking DIFFERENT signers first (what the cVAE pairs need)
  * --budget-min: stops submitting new videos when the time budget is used; re-run to continue

    .venv/bin/python extract_skeletons.py --workers 18 --budget-min 20
    .venv/bin/python extract_skeletons.py --datasets slovo --max-per-sign 0      # everything for one dataset
"""
import argparse
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
N_POSE, N_HAND = 17, 21
N_PTS = N_POSE + 2 * N_HAND
L_HAND = slice(N_POSE, N_POSE + N_HAND)
R_HAND = slice(N_POSE + N_HAND, N_PTS)
L_WRIST, R_WRIST, L_HIP, R_HIP = 15, 16, 23, 24

_W = {}   # per-worker state


NVIDIA_EGL = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"


def _init(models_dir, pose_file, quiet, counter=None, pin=False, gpu_workers=0):
    os.environ["GLOG_minloglevel"] = "2"
    k = 0
    if counter is not None:
        with counter.get_lock():
            k = counter.value
            counter.value += 1
    use_gpu = k < gpu_workers
    if use_gpu and os.path.exists(NVIDIA_EGL):   # MediaPipe GPU = OpenGL ES : force the NVIDIA driver
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = NVIDIA_EGL
    if pin and not use_gpu:
        cores = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cores[k % len(cores)]})
    if quiet:
        fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(fd, 2)
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    cv2.setNumThreads(1)
    _W["cv2"], _W["mp"] = cv2, mp
    dlg = BaseOptions.Delegate.GPU if use_gpu else BaseOptions.Delegate.CPU
    _W["hand"] = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(Path(models_dir) / "hand.task"), delegate=dlg),
        running_mode=vision.RunningMode.VIDEO, num_hands=2, min_hand_detection_confidence=0.4,
        min_hand_presence_confidence=0.4, min_tracking_confidence=0.4))
    _W["pose"] = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(Path(models_dir) / pose_file), delegate=dlg),
        running_mode=vision.RunningMode.VIDEO, num_poses=1))
    _W["ts"] = 0          # timestamps must increase across ALL videos of this worker


def _extract(job):
    path, out, stride, side, skip_idle = job
    if os.path.exists(out):
        return out, "cached", 0
    cv2, mp = _W["cv2"], _W["mp"]
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    kps, present, i = [], [], 0
    _W["ts"] += 10_000                                    # gap between videos -> trackers restart cleanly
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            i += 1
            if (i - 1) % stride:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            h, w = frame.shape[:2]
            if side and max(h, w) > side:
                s = side / max(h, w)
                frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                h, w = frame.shape[:2]
            aspect = w / h
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            _W["ts"] += int(round(1000 * stride / fps))
            ts = _W["ts"]
            kp = np.zeros((N_PTS, 3), np.float32)
            pres = np.zeros(3, bool)
            res = _W["pose"].detect_for_video(image, ts)
            idle = False
            if res.pose_landmarks:
                lms = res.pose_landmarks[0]
                kp[:N_POSE] = [(l.x * aspect, l.y, l.z * aspect) for l in lms[:N_POSE]]
                pres[0] = True
                hip_y = min(lms[L_HIP].y, lms[R_HIP].y)
                idle = skip_idle and lms[L_WRIST].y > hip_y and lms[R_WRIST].y > hip_y
            if not idle:
                hres = _W["hand"].detect_for_video(image, ts)
                for lms in hres.hand_landmarks:
                    pts = np.array([(l.x * aspect, l.y, l.z * aspect) for l in lms], np.float32)
                    if pres[0]:
                        is_left = (np.linalg.norm(pts[0, :2] - kp[L_WRIST, :2])
                                   < np.linalg.norm(pts[0, :2] - kp[R_WRIST, :2]))
                    else:
                        is_left = pts[0, 0] > aspect / 2
                    slot, k = (L_HAND, 1) if is_left else (R_HAND, 2)
                    if not pres[k]:
                        kp[slot] = pts
                        pres[k] = True
            kps.append(kp)
            present.append(pres)
    finally:
        cap.release()
    kp = np.stack(kps) if kps else np.zeros((0, N_PTS, 3), np.float32)
    pr = np.stack(present) if present else np.zeros((0, 3), bool)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, kp=kp, present=pr, fps=np.float32(fps / stride))
    os.replace(tmp, out)
    return out, "ok", len(kp)


def select(meta, datasets, max_per_sign, seed=0):
    """Up to max_per_sign videos per (dataset, sign), one per signer first (round-robin over signers)."""
    meta = meta[meta.dataset.isin(datasets)]
    if not max_per_sign:
        return meta
    rng = np.random.default_rng(seed)
    keep = []
    for (ds, _), g in meta.groupby(["dataset", "sign"], sort=False):
        if ds == "tunsl_soosl":
            keep.extend(g.index)
            continue
        g = g.sample(frac=1, random_state=int(rng.integers(1 << 31)))
        rank = g.groupby("signer").cumcount()          # 0 = first video of that signer
        keep.extend(g.assign(r=rank).sort_values("r").index[:max_per_sign])
    return meta.loc[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["tunsl_soosl", "slovo", "asl_citizen"],
                    help="INCLUDE has a single signer -> no cross-signer pairs; add it for pretraining only")
    ap.add_argument("--max-per-sign", type=int, default=2, help="signers per sign (0 = all videos)")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--stride", type=int, default=3, help="keep every Nth frame")
    ap.add_argument("--side", type=int, default=0, help="resize longest side (0 = keep)")
    ap.add_argument("--pose", default="pose_lite.task", help="pose_lite.task | pose.task")
    ap.add_argument("--no-skip-idle", action="store_true", help="always run hand detection")
    ap.add_argument("--budget-min", type=float, default=0, help="stop submitting after N minutes (0 = no limit)")
    ap.add_argument("--pin", action="store_true", help="pin each CPU worker to one core")
    ap.add_argument("--gpu-workers", type=int, default=0, help="workers using the NVIDIA GPU (rest on CPU)")
    ap.add_argument("--out-root", default=str(ROOT / "skeletons"))
    ap.add_argument("--limit", type=int, default=0, help="only N videos (benchmark)")
    ap.add_argument("--min-dur", type=float, default=0.4)
    ap.add_argument("--max-dur", type=float, default=12.0)
    a = ap.parse_args()

    meta = pd.read_csv(ROOT / "datasets" / "metadata.csv", dtype=str, keep_default_na=False)
    meta = meta[~((meta.dataset == "slovo") & (meta.sign == "no_event"))]
    sel = select(meta, a.datasets, a.max_per_sign)
    # TunSL first (small, always needed), then interleave datasets so a budget stop leaves a balanced set
    # order: TunSL, then the 1st signer of every sign, then the 2nd, ... (a budget stop keeps pairs balanced)
    sel = sel.assign(_r=sel.groupby(["dataset", "sign"]).cumcount(), _t=(sel.dataset != "tunsl_soosl"),
                     _o=sel.groupby("dataset").cumcount())
    sel = sel.sort_values(["_t", "_r", "_o"], kind="stable")
    jobs = []
    for r in sel.itertuples():
        out = Path(a.out_root) / r.dataset / (Path(r.path).stem + ".npz")
        jobs.append((str(ROOT / "datasets" / r.path), str(out), a.stride, a.side, not a.no_skip_idle))
    todo = [j for j in jobs if not os.path.exists(j[1])]
    if a.limit:
        todo = todo[:a.limit]
    print(f"selected {len(jobs)} videos ({sel.dataset.value_counts().to_dict()}) | already done {len(jobs) - len(todo)}"
          f" | to do {len(todo)} | {a.workers} workers, stride {a.stride}, {a.pose}", flush=True)

    t0, done, frames, errors = time.time(), 0, 0, 0
    deadline = t0 + a.budget_min * 60 if a.budget_min else float("inf")
    it = iter(todo)
    import multiprocessing as mpc
    counter = mpc.Value("i", 0)
    with ProcessPoolExecutor(a.workers, initializer=_init,
                             initargs=(ROOT / "mediapipe_models", a.pose, True, counter, a.pin, a.gpu_workers)) as ex:
        pending = set()
        for _ in range(a.workers * 3):
            j = next(it, None)
            if j:
                pending.add(ex.submit(_extract, j))
        while pending:
            fin, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in fin:
                try:
                    _, _, n = f.result()
                    frames += n
                except Exception as e:  # noqa: BLE001
                    errors += 1
                    print(f"\n[error] {e!r}"[:200], flush=True)
                done += 1
                if time.time() < deadline:
                    j = next(it, None)
                    if j:
                        pending.add(ex.submit(_extract, j))
            el = time.time() - t0
            rate = done / el
            left = (len(todo) - done) / rate if rate else 0
            bar = int(30 * done / max(len(todo), 1))
            sys.stdout.write(f"\r[{'#' * bar}{'.' * (30 - bar)}] {done}/{len(todo)} | {rate:5.1f} vid/s "
                             f"{frames / el:6.0f} fr/s | {el / 60:5.1f} min | ETA {left / 60:6.1f} min | err {errors}  ")
            sys.stdout.flush()
    stopped = len(todo) - done
    print(f"\ndone {done} in {(time.time() - t0) / 60:.1f} min" +
          (f" | budget reached, {stopped} left -> run again to continue" if stopped else ""))


if __name__ == "__main__":
    main()
