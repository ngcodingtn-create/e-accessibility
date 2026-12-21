"""Enregistre des clips d'AUTRES personnes pour avoir un vrai jeu de validation / test (ou d'entraînement).

    python record_clips.py --split test --signer amine
    python record_clips.py --split recordings --signer sara --reps 3

Pour chaque signe de la liste : ESPACE = démarrer, ESPACE = arrêter et sauvegarder, N = passer, Q = quitter.
Fichiers : data/<split>/<label arabe>/<signer>_<n>.mp4
Liste des signes : --labels-file (un label par ligne) ou, par défaut, les classes du dernier cache train.
"""
import argparse
import os
import shutil
import tempfile
from pathlib import Path

import cv2

from tsl import config as C
from tsl.data_io import load_cache
from tsl.textdraw import ArabicText

DIRS = {"recordings": C.RECORDINGS_DIR, "val": C.VAL_DIR, "test": C.TEST_DIR}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=list(DIRS))
    ap.add_argument("--signer", required=True, help="nom court du signeur (sert au nom de fichier)")
    ap.add_argument("--reps", type=int, default=1, help="répétitions par signe")
    ap.add_argument("--labels-file", default=None)
    ap.add_argument("--only", nargs="*", default=None, help="ne faire que ces labels")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--font", default=None)
    a = ap.parse_args()

    if a.labels_file:
        labels = [l.strip() for l in Path(a.labels_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        seen = {}
        for it in load_cache("train"):
            seen.setdefault(it["label"], it.get("display") or it["label"])
        labels = list(seen)
    if a.only:
        labels = [l for l in labels if l in a.only]

    cap = cv2.VideoCapture(a.camera)
    txt = ArabicText(a.font, 40)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    for label in labels:
        folder = DIRS[a.split] / label.replace(" ", "_")
        folder.mkdir(parents=True, exist_ok=True)
        for rep in range(a.reps):
            recording, frames, skip = False, [], False
            while True:
                ok, fr = cap.read()
                if not ok:
                    return
                if recording:
                    frames.append(fr.copy())
                view = cv2.flip(fr, 1)
                cv2.rectangle(view, (0, 0), (view.shape[1], 70), (0, 0, 0), -1)
                txt.draw(view, label, (view.shape[1] // 2, 8), (255, 255, 255))
                msg = "ESPACE = arreter/sauver" if recording else f"ESPACE = demarrer ({rep + 1}/{a.reps})  N = passer  Q = quitter"
                cv2.putText(view, msg, (10, view.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 0, 255) if recording else (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow("record_clips", view)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    return
                if k == ord("n") and not recording:
                    skip = True
                    break
                if k == 32:
                    if not recording:
                        recording, frames = True, []
                    else:
                        break
            if skip or not frames:
                continue
            n = len(list(folder.glob(f"{a.signer}_*.mp4"))) + 1
            tmp = os.path.join(tempfile.mkdtemp(), "c.mp4")          # écriture via chemin ASCII (Windows)
            h, w = frames[0].shape[:2]
            vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            for f in frames:
                vw.write(f)
            vw.release()
            shutil.move(tmp, str(folder / f"{a.signer}_{n}.mp4"))
            print(f"sauvé : {folder.name}/{a.signer}_{n}.mp4  ({len(frames)} images)")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
