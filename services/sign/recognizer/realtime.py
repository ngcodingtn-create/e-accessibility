"""Webcam -> détection de chaque signe -> sous-titres (mot après mot).

    python realtime.py                              # webcam 0
    python realtime.py --source video_test.mp4      # tester sur un fichier
    python realtime.py --conf 0.6 --margin 0.15     # réglages d'affichage

Touches : ESPACE commencer/terminer une phrase (lue à la fin) | RETOUR retirer le dernier mot
          1/2/3 ou clic = ajouter ce candidat | S relire | C effacer | M voix on/off | D squelette | Q quitter
Voix : chaque mot accepté est prononcé par VoxCPM (modèle tunisien). Pré-calcul conseillé (une fois) :
    ~/Documents/Ayhem/ai/TTS/voxcpm-env/bin/python tts_server.py --build
Chaîne : image -> MediaPipe -> activité des mains -> Segmenter (buffer + début/fin) -> modèle -> filtre de confiance
"""
import argparse
import time

import cv2
import numpy as np

from tsl import config as C
from tsl.features import FrameExtractor, OnlineNormalizer, prepare_sequence
from tsl.infer import load_model, predict_proba
from tsl.segmenter import Segmenter, frame_active
from tsl.speech import Speaker
from tsl.ui import HUD, render


WIN = "Tounes Sign AI"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(C.MODELS_DIR / "sign_gru.pt"))
    ap.add_argument("--source", default="0", help="index de caméra (0, 1...) ou chemin d'une vidéo")
    ap.add_argument("--conf", type=float, default=0.0, help="probabilité minimale pour afficher un mot")
    ap.add_argument("--margin", type=float, default=0.0, help="écart minimal entre le 1er et le 2e candidat")
    ap.add_argument("--cooldown", type=float, default=1.0, help="s : ignore le même mot répété juste après")
    ap.add_argument("--clear-after", type=float, default=6.0, help="s sans signe -> efface les sous-titres")
    ap.add_argument("--max-words", type=int, default=6)
    ap.add_argument("--end-wait", type=int, default=C.END_WAIT)
    ap.add_argument("--pre", type=int, default=C.PRE)
    ap.add_argument("--no-mirror", action="store_true", help="n'inverse pas l'aperçu (par défaut : effet miroir)")
    ap.add_argument("--font", default=None, help="police .ttf avec l'arabe")
    ap.add_argument("--out", default=None, help="enregistre la vidéo annotée (ex. demo.mp4)")
    ap.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2])
    ap.add_argument("--tts", default="auto", choices=["auto", "cache", "off"],
                    help="auto = mots pré-calculés + VoxCPM pour le reste ; cache = pré-calculés seulement")
    ap.add_argument("--tts-ref", default=None, help="voix de référence .wav pour VoxCPM (ta voix par ex.)")
    ap.add_argument("--width", type=int, default=1280, help="largeur de la fenêtre d'affichage")
    a = ap.parse_args()

    model, ck = load_model(a.model)
    names = dict(zip(ck["labels"], ck["display"]))
    ext = FrameExtractor(complexity=a.complexity)
    norm = OnlineNormalizer()
    seg = Segmenter(pre=a.pre, end_wait=a.end_wait)
    hud = HUD(a.font)
    voice = Speaker(a.tts, ref=a.tts_ref)
    hint = "Espace phrase · Retour annuler · 1-2-3 ajouter · S relire · C effacer · M voix · D squelette · Q quitter"
    phrase, phrase_end_t = "idle", 0.0          # idle | rec | speaking
    clicks, btns = [], {}

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))
    flash_t, last_reject = 0.0, ""

    src = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la source : {a.source}")
    writer, draw = None, True
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WIN, on_mouse)
    words, last_t, last_word, last_word_t = [], time.time(), None, 0.0

    def add_word(word):
        nonlocal words, last_t, flash_t, last_reject
        words.append(word)
        if phrase != "rec":
            words = words[-a.max_words:]
            voice.say(word)                            # hors phrase : chaque mot est prononcé
        print(f"[mot] {word}", flush=True)
        last_t = flash_t = time.time()
        last_reject = ""
    top3, lat, prev, fps_t, fps = [], 0.0, None, time.time(), 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw = ext.process(frame)                      # on traite l'image NON inversée (gauche/droite corrects)
        nf = norm(raw)
        active = frame_active(nf, prev)
        prev = nf
        segment = seg.push(raw, active)

        if segment is not None:
            t0 = time.time()
            s = prepare_sequence(np.stack(segment))
            if s is not None:
                p = predict_proba(model, ck, [s])[0]
                o = np.argsort(-p)[:3]
                top3 = [(names[ck["labels"][i]], float(p[i])) for i in o]
                lat = time.time() - t0
                now = time.time()
                sure = p[o[0]] >= a.conf and (p[o[0]] - p[o[1]]) >= a.margin
                word = names[ck["labels"][o[0]]]
                if sure and not (word == last_word and now - last_word_t < a.cooldown):
                    add_word(word)
                    last_word, last_word_t = word, now
                elif not sure:
                    last_reject = f"incertain : rejeté ({p[o[0]]:.0%}, écart {p[o[0]] - p[o[1]]:.0%})"
        if phrase == "idle" and words and time.time() - last_t > a.clear_after:
            words = []
        if phrase == "speaking" and time.time() > phrase_end_t and not voice.busy:
            phrase = "idle"
            last_t = time.time()

        # ---------------- affichage
        if draw and ext.results is not None:
            mpd, mps = ext.mp.solutions.drawing_utils, ext.mp.solutions.holistic
            body = mpd.DrawingSpec(color=(200, 180, 40), thickness=2, circle_radius=2)
            bone = mpd.DrawingSpec(color=(230, 220, 200), thickness=1, circle_radius=1)
            lh = mpd.DrawingSpec(color=(110, 205, 90), thickness=2, circle_radius=2)
            rh = mpd.DrawingSpec(color=(60, 205, 255), thickness=2, circle_radius=2)
            mpd.draw_landmarks(frame, ext.results.pose_landmarks, mps.POSE_CONNECTIONS, body, bone)
            mpd.draw_landmarks(frame, ext.results.left_hand_landmarks, mps.HAND_CONNECTIONS, lh, bone)
            mpd.draw_landmarks(frame, ext.results.right_hand_landmarks, mps.HAND_CONNECTIONS, rh, bone)
        view = frame if a.no_mirror else cv2.flip(frame, 1)
        if view.shape[1] != a.width:
            sc = a.width / view.shape[1]
            view = cv2.resize(view, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
        H, W = view.shape[:2]
        fps = 0.9 * fps + 0.1 / max(time.time() - fps_t, 1e-6)
        fps_t = time.time()
        btns = render(view, hud, dict(phrase=phrase, words=words, in_sign=seg.in_sign, seg_len=len(seg.seg), max_len=seg.max_len,
                               top3=top3, conf=a.conf, fps=fps, lat=lat, tts_status=voice.status,
                               speaking=voice.speaking, flash=max(0.0, 1 - (time.time() - flash_t) / 0.8),
                               hint=hint, last_reject=last_reject))

        if a.out:
            if writer is None:
                writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
            writer.write(view)
        cv2.imshow(WIN, view)
        k = cv2.waitKey(1) & 0xFF
        act = None
        while clicks:                                  # clics souris -> mêmes actions que les touches
            x, y = clicks.pop(0)
            for name, (x0, y0, x1, y1) in btns.items():
                if x0 <= x <= x1 and y0 <= y <= y1:
                    act = name
        if k == 32:
            act = "phrase"
        if k in (8, 127):
            act = "undo"
        if k in (ord("1"), ord("2"), ord("3")):
            act = f"cand{k - ord('1')}"
        if act == "phrase":
            if phrase == "rec":
                if words:
                    sentence = " ".join(words)
                    print(f"[phrase] fin : {sentence}", flush=True)
                    voice.say(sentence)
                    phrase, phrase_end_t = "speaking", time.time() + 0.5
                else:
                    phrase = "idle"
            elif phrase == "idle":
                words, last_reject, phrase = [], "", "rec"
                print("[phrase] début", flush=True)
        elif act == "undo" and words:
            words.pop()
        elif act and act.startswith("cand") and int(act[4:]) < len(top3):
            add_word(top3[int(act[4:])][0])
        if k in (ord("q"), 27):
            break
        if k == ord("c"):
            words, top3, last_reject = [], [], ""
        if k == ord("s") and words:
            phrase, phrase_end_t = "speaking", time.time() + 0.5
            voice.say(" ".join(words))
        if k == ord("m"):
            voice.toggle_mute()
        if k == ord("d"):
            draw = not draw

    voice.close()
    cap.release()
    ext.close()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
