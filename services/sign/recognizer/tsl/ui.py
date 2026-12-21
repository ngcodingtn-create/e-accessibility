"""Interface (HUD) de realtime.py : panneaux translucides arrondis, texte arabe/latin via Pillow.

Usage par image :
    hud.begin(frame)                 # frame BGR (modifiée en place)
    hud.panel(...); hud.text(...)    # formes translucides + texte en file d'attente
    hud.end()                        # fusion des panneaux, formes pleines, puis tout le texte en une passe
"""
import math
import os
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .textdraw import ArabicText

AR_FONTS = ["/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
            "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Bold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\tahomabd.ttf", r"C:\Windows\Fonts\arial.ttf",
            "/System/Library/Fonts/GeezaPro.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
LAT_FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", r"C:\Windows\Fonts\segoeui.ttf",
             "/System/Library/Fonts/Supplemental/Arial.ttf"]
LAT_BOLD = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", r"C:\Windows\Fonts\segoeuib.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]

# couleurs (BGR)
BG = (28, 22, 18)
WHITE = (245, 245, 245)
MUTED = (165, 160, 155)
ACCENT = (200, 180, 40)       # bleu-turquoise
GOOD = (110, 205, 90)         # vert
REC = (70, 70, 235)           # rouge
HL = (60, 205, 255)           # jaune-orangé (mot le plus récent)


def _first(paths, user=None):
    for p in ([user] if user else []) + paths:
        if p and os.path.exists(p):
            return p
    return None


class HUD:
    def __init__(self, ar_font=None):
        self.paths = {"ar": _first(AR_FONTS, ar_font), "lat": _first(LAT_FONTS), "latb": _first(LAT_BOLD)}
        self._fonts = {}
        self.img = self.ov = None

    # ----------------------------------------------------------- polices
    def font(self, kind, size):
        k = (kind, size)
        if k not in self._fonts:
            p = self.paths[kind]
            self._fonts[k] = (ImageFont.truetype(p, size, layout_engine=ImageFont.Layout.BASIC)
                              if p else ImageFont.load_default())
        return self._fonts[k]

    def width(self, text, kind, size):
        t = ArabicText.shape(text) if kind == "ar" else text
        return self.font(kind, size).getlength(t)

    # ----------------------------------------------------------- dessin
    def begin(self, img):
        self.img, self.ov, self.solid, self.texts = img, img.copy(), [], []

    def panel(self, x0, y0, x1, y1, color=BG, r=14):
        """Rectangle arrondi translucide (fusionné dans end())."""
        _round_rect(self.ov, int(x0), int(y0), int(x1), int(y1), r, color)

    def shape(self, fn):
        """Forme pleine (dessinée après la fusion des panneaux)."""
        self.solid.append(fn)

    def text(self, s, xy, size=20, color=WHITE, kind="lat", anchor="la"):
        if s:
            self.texts.append((s, (int(xy[0]), int(xy[1])), size, color, kind, anchor))

    def end(self, alpha=0.72):
        cv2.addWeighted(self.ov, alpha, self.img, 1 - alpha, 0, dst=self.img)
        for fn in self.solid:
            fn(self.img)
        if self.texts:
            pil = Image.fromarray(self.img[:, :, ::-1])
            d = ImageDraw.Draw(pil)
            for s, xy, size, color, kind, anchor in self.texts:
                t = ArabicText.shape(s) if kind == "ar" else s
                d.text(xy, t, font=self.font(kind, size), fill=tuple(color[::-1]), anchor=anchor)
            self.img[:] = np.asarray(pil)[:, :, ::-1]


def _round_rect(img, x0, y0, x1, y1, r, color, thickness=-1):
    r = max(0, min(r, (x1 - x0) // 2, (y1 - y0) // 2))
    if thickness < 0:
        cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1, cv2.LINE_AA)
        cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1, cv2.LINE_AA)
        for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
    else:
        for (cx, cy), a in (((x0 + r, y0 + r), 180), ((x1 - r, y0 + r), 270), ((x1 - r, y1 - r), 0),
                            ((x0 + r, y1 - r), 90)):
            cv2.ellipse(img, (cx, cy), (r, r), a, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.line(img, (x0 + r, y0), (x1 - r, y0), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x0 + r, y1), (x1 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x0, y0 + r), (x0, y1 - r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y0 + r), (x1, y1 - r), color, thickness, cv2.LINE_AA)


def speaker_icon(img, x, y, s, color, active):
    """Petit haut-parleur ; ondes animées quand `active`."""
    pts = np.array([[x, y - s // 4], [x + s // 3, y - s // 4], [x + s * 2 // 3, y - s // 2],
                    [x + s * 2 // 3, y + s // 2], [x + s // 3, y + s // 4], [x, y + s // 4]], np.int32)
    cv2.fillPoly(img, [pts], color, cv2.LINE_AA)
    if active:
        ph = time.time() * 6
        for k in range(3):
            if (math.sin(ph - k) + 1) / 2 > 0.3:
                cv2.ellipse(img, (x + s * 2 // 3, y), (s // 4 + k * s // 5, s // 4 + k * s // 5), 0, -45, 45,
                            color, 2, cv2.LINE_AA)


def render(view, hud, st):
    """Dessine toute l'interface sur `view` (BGR, déjà en miroir et redimensionnée).

    st : dict(words, in_sign, seg_len, max_len, top3, conf, fps, lat, tts_status, speaking, flash, draw,
              hint, last_reject)
    """
    H, W = view.shape[:2]
    m = 16
    btns = {}
    hud.begin(view)

    # ---------------- barre du haut
    hud.panel(m, m, W - m, m + 58)
    hud.text("Tounes Sign AI", (m + 18, m + 10), 22, WHITE, "latb")
    hud.text("Langue des signes tunisienne → arabe + voix", (m + 18, m + 37), 13, MUTED)

    # état (pilule centrale)
    cx = W // 2
    if st["in_sign"]:
        label, col = "SIGNE EN COURS", REC
    else:
        label, col = "PRÊT — faites un signe", GOOD
    pw = 290
    hud.panel(cx - pw // 2, m + 10, cx + pw // 2, m + 48, (40, 34, 30), 19)
    pulse = 7 + (2 * math.sin(time.time() * 8) if st["in_sign"] else 0)
    hud.shape(lambda im, col=col: cv2.circle(im, (cx - pw // 2 + 22, m + 29), int(pulse), col, -1, cv2.LINE_AA))
    hud.text(label, (cx - pw // 2 + 40, m + 29), 16, WHITE, "latb", "lm")
    if st["in_sign"]:
        frac = min(1.0, st["seg_len"] / max(st["max_len"], 1))
        hud.shape(lambda im: cv2.line(im, (cx - pw // 2 + 18, m + 46),
                                      (cx - pw // 2 + 18 + int((pw - 36) * frac), m + 46), REC, 3, cv2.LINE_AA))

    # voix + perf (droite)
    rx = W - m - 18
    spk_col = HL if st["speaking"] else (MUTED if st["tts_status"] == "muet" else ACCENT)
    hud.text(st["tts_status"], (rx, m + 12), 15, WHITE if st["speaking"] else MUTED, "lat", "ra")
    tw = hud.width(st["tts_status"], "lat", 15)
    hud.shape(lambda im: speaker_icon(im, int(rx - tw - 34), m + 21, 22, spk_col, bool(st["speaking"])))
    if st["tts_status"] == "muet":
        hud.shape(lambda im: cv2.line(im, (int(rx - tw - 38), m + 33), (int(rx - tw - 14), m + 9), REC, 3, cv2.LINE_AA))
    hud.text(f"{st['fps']:4.1f} img/s · modèle {st['lat'] * 1000:3.0f} ms", (rx, m + 38), 12, MUTED, "lat", "ra")

    # ---------------- panneau des candidats (droite)
    if st["top3"]:
        x0, y0, pwid = W - m - 270, m + 74, 270
        hud.panel(x0, y0, x0 + pwid, y0 + 44 + 52 * len(st["top3"]))
        hud.text("Candidats", (x0 + 16, y0 + 12), 14, MUTED, "latb")
        hud.text("clic / 1-2-3 = ajouter", (x0 + pwid - 16, y0 + 14), 11, MUTED, "lat", "ra")
        for k, (w, p) in enumerate(st["top3"]):
            yy = y0 + 40 + 52 * k
            btns[f"cand{k}"] = (x0, yy - 8, x0 + pwid, yy + 42)
            hud.text(str(k + 1), (x0 + 64, yy + 6), 12, MUTED, "lat")
            ok = k == 0 and p >= st["conf"]
            col = GOOD if ok else (WHITE if k == 0 else MUTED)
            hud.text(w, (x0 + pwid - 16, yy - 4), 22 if k == 0 else 18, col, "ar", "ra")
            hud.text(f"{p:3.0%}", (x0 + 16, yy + 6), 14, col, "latb")
            bx0, bx1, by = x0 + 16, x0 + pwid - 16, yy + 36
            hud.shape(lambda im, bx0=bx0, bx1=bx1, by=by, p=p, col=col: (
                cv2.line(im, (bx0, by), (bx1, by), (70, 64, 60), 5, cv2.LINE_AA),
                cv2.line(im, (bx0, by), (bx0 + int((bx1 - bx0) * p), by), col, 5, cv2.LINE_AA)))
        if st.get("last_reject"):
            hud.text(st["last_reject"], (x0 + 16, y0 + 50 + 52 * len(st["top3"])), 12, MUTED)

    # ---------------- sous-titres (bas)
    size = 42
    sy0, sy1 = H - m - 34 - 92, H - m - 34
    hud.panel(m + 24, sy0, W - m - 24, sy1, BG, 20)
    words = st["words"]
    if words:
        gap = hud.width(" ", "ar", size) + 8
        ws = [hud.width(w, "ar", size) for w in words]
        maxw = W - 2 * (m + 24) - 60
        while len(ws) > 1 and sum(ws) + gap * (len(ws) - 1) > maxw:   # trop long -> on garde la fin
            words, ws = words[1:], ws[1:]
        total = sum(ws) + gap * (len(ws) - 1)
        x = W / 2 + total / 2                                          # arabe : de droite à gauche
        for i, (w, wl) in enumerate(zip(words, ws)):
            last = i == len(words) - 1
            col = HL if last else WHITE
            hud.text(w, (x, (sy0 + sy1) // 2), size, col, "ar", "rm")
            if last and st["speaking"] == w:
                xx = int(x - wl / 2)
                hud.shape(lambda im, xx=xx: cv2.line(im, (xx - 30, sy1 - 14), (xx + 30, sy1 - 14), HL, 3,
                                                     cv2.LINE_AA))
            x -= wl + gap
    else:
        hud.text("الترجمة تظهر هنا", (W // 2, (sy0 + sy1) // 2), 26, MUTED, "ar", "mm")
    ph = st.get("phrase", "idle")            # idle | rec | speaking
    if ph == "rec":
        hud.shape(lambda im: _round_rect(im, m + 24, sy0, W - m - 24, sy1, 20, REC, 3))
        dot = 6 + 2 * math.sin(time.time() * 6)
        hud.shape(lambda im: cv2.circle(im, (m + 46, sy0 + 18), int(dot), REC, -1, cv2.LINE_AA))
        hud.text(f"PHRASE EN COURS · {len(st['words'])} mot(s)", (m + 60, sy0 + 18), 13, (150, 150, 255), "latb", "lm")
    elif ph == "speaking":
        hud.shape(lambda im: _round_rect(im, m + 24, sy0, W - m - 24, sy1, 20, HL, 3))
        hud.shape(lambda im: speaker_icon(im, m + 40, sy0 + 18, 18, HL, True))
        hud.text("lecture de la phrase…", (m + 66, sy0 + 18), 13, HL, "latb", "lm")

    # boutons (au-dessus des sous-titres)
    by1 = sy0 - 12
    by0 = by1 - 44
    bx = m + 24
    if ph == "rec":
        lab, col = "■  Terminer et lire  (Espace)", REC
    elif ph == "speaking":
        lab, col = "…  lecture en cours", (90, 90, 90)
    else:
        lab, col = "●  Commencer une phrase  (Espace)", GOOD
    bw = hud.width(lab, "latb", 16) + 40
    hud.panel(bx, by0, bx + bw, by1, BG, 22)
    hud.shape(lambda im, col=col: _round_rect(im, bx, by0, int(bx + bw), by1, 22, col, 2))
    hud.text(lab, (bx + bw / 2, (by0 + by1) // 2), 16, WHITE, "latb", "mm")
    btns["phrase"] = (bx, by0, bx + bw, by1)
    if st["words"]:
        ux = bx + bw + 12
        lab2 = "↶  Retirer le dernier mot"
        uw = hud.width(lab2, "lat", 15) + 36
        hud.panel(ux, by0, ux + uw, by1, BG, 22)
        hud.text(lab2, (ux + uw / 2, (by0 + by1) // 2), 15, (220, 215, 210), "lat", "mm")
        btns["undo"] = (ux, by0, ux + uw, by1)
    if st["flash"] > 0:
        a = st["flash"]
        c = tuple(int(v * a) for v in HL)
        hud.shape(lambda im: _round_rect(im, m + 24, sy0, W - m - 24, sy1, 20, c, 2))

    # ---------------- aide
    hw = hud.width(st["hint"], "lat", 13) / 2 + 16
    hud.panel(W / 2 - hw, H - m - 26, W / 2 + hw, H - m + 2, BG, 13)
    hud.text(st["hint"], (W // 2, H - m - 12), 13, (200, 195, 190), "lat", "mm")
    hud.end()
    return btns
