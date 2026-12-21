"""Affichage de texte ARABE dans une image OpenCV (cv2.putText ne sait pas faire l'arabe)."""
import os
import sys

import numpy as np

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\tahoma.ttf", r"C:\Windows\Fonts\arial.ttf",
    "/System/Library/Fonts/GeezaPro.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf",
]


def find_font(user_path=None):
    for p in ([user_path] if user_path else []) + _FONT_CANDIDATES:
        if p and os.path.exists(p):
            return p
    return None


class ArabicText:
    def __init__(self, font_path=None, size=34):
        from PIL import ImageFont
        self.font_path = find_font(font_path)
        if not self.font_path:
            print("[!] Aucune police arabe trouvée : utilise --font chemin/vers/police.ttf", file=sys.stderr)
        self.size = size
        # layout BASIC obligatoire : l'ordre/liaison des lettres arabes est fait par arabic_reshaper + bidi.
        # (avec libraqm, Pillow réordonnerait une 2e fois le texte -> arabe à l'envers)
        self.font = (ImageFont.truetype(self.font_path, size, layout_engine=ImageFont.Layout.BASIC)
                     if self.font_path else ImageFont.load_default())

    @staticmethod
    def shape(text):
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(text))

    def draw(self, img_bgr, text, xy, color=(255, 255, 255), anchor="ma"):
        """Dessine `text` (logique, non remodelé) sur img_bgr (modifié en place). anchor 'ma' = centré en haut."""
        from PIL import Image, ImageDraw
        if not text:
            return img_bgr
        x0, y0 = int(xy[0]), int(xy[1])
        pad = 12
        w = int(self.font.getlength(self.shape(text))) + 2 * pad if hasattr(self.font, "getlength") else 400
        h = self.size + 2 * pad
        left = int(np.clip(x0 - w / 2, 0, max(img_bgr.shape[1] - w, 0))) if anchor == "ma" else x0
        top = y0
        region = img_bgr[top:top + h, left:left + w]
        if region.size == 0:
            return img_bgr
        pil = Image.fromarray(region[:, :, ::-1])
        ImageDraw.Draw(pil).text((pad, pad // 2), self.shape(text), font=self.font, fill=color[::-1])
        region[:] = np.asarray(pil)[:, :, ::-1]
        return img_bgr
