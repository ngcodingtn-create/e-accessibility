"""Extraction du label arabe à partir du nom de fichier SooSL.

Exemples de noms (d'après ta capture) :
    0135_سِيدِي_بُوشعِيد_17304480....mp4
    0143_شهر_(v._1)_1730426380....mp4
    0142_شنوا_-163697869383826....mp4

On ne dépend PAS de l'ordre des morceaux : on prend simplement les mots arabes du nom,
on enlève les voyelles (tashkeel), et on ignore les chiffres, "(v._1)" etc.
"""
import re
import unicodedata
from pathlib import Path

from . import config as C

# lettres arabes + signes diacritiques
_KEEP = re.compile(
    r"[\u0620-\u064A\u066E-\u06D3\u06FA-\u06FF\u0750-\u077F"
    r"\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E4\u06E7\u06E8\u06EA-\u06ED]+"
)
_DIAC = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E4\u06E7\u06E8\u06EA-\u06ED\u0640]")
_EXT = re.compile(r"\.(?:mp4|mov|avi|mkv|webm|m4v)", re.I)
_VARIANT = re.compile(r"\(\s*v\.?\s*_?\s*(\d+)\s*\)", re.I)


def normalize_label(text: str) -> str:
    """Clé de classe : sans voyelles, espaces simples. (Sert aussi pour les noms de dossiers.)"""
    t = unicodedata.normalize("NFC", text)
    t = _DIAC.sub("", t)
    return re.sub(r"[_\s]+", " ", t).strip()


def parse_video_name(name: str) -> dict:
    """-> dict(label, display, sign_id, variant). label == "" si aucun mot arabe trouvé."""
    base = Path(name).name
    base = _EXT.split(base, maxsplit=1)[0]            # coupe tout ce qui suit ".mp4"
    variant = None
    m = _VARIANT.search(base)
    if m:
        variant = int(m.group(1))
        base = base.replace(m.group(0), "_")
    tokens = [t for t in re.split(r"[_\s]+", base) if t]
    words = []
    for t in tokens:
        parts = _KEEP.findall(t)
        if parts:
            words.append("".join(parts))
    display = " ".join(words)                          # avec voyelles (pour l'affichage)
    label = normalize_label(display)
    if label and variant is not None and not C.MERGE_VARIANTS:
        label = f"{label} (v{variant})"
    sign_id = next((int(t) for t in tokens if re.fullmatch(r"\d{4}", t)), None)
    return dict(label=label, display=display, sign_id=sign_id, variant=variant)
