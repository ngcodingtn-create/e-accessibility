"""Lecture des dossiers de vidéos et du cache de keypoints."""
import pickle
from pathlib import Path

from . import config as C
from .labels import normalize_label, parse_video_name


def _videos_in(folder: Path):
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in C.VIDEO_EXT)


def scan_soosl(folder: Path):
    """Vidéos dont le label arabe est dans le NOM du fichier (dataset SooSL)."""
    items, bad = [], []
    for p in _videos_in(folder):
        info = parse_video_name(p.name)
        if not info["label"]:
            bad.append(p)
            continue
        items.append(dict(path=str(p), source="soosl", **info))
    return items, bad


def scan_label_folders(folder: Path, source: str):
    """Vidéos rangées dans un sous-dossier par signe : folder/<label arabe>/*.mp4"""
    items = []
    if not folder.exists():
        return items
    for sub in sorted(d for d in folder.iterdir() if d.is_dir()):
        label = normalize_label(sub.name)
        for p in _videos_in(sub):
            items.append(dict(path=str(p), source=source, label=label, display=sub.name.replace("_", " "),
                              sign_id=None, variant=None))
    return items


def collect(split: str, videos_dir=None):
    """Liste (sans extraire) des vidéos d'un split : train / val / test."""
    if split == "train":
        items, bad = scan_soosl(Path(videos_dir or C.VIDEOS_DIR))
        items += scan_label_folders(C.RECORDINGS_DIR, "recording")
        return items, bad
    folder = {"val": C.VAL_DIR, "test": C.TEST_DIR}[split]
    return scan_label_folders(folder, split), []


def cache_path(split: str) -> Path:
    return C.CACHE_DIR / f"{split}.pkl"


def save_cache(split: str, items):
    C.CACHE_DIR.mkdir(exist_ok=True, parents=True)
    with open(cache_path(split), "wb") as f:
        pickle.dump(items, f)


def load_cache(split: str, required=True):
    p = cache_path(split)
    if not p.exists():
        if required:
            raise SystemExit(f"Cache introuvable : {p}\nLance d'abord :  python extract.py --splits {split}")
        return []
    with open(p, "rb") as f:
        return pickle.load(f)
