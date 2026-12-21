"""Synthèse vocale VoxCPM (modèle tunisien Code-Quasar/voxcpm-tn) pour Tounes-Sign-AI.

À lancer avec l'environnement VoxCPM (torch différent de celui du projet) :

    ~/Documents/Ayhem/ai/TTS/voxcpm-env/bin/python tts_server.py --build      # pré-calcule les 209 mots (une fois)
    ~/Documents/Ayhem/ai/TTS/voxcpm-env/bin/python tts_server.py --say "عسلامة"

Mode serveur (utilisé par realtime.py) : lit des lignes JSON {"id", "text"} sur stdin,
répond {"id", "path"} sur stdout dès que le .wav est prêt. Les .wav sont mis en cache dans tts_cache/.
Une seule voix pour tous les mots : une voix de référence est créée une fois (tts_cache/voice_ref.wav)
puis clonée (reference_wav_path) ; --ref permet d'en donner une autre (ta propre voix par ex.).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")      # GPU 6 Go : pas de torch.compile

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "tts_cache"
MODEL_ID = "Code-Quasar/voxcpm-tn"
TAG = "(Tunisian Dialect)"                             # présent dans 100 % des données du fine-tune
SR = 48000
MAX_LEN = 1024        # positions KV (un mot / une courte phrase en utilise bien moins)
REF_TEXT = "عسلامة، مرحبا بيكم. أنا هنا باش نترجملكم لغة الإشارات التونسية بالكلام."
REF_STYLE = "(Tunisian Dialect, calm clear male voice, medium pace)"


def key(text, ref):
    return hashlib.md5(f"{text}|{ref}|v1".encode("utf-8")).hexdigest()[:16]


def log(*a):
    print(*a, file=sys.stderr, flush=True)


class TTS:
    def __init__(self, ref=None, steps=10, cfg=2.0):
        import torch
        from voxcpm import VoxCPM
        from voxcpm.model import voxcpm2 as _v2
        _orig = _v2.VoxCPMConfig.model_validate_json

        def _small_cache(s, *a, **k):                    # cache KV 8192 -> MAX_LEN : tient dans 6 Go
            c = _orig(s, *a, **k)
            c.max_length = min(c.max_length, MAX_LEN)
            return c
        _v2.VoxCPMConfig.model_validate_json = staticmethod(_small_cache)
        t = time.time()
        log(f"[tts] chargement {MODEL_ID} ...")
        try:
            self.m = VoxCPM.from_pretrained(MODEL_ID, load_denoiser=False, optimize=False, local_files_only=True)
        except Exception:  # noqa: BLE001  (pas en cache local -> téléchargement)
            self.m = VoxCPM.from_pretrained(MODEL_ID, load_denoiser=False, optimize=False)
        self.torch, self.steps, self.cfg = torch, steps, cfg
        log(f"[tts] modèle prêt ({time.time() - t:.0f}s)")
        CACHE.mkdir(exist_ok=True)
        self.ref = str(ref) if ref else str(CACHE / "voice_ref.wav")
        if not os.path.exists(self.ref):
            log("[tts] création de la voix de référence ...")
            self._write(self._gen(f"{REF_STYLE} {REF_TEXT}", use_ref=False), self.ref)
        self._trim_ref()

    def _trim_ref(self, max_s=3.5):
        """Référence courte = moins de mémoire GPU et génération plus rapide."""
        import soundfile as sf
        wav, sr = sf.read(self.ref)
        if len(wav) > max_s * sr:
            self.ref_short = str(CACHE / "voice_ref_short.wav")
            if not os.path.exists(self.ref_short):
                sf.write(self.ref_short, wav[: int(max_s * sr)], sr, subtype="PCM_16")
        else:
            self.ref_short = self.ref

    def _gen(self, text, use_ref=True):
        kw = dict(reference_wav_path=self.ref_short) if use_ref else {}
        with self.torch.inference_mode():
            wav = self.m.generate(text=text, inference_timesteps=self.steps, cfg_value=self.cfg, **kw)
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
        return wav

    @staticmethod
    def _write(wav, path):
        import numpy as np
        import soundfile as sf
        wav = np.asarray(wav, dtype=np.float32)
        peak = float(np.abs(wav).max() or 1.0)
        wav = wav * min(0.95 / peak, 4.0)                 # volume homogène entre les mots
        tmp = str(path) + ".tmp.wav"
        sf.write(tmp, wav, SR, subtype="PCM_16")
        os.replace(tmp, path)

    def path_for(self, text):
        text = text.strip()
        p = CACHE / f"{key(text, Path(self.ref).name)}.wav"
        if not p.exists():
            t = time.time()
            limit = max_dur(text)
            best = None
            for _ in range(4):                        # VoxCPM divague parfois : on refait si trop long
                wav = self._gen(f"{TAG} {text}")
                if best is None or len(wav) < len(best):
                    best = wav
                if len(wav) / SR <= limit:
                    break
            self._write(best, p)
            log(f"[tts] {text}  {len(best) / SR:.1f}s audio  ({time.time() - t:.1f}s)")
        return str(p)


def max_dur(text):
    """Durée plausible max (s) d'un mot / d'une phrase : marge + ~0.15 s par lettre."""
    n = sum(ch.isalpha() for ch in text)
    return 2.2 + 0.15 * n


def vocab_from_model(path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return list(ck["display"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="pré-calcule l'audio de tout le vocabulaire du modèle")
    ap.add_argument("--model", default=str(ROOT / "models" / "sign_gru.pt"))
    ap.add_argument("--say", default=None, help="synthétise une phrase et affiche le chemin du .wav")
    ap.add_argument("--ref", default=None, help="voix de référence .wav (sinon voix créée automatiquement)")
    ap.add_argument("--steps", type=int, default=10, help="pas de diffusion (moins = plus rapide)")
    a = ap.parse_args()

    tts = TTS(a.ref, a.steps)

    if a.say:
        print(tts.path_for(a.say))
        return
    if a.build:
        words = vocab_from_model(a.model)
        import soundfile as sf
        for w in words:                                # supprime les clips ratés (trop longs) -> refaits
            p = CACHE / f"{key(w.strip(), Path(tts.ref).name)}.wav"
            if p.exists() and sf.info(str(p)).duration > max_dur(w):
                log(f"[tts] trop long, refait : {w} ({sf.info(str(p)).duration:.1f}s)")
                p.unlink()
        t0 = time.time()
        for i, w in enumerate(words, 1):
            tts.path_for(w)
            el = time.time() - t0
            sys.stderr.write(f"\r[{i}/{len(words)}] {el / 60:4.1f} min | ETA {el / i * (len(words) - i) / 60:4.1f} min   ")
        log(f"\n[tts] vocabulaire prêt -> {CACHE}")
        return

    # ---- mode serveur
    print(json.dumps({"status": "ready", "ref": Path(tts.ref).name}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            out = {"id": req.get("id"), "path": tts.path_for(req["text"])}
        except Exception as e:  # noqa: BLE001
            out = {"id": None, "error": repr(e)[:200]}
        print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
