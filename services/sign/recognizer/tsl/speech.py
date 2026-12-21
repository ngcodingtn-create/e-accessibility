"""Lecture vocale des mots reconnus (côté realtime.py).

1. cherche le .wav pré-calculé dans tts_cache/ (lecture instantanée) ;
2. sinon le demande au serveur VoxCPM (tts_server.py, lancé dans l'environnement VoxCPM) ;
3. joue les sons un par un dans un thread (pw-play / paplay / aplay / ffplay), sans bloquer la vidéo.
"""
import hashlib
import json
import os
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

from . import config as C

TTS_CACHE = C.ROOT / "tts_cache"
VOX_PY = Path.home() / "Documents" / "Ayhem" / "ai" / "TTS" / "voxcpm-env" / "bin" / "python"


def cache_key(text, ref_name="voice_ref.wav"):
    """Doit rester identique à tts_server.key()."""
    return hashlib.md5(f"{text.strip()}|{ref_name}|v1".encode("utf-8")).hexdigest()[:16]


def _player():
    for cmd in (["pw-play"], ["paplay"], ["aplay", "-q"], ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]):
        if shutil.which(cmd[0]):
            return cmd
    return None


class Speaker:
    """mode : 'auto' (cache + serveur VoxCPM pour les mots manquants / phrases), 'cache' (cache seulement), 'off'."""

    def __init__(self, mode="auto", vox_python=None, ref=None):
        self.mode = mode
        self.muted = mode == "off"
        self.player = _player()
        self.ref_name = Path(ref).name if ref else "voice_ref.wav"
        self.speaking = ""          # texte en cours de lecture
        self.server_state = "off"   # off | loading | ready | error
        self.q = queue.Queue()
        self._proc, self._lock, self._next_id = None, threading.Lock(), 0
        if mode == "off" or not self.player:
            if not self.player:
                print("[!] Aucun lecteur audio (pw-play/paplay/aplay/ffplay) : voix désactivée.")
            self.muted = True
            return
        if mode == "auto":
            py = Path(vox_python) if vox_python else VOX_PY
            if py.exists():
                self.server_state = "loading"
                cmd = [str(py), str(C.ROOT / "tts_server.py")] + (["--ref", str(ref)] if ref else [])
                self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                              stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                                              bufsize=1, cwd=str(C.ROOT))
                threading.Thread(target=self._wait_ready, daemon=True).start()
            else:
                print(f"[!] Environnement VoxCPM introuvable ({py}) : seulement les mots déjà en cache.")
        threading.Thread(target=self._loop, daemon=True).start()

    # ------------------------------------------------------------------ API
    @property
    def status(self):
        if self.muted:
            return "muet"
        if self.speaking:
            return "parle"
        return {"loading": "voix: chargement", "ready": "voix prête", "error": "voix: erreur"}.get(
            self.server_state, "voix (cache)")

    @property
    def busy(self):
        return bool(self.speaking) or not self.q.empty()

    def say(self, text):
        if self.muted or not text:
            print(f"[voix] (muet) {text}", flush=True)
            return
        while self.q.qsize() >= 3:          # on ne prend pas de retard sur le signeur
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.q.put(text)

    def cached(self, text):
        p = TTS_CACHE / f"{cache_key(text, self.ref_name)}.wav"
        return p if p.exists() else None

    def toggle_mute(self):
        self.muted = not self.muted if self.player else True

    def close(self):
        if self._proc:
            try:
                self._proc.stdin.close()
                self._proc.terminate()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------- interne
    def _wait_ready(self):
        line = self._proc.stdout.readline()
        self.server_state = "ready" if line and '"ready"' in line else "error"
        print(f"[voix] serveur VoxCPM : {self.server_state}", flush=True)

    def _synth(self, text):
        if not self._proc or self.server_state == "error":
            return None
        while self.server_state == "loading":
            time.sleep(0.1)
        if self.server_state != "ready":
            return None
        with self._lock:
            self._next_id += 1
            try:
                self._proc.stdin.write(json.dumps({"id": self._next_id, "text": text}, ensure_ascii=False) + "\n")
                self._proc.stdin.flush()
                resp = json.loads(self._proc.stdout.readline() or "{}")
            except Exception:  # noqa: BLE001
                self.server_state = "error"
                return None
        return resp.get("path")

    def _loop(self):
        while True:
            text = self.q.get()
            if self.muted:
                continue
            path = self.cached(text)
            if not path and self.mode == "auto":
                print(f"[voix] synthèse VoxCPM : {text}", flush=True)
                self.speaking = "…"
                path = self._synth(text)
                self.speaking = ""
            if not path or self.muted:
                print(f"[voix] impossible de lire : {text} (serveur : {self.server_state})", flush=True)
                continue
            print(f"[voix] lecture : {text}", flush=True)
            self.speaking = text
            try:
                subprocess.run(self.player + [str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=20)
            except Exception:  # noqa: BLE001
                pass
            self.speaking = ""


def available(text):
    return (TTS_CACHE / f"{cache_key(text)}.wav").exists()


__all__ = ["Speaker", "cache_key", "available", "os"]
