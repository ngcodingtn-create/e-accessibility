"use client";

// Sound in and out for the Voice mode: microphone → WAV → /api/transcribe, and text → /api/speak → speaker.

/** Records until stop() is called, the person has been silent for a moment, or 30 s have passed. */
export async function record(onLevel?: (level: number) => void): Promise<{ stop: () => void; cancel: () => void; done: Promise<Blob | null> }> {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
  const recorder = new MediaRecorder(stream);
  const chunks: Blob[] = [];
  recorder.ondataavailable = (e) => chunks.push(e.data);

  const context = new AudioContext();
  void context.resume();
  const meter = context.createAnalyser();
  meter.fftSize = 1024;
  context.createMediaStreamSource(stream).connect(meter);
  const wave = new Float32Array(meter.fftSize);
  const started = performance.now();
  let floor = 0.01; // background noise; starts low so that talking right away is not taken for noise
  let spoke = false;
  let lastLoud = started;
  let cancelled = false;
  const stop = () => recorder.state !== "inactive" && recorder.stop();
  const timer = setInterval(() => {
    meter.getFloatTimeDomainData(wave);
    const level = Math.sqrt(wave.reduce((s, v) => s + v * v, 0) / wave.length);
    onLevel?.(level);
    const now = performance.now();
    floor = Math.min(0.015, floor * 1.01, Math.max(level, 0.001));
    if (level > Math.max(0.006, floor * 3)) {
      spoke = true;
      lastLoud = now;
    }
    if ((spoke && now - lastLoud > 1800) || now - started > (spoke ? 30_000 : 10_000)) stop();
  }, 80);

  const done = new Promise<Blob | null>((resolve) => {
    recorder.onstop = () => {
      clearInterval(timer);
      stream.getTracks().forEach((t) => t.stop());
      void context.close();
      // Kept even when the meter heard nothing: a quiet microphone may still be understood.
      resolve(cancelled || chunks.length === 0 ? null : new Blob(chunks, { type: recorder.mimeType }));
    };
  });
  recorder.start();
  return { stop, cancel: () => ((cancelled = true), stop()), done };
}

/** Any recording the browser can decode → 16 kHz mono WAV. */
async function toWav(blob: Blob): Promise<Blob> {
  const rate = 16_000;
  const context = new AudioContext();
  const decoded = await context.decodeAudioData(await blob.arrayBuffer());
  void context.close();
  const offline = new OfflineAudioContext(1, Math.ceil(decoded.duration * rate), rate);
  const source = offline.createBufferSource();
  source.buffer = decoded;
  source.connect(offline.destination);
  source.start();
  const pcm = (await offline.startRendering()).getChannelData(0);
  const out = new DataView(new ArrayBuffer(44 + pcm.length * 2));
  const tag = (at: number, s: string) => [...s].forEach((c, i) => out.setUint8(at + i, c.charCodeAt(0)));
  tag(0, "RIFF");
  out.setUint32(4, 36 + pcm.length * 2, true);
  tag(8, "WAVEfmt ");
  out.setUint32(16, 16, true);
  out.setUint16(20, 1, true);
  out.setUint16(22, 1, true);
  out.setUint32(24, rate, true);
  out.setUint32(28, rate * 2, true);
  out.setUint16(32, 2, true);
  out.setUint16(34, 16, true);
  tag(36, "data");
  out.setUint32(40, pcm.length * 2, true);
  pcm.forEach((v, i) => out.setInt16(44 + i * 2, Math.max(-1, Math.min(1, v)) * 0x7fff, true));
  return new Blob([out], { type: "audio/wav" });
}

/** The words that were said, or "" when nothing was understood. Throws when the service fails. */
export async function transcribe(blob: Blob): Promise<string> {
  const res = await fetch("/api/transcribe", { method: "POST", headers: { "Content-Type": "audio/wav" }, body: await toWav(blob) });
  if (!res.ok) throw new Error(`transcribe ${res.status}`);
  return ((await res.json()) as { text: string }).text;
}

async function fetchSpeech(text: string): Promise<string> {
  // The service allows a limited number of requests a minute, so a refusal is worth waiting out.
  for (const wait of [2000, 5000, 0]) {
    const res = await fetch("/api/speak", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
    if (res.ok) return URL.createObjectURL(await res.blob());
    if (res.status !== 502 || !wait) break;
    await new Promise((r) => setTimeout(r, wait));
  }
  throw new Error("speech not available");
}

const clips = new Map<string, Promise<string>>();
/** Prepares a sentence; asking twice for the same one costs nothing. */
export function prepareSpeech(text: string): Promise<string> {
  let clip = clips.get(text);
  if (!clip) {
    clip = fetchSpeech(text);
    clip.catch(() => clips.delete(text));
    clips.set(text, clip);
  }
  return clip;
}

/** Speaks a text and calls done("ok" | "failed") at the end. Returns a function that stops it. */
export function say(text: string, done?: (how: "ok" | "failed") => void): () => void {
  let stopped = false;
  let audio: HTMLAudioElement | null = null;
  const end = (how: "ok" | "failed") => !stopped && done?.(how);
  prepareSpeech(text)
    .then((url) => {
      if (stopped) return;
      audio = new Audio(url);
      audio.onended = () => end("ok");
      audio.onerror = () => end("failed");
      return audio.play();
    })
    .catch(() => end("failed"));
  return () => {
    stopped = true;
    audio?.pause();
  };
}
