// Keypoints → normalised sequence → features. Browser port of Ayhem's tounes_sign_ai
// (tsl/features.py and tsl/segmenter.py), so the same trained model can read the result.
// A frame is Float32Array(P * 2), NaN = not detected: [pose 9 | left hand 21 | right hand 21 | face 96].
// Durations are in milliseconds here (the Python code counts frames at 30 fps), because a browser's frame rate varies.

type Point = { x: number; y: number; visibility?: number };
export type Landmarks = { poseLandmarks: Point[][]; leftHandLandmarks: Point[][]; rightHandLandmarks: Point[][]; faceLandmarks: Point[][] };
export type Frame = { t: number; p: Float32Array };

const POSE_IDS = [0, 11, 12, 13, 14, 15, 16, 23, 24]; // nose, shoulders, elbows, wrists, hips
const FACE_IDS = [
  ...new Set([
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    415, 310, 311, 312, 13, 82, 81, 42, 183, 78, 263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398, 33, 7, 163,
    144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173, 276, 283, 282, 295, 285, 300, 293, 334, 296, 336, 46, 53, 52, 65, 55, 70,
    63, 105, 66, 107, 10, 152, 234, 454,
  ]),
].sort((a, b) => a - b);

export const L_SHOULDER = 1;
export const R_SHOULDER = 2;
export const L_ELBOW = 3;
export const R_ELBOW = 4;
export const L_WRIST = 5;
export const R_WRIST = 6;
export const LEFT = 9;
export const RIGHT = 30;
export const FACE = 51;
export const POINTS = FACE + FACE_IDS.length;
export const T = 32; // frames per sign after resampling

const RAISED = 0.9; // a wrist higher than this (shoulder widths below the shoulders) counts as a raised hand
const MOVE_PER_MS = 0.03 / 33;
const FILL_MS = 200;
const PRE_MS = 330;
const START_MS = 60;
const END_MS = 400;
const MIN_MS = 400;
const MAX_MS = 5000;

export function toFrame(r: Landmarks, w: number, h: number, t: number): Frame {
  const p = new Float32Array(POINTS * 2).fill(NaN);
  const put = (points: Point[] | undefined, ids: number[] | null, at: number, minVisibility = 0) => {
    if (!points?.length) return;
    const n = ids ? ids.length : 21;
    for (let i = 0; i < n; i++) {
      const q = points[ids ? ids[i] : i];
      if (!q || (minVisibility && (q.visibility ?? 1) < minVisibility)) continue;
      p[(at + i) * 2] = q.x * w;
      p[(at + i) * 2 + 1] = q.y * h;
    }
  };
  put(r.poseLandmarks[0], POSE_IDS, 0, 0.3);
  put(r.leftHandLandmarks[0], null, LEFT);
  put(r.rightHandLandmarks[0], null, RIGHT);
  put(r.faceLandmarks[0], FACE_IDS, FACE);
  return { t, p };
}

const has = (p: Float32Array, i: number) => !Number.isNaN(p[i * 2]);
const lerp = (a: number, b: number, k: number) => a + (b - a) * k;

/** Pixels → shoulder widths, origin between the shoulders. null when the shoulders are rarely visible. */
export function normalise(frames: Frame[]): Frame[] | null {
  const seen: { t: number; x: number; y: number }[] = [];
  const widths: number[] = [];
  for (const { t, p } of frames) {
    if (!has(p, L_SHOULDER) || !has(p, R_SHOULDER)) continue;
    seen.push({ t, x: (p[2] + p[4]) / 2, y: (p[3] + p[5]) / 2 });
    widths.push(Math.hypot(p[2] - p[4], p[3] - p[5]));
  }
  if (widths.length < Math.max(3, 0.3 * frames.length)) return null;
  widths.sort((a, b) => a - b);
  const mid = widths.length >> 1;
  const scale = widths.length % 2 ? widths[mid] : (widths[mid - 1] + widths[mid]) / 2;
  if (scale < 1e-3) return null;
  let k = 0;
  return frames.map(({ t, p }) => {
    while (k < seen.length - 2 && seen[k + 1].t < t) k++;
    const a = seen[k];
    const b = seen[Math.min(k + 1, seen.length - 1)];
    const f = b.t > a.t ? Math.min(1, Math.max(0, (t - a.t) / (b.t - a.t))) : 0;
    const cx = lerp(a.x, b.x, f);
    const cy = lerp(a.y, b.y, f);
    return { t, p: p.map((v, i) => (v - (i % 2 ? cy : cx)) / scale) };
  });
}

/** Fills short detection gaps of a hand or the face by interpolation. */
export function fillGaps(frames: Frame[]): Frame[] {
  const out = frames.map((f) => ({ t: f.t, p: f.p.slice() }));
  for (const [from, to] of [[LEFT, RIGHT], [RIGHT, FACE], [FACE, POINTS]]) {
    let last = -1;
    for (let j = 0; j < out.length; j++) {
      if (!has(out[j].p, from)) continue;
      if (last >= 0 && j - last > 1 && out[j].t - out[last].t <= FILL_MS + 40) {
        for (let k = last + 1; k < j; k++) {
          const f = (out[k].t - out[last].t) / (out[j].t - out[last].t);
          for (let i = from * 2; i < to * 2; i++) out[k].p[i] = lerp(out[last].p[i], out[j].p[i], f);
        }
      }
      last = j;
    }
  }
  return out;
}

/** T frames evenly spaced in time. */
export function resample(frames: Frame[], n = T): Float32Array[] {
  const t0 = frames[0].t;
  const span = frames[frames.length - 1].t - t0;
  let k = 0;
  return Array.from({ length: n }, (_, i) => {
    const t = t0 + (span * i) / (n - 1);
    while (k < frames.length - 2 && frames[k + 1].t < t) k++;
    const a = frames[k];
    const b = frames[Math.min(k + 1, frames.length - 1)];
    const f = b.t > a.t ? Math.min(1, Math.max(0, (t - a.t) / (b.t - a.t))) : 0;
    return a.p.map((v, j) => (Number.isNaN(v) ? b.p[j] : Number.isNaN(b.p[j]) ? v : lerp(v, b.p[j], f)));
  });
}

export function prepare(frames: Frame[]): Float32Array[] | null {
  if (frames.length < 5) return null;
  const n = normalise(frames);
  return n && resample(fillGaps(n));
}

const zero = (v: number) => (Number.isNaN(v) ? 0 : v);

/** Hand points relative to the wrist, divided by the palm size. */
export function handShape(p: Float32Array, at: number): number[] {
  if (!has(p, at)) return new Array(42).fill(0);
  const x = p[at * 2];
  const y = p[at * 2 + 1];
  const size = Math.max(1e-3, Math.hypot(p[(at + 9) * 2] - x, p[(at + 9) * 2 + 1] - y));
  return Array.from({ length: 42 }, (_, i) => zero((p[at * 2 + i] - (i % 2 ? y : x)) / size));
}

function faceLocal(p: Float32Array): number[] {
  const n = POINTS - FACE;
  if (!has(p, FACE)) return new Array(n * 2).fill(0);
  let x = 0;
  let y = 0;
  for (let i = FACE; i < POINTS; i++) {
    x += p[i * 2] / n;
    y += p[i * 2 + 1] / n;
  }
  let s = 0;
  for (let i = FACE; i < POINTS; i++) s += ((p[i * 2] - x) ** 2 + (p[i * 2 + 1] - y) ** 2) / n;
  s = Math.max(1e-3, Math.sqrt(s));
  return Array.from({ length: n * 2 }, (_, i) => (p[FACE * 2 + i] - (i % 2 ? y : x)) / s);
}

/** The 483 numbers per frame the trained recogniser expects. */
export function buildFeatures(seq: Float32Array[]): Float32Array[] {
  return seq.map((p, t) => {
    const before = seq[Math.max(0, t - 1)];
    const body = Array.from(p.subarray(0, FACE * 2));
    return Float32Array.from([
      ...body.map(zero),
      ...handShape(p, LEFT),
      ...handShape(p, RIGHT),
      ...faceLocal(p),
      +has(p, LEFT),
      +has(p, RIGHT),
      +has(p, FACE),
      ...body.map((v, i) => zero(v - before[i])),
    ]);
  });
}

/** Watches the camera frames and returns the frames of a sign when it ends (hands back down and still). */
export class Segmenter {
  signing = false;
  private pre: Frame[] = [];
  private seg: Frame[] = [];
  private activeSince = -1;
  private lastActive = 0;
  private prev: { t: number; w: (number | null)[] } | null = null;
  private centre: { x: number; y: number; s: number } | null = null;

  reset() {
    this.signing = false;
    this.pre = [];
    this.seg = [];
    this.activeSince = -1;
    this.prev = null;
  }

  private active({ t, p }: Frame): boolean {
    if (has(p, L_SHOULDER) && has(p, R_SHOULDER)) {
      const now = { x: (p[2] + p[4]) / 2, y: (p[3] + p[5]) / 2, s: Math.hypot(p[2] - p[4], p[3] - p[5]) };
      const c = this.centre;
      this.centre = c ? { x: lerp(c.x, now.x, 0.3), y: lerp(c.y, now.y, 0.3), s: lerp(c.s, now.s, 0.3) } : now;
    }
    const c = this.centre;
    if (!c || c.s < 1e-3) return false;
    const at = (i: number) => (has(p, i) ? [(p[i * 2] - c.x) / c.s, (p[i * 2 + 1] - c.y) / c.s] : [null, null]);
    const w = [...at(L_WRIST), ...at(R_WRIST)];
    const prev = this.prev;
    this.prev = { t, w };
    for (const [hand, wrist] of [[LEFT, L_WRIST], [RIGHT, R_WRIST]]) {
      const y = at(hand)[1] ?? at(wrist)[1];
      if (y !== null && y < RAISED) return true;
    }
    if (!prev) return false;
    const limit = MOVE_PER_MS * Math.max(16, t - prev.t);
    return [0, 2].some((i) => {
      const [x, y, px, py] = [w[i], w[i + 1], prev.w[i], prev.w[i + 1]];
      return x !== null && y !== null && px !== null && py !== null && Math.hypot(x - px, y - py) > limit;
    });
  }

  push(f: Frame): Frame[] | null {
    const on = this.active(f);
    if (!this.signing) {
      this.pre.push(f);
      while (this.pre.length && f.t - this.pre[0].t > PRE_MS + START_MS) this.pre.shift();
      if (!on) this.activeSince = -1;
      else if (this.activeSince < 0) this.activeSince = f.t;
      if (on && f.t - this.activeSince >= START_MS) {
        this.signing = true;
        this.seg = [...this.pre];
        this.lastActive = f.t;
      }
      return null;
    }
    this.seg.push(f);
    if (on) this.lastActive = f.t;
    if (f.t - this.lastActive < END_MS && f.t - this.seg[0].t < MAX_MS) return null;
    const sign = this.seg.filter((x) => x.t <= this.lastActive);
    this.reset();
    return sign.length > 4 && sign[sign.length - 1].t - sign[0].t >= MIN_MS ? sign : null;
  }
}
