// Two ways to name a sign, both running only in the browser:
//   1. MySigns: the person records each sign a few times; a new sign is compared with those recordings (DTW).
//   2. TrainedModel: Ayhem's bidirectional GRU (209 signs), loaded from a file on the person's own computer. Its training
//      videos (SooSL) are CC BY-NC-ND, so neither the videos nor the trained file are served by this site.
import { FACE, LEFT, L_ELBOW, L_WRIST, POINTS, RIGHT, R_ELBOW, R_WRIST, buildFeatures, handShape } from "./features";

export type Guess = { word: string; score: number };
export type Result = { best: Guess | null; guesses: Guess[] };

export type Sample = { word: string; frames: (number | null)[][] };
const KEY = "derja-signs-v1";

export function loadSamples(): Sample[] {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(v) ? v : [];
  } catch {
    return [];
  }
}
export function saveSamples(samples: Sample[]) {
  try {
    localStorage.setItem(KEY, JSON.stringify(samples));
  } catch {}
}
/** Body and hands are enough to compare; the face is left out to keep the recording small. */
export const toSample = (word: string, seq: Float32Array[]): Sample => ({
  word,
  frames: seq.map((p) => Array.from(p.subarray(0, FACE * 2), (v) => (Number.isNaN(v) ? null : Math.round(v * 1000) / 1000))),
});
const fromSample = (s: Sample) => s.frames.map((f) => Float32Array.from({ length: POINTS * 2 }, (_, i) => f[i] ?? NaN));

type Pose = { arms: number[]; hands: (number[] | null)[] };
function pose(p: Float32Array): Pose {
  const hand = (at: number) => (Number.isNaN(p[at * 2]) ? null : handShape(p, at));
  return {
    arms: [L_ELBOW, L_WRIST, R_ELBOW, R_WRIST].flatMap((i) => [p[i * 2], p[i * 2 + 1]]),
    hands: [hand(LEFT), hand(RIGHT)],
  };
}
function gap(a: Pose, b: Pose): number {
  let arms = 0;
  let n = 0;
  for (let i = 0; i < 8; i += 2) {
    const d = Math.hypot(a.arms[i] - b.arms[i], a.arms[i + 1] - b.arms[i + 1]);
    if (!Number.isNaN(d)) {
      arms += d;
      n++;
    }
  }
  let hands = 0;
  for (const s of [0, 1]) {
    const x = a.hands[s];
    const y = b.hands[s];
    if (x && y) {
      let d = 0;
      for (let i = 0; i < 42; i += 2) d += Math.hypot(x[i] - y[i], x[i + 1] - y[i + 1]);
      hands += d / 21;
    } else if (x || y) hands += 0.6;
  }
  return (n ? arms / n : 0.5) + 0.5 * hands;
}
/** Dynamic time warping: the same sign made faster or slower still matches. */
export function distance(a: Float32Array[], b: Float32Array[]): number {
  const x = a.map(pose);
  const y = b.map(pose);
  const band = 10;
  let prev = new Float64Array(y.length + 1).fill(Infinity);
  prev[0] = 0;
  for (let i = 1; i <= x.length; i++) {
    const row = new Float64Array(y.length + 1).fill(Infinity);
    for (let j = Math.max(1, i - band); j <= Math.min(y.length, i + band); j++) {
      row[j] = gap(x[i - 1], y[j - 1]) + Math.min(prev[j - 1], prev[j], row[j - 1]);
    }
    prev = row;
  }
  return prev[y.length] / (x.length + y.length);
}

const SURE = 0.4; // farther than this from every recording: not one of the recorded signs
const CLEARER = 0.85; // the best word must be clearly closer than the second one

export function matchMySigns(samples: Sample[], seq: Float32Array[]): Result {
  const byWord = new Map<string, number>();
  for (const s of samples) byWord.set(s.word, Math.min(byWord.get(s.word) ?? Infinity, distance(fromSample(s), seq)));
  const ranked = [...byWord].sort((a, b) => a[1] - b[1]);
  const guesses = ranked.slice(0, 3).map(([word, d]) => ({ word, score: d }));
  const sure = ranked.length > 0 && ranked[0][1] < SURE && (ranked.length < 2 || ranked[0][1] < CLEARER * ranked[1][1]);
  return { best: sure ? guesses[0] : null, guesses };
}

type Weights = Record<string, Float32Array>;
export class TrainedModel {
  private constructor(readonly words: string[], private w: Weights, private hidden: number) {}

  /** The file made by scripts/export-sign-model.py. */
  static parse(json: string): TrainedModel {
    const f = JSON.parse(json) as { format: string; words: string[]; hidden: number; weights: Record<string, string> };
    if (f.format !== "tounes-sign-gru-1" || !f.words?.length) throw new Error("not a sign model file");
    const w: Weights = {};
    for (const [k, v] of Object.entries(f.weights)) w[k] = new Float32Array(Uint8Array.from(atob(v), (c) => c.charCodeAt(0)).buffer);
    return new TrainedModel(f.words, w, f.hidden);
  }

  recognise(seq: Float32Array[]): Result {
    const p = this.probabilities(buildFeatures(seq));
    const guesses = [...p.keys()]
      .sort((a, b) => p[b] - p[a])
      .slice(0, 3)
      .map((i) => ({ word: this.words[i], score: p[i] }));
    return { best: guesses[0].score >= 0.6 && guesses[0].score - guesses[1].score >= 0.15 ? guesses[0] : null, guesses };
  }

  probabilities(x: Float32Array[]): Float64Array {
    const { w, hidden: H } = this;
    let h = x.map((row) => {
      const z = row.map((v, i) => Math.min(6, Math.max(-6, (v - w.mu[i]) / w.sd[i])));
      const y = affine(w["proj.0.weight"], w["proj.0.bias"], z, H);
      let m = 0;
      let s = 0;
      for (const v of y) m += v / H;
      for (const v of y) s += (v - m) ** 2 / H;
      s = Math.sqrt(s + 1e-5);
      return y.map((v, i) => gelu(((v - m) / s) * w["proj.1.weight"][i] + w["proj.1.bias"][i]));
    });
    for (const layer of [0, 1]) {
      const forward = this.gru(h, `_l${layer}`);
      const backward = this.gru([...h].reverse(), `_l${layer}_reverse`).reverse();
      h = forward.map((f, t) => Float32Array.from([...f, ...backward[t]]));
    }
    const D = 2 * H;
    const attention = softmax(h.map((row) => affine(w["att.weight"], w["att.bias"], row, 1)[0]));
    const pooled = new Float32Array(2 * D).fill(-Infinity).fill(0, 0, D);
    h.forEach((row, t) =>
      row.forEach((v, i) => {
        pooled[i] += attention[t] * v;
        pooled[D + i] = Math.max(pooled[D + i], v);
      }),
    );
    return softmax(affine(w["head.1.weight"], w["head.1.bias"], pooled, this.words.length));
  }

  private gru(x: Float32Array[], name: string): Float32Array[] {
    const { w, hidden: H } = this;
    let h = new Float32Array(H);
    return x.map((row) => {
      const a = affine(w[`rnn.weight_ih${name}`], w[`rnn.bias_ih${name}`], row, 3 * H);
      const b = affine(w[`rnn.weight_hh${name}`], w[`rnn.bias_hh${name}`], h, 3 * H);
      h = h.map((old, i) => {
        const reset = sigmoid(a[i] + b[i]);
        const update = sigmoid(a[H + i] + b[H + i]);
        return (1 - update) * Math.tanh(a[2 * H + i] + reset * b[2 * H + i]) + update * old;
      });
      return h;
    });
  }
}

function affine(weight: Float32Array, bias: Float32Array, x: Float32Array, rows: number): Float32Array {
  const n = x.length;
  const out = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    let s = bias[r];
    for (let i = 0; i < n; i++) s += weight[r * n + i] * x[i];
    out[r] = s;
  }
  return out;
}
const sigmoid = (v: number) => 1 / (1 + Math.exp(-v));
function softmax(v: ArrayLike<number>): Float64Array {
  const a = Float64Array.from(v);
  const max = a.reduce((m, x) => Math.max(m, x), -Infinity);
  const e = a.map((x) => Math.exp(x - max));
  const sum = e.reduce((m, x) => m + x, 0);
  return e.map((x) => x / sum);
}
function gelu(x: number): number {
  const z = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * z);
  const erf = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z);
  return x * 0.5 * (1 + (x < 0 ? -erf : erf));
}
