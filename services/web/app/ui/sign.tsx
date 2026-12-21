"use client";

// Asking in signs: webcam → body and hand points (MediaPipe) → one sign at a time → words → confirmed question.
// Everything up to the words runs in the browser; the video is never sent or saved.
import { useCallback, useEffect, useRef, useState } from "react";
import { startLandmarker } from "@/lib/sign/camera";
import { LEFT, RIGHT, Segmenter, prepare, toFrame, type Frame } from "@/lib/sign/features";
import { TrainedModel, loadSamples, matchMySigns, saveSamples, toSample, type Guess, type Sample } from "@/lib/sign/recognise";
import { ICON, Svg } from "./access";

const WORDS = ["أنا", "جواز السفر", "شنوا", "بطاقة التعريف", "مضمون ولادة", "قدّاش", "وقتاش", "وين"];
const TIMES = 2; // recordings asked for each sign

// Kept while the page is open, so switching between modes does not ask for the file again.
let openedModel: TrainedModel | null = null;

const BONES: [number, number][] = [[1, 2], [1, 3], [3, 5], [2, 4], [4, 6], [1, 7], [2, 8], [7, 8]];
const FINGERS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12], [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [0, 17]];

function draw(canvas: HTMLCanvasElement, video: HTMLVideoElement, { p }: Frame, signing: boolean) {
  if (canvas.width !== video.videoWidth) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
  }
  const g = canvas.getContext("2d");
  if (!g) return;
  g.clearRect(0, 0, canvas.width, canvas.height);
  g.lineCap = "round";
  const line = (path: number[]) => {
    g.beginPath();
    path.forEach((i, k) => (k ? g.lineTo(p[i * 2], p[i * 2 + 1]) : g.moveTo(p[i * 2], p[i * 2 + 1])));
    g.stroke();
  };
  g.strokeStyle = "rgba(255,255,255,.75)";
  g.lineWidth = canvas.width / 200;
  for (const [a, b] of BONES) if (!Number.isNaN(p[a * 2]) && !Number.isNaN(p[b * 2])) line([a, b]);
  g.strokeStyle = signing ? "#f2434f" : "#5bc8ff";
  g.lineWidth = canvas.width / 260;
  for (const at of [LEFT, RIGHT]) if (!Number.isNaN(p[at * 2])) for (const f of FINGERS) line(f.map((i) => at + i));
}

export function SignPanel({ onAsk, disabled, compact }: { onAsk: (q: string) => void; disabled: boolean; compact?: boolean }) {
  const [stage, setStage] = useState<"off" | "loading" | "live">("off");
  const [samples, setSamples] = useState<Sample[]>([]);
  const [model, setModel] = useState<TrainedModel | null>(openedModel);
  const [teaching, setTeaching] = useState<string | null>(null);
  const [custom, setCustom] = useState("");
  const [signing, setSigning] = useState(false);
  const [words, setWords] = useState<string[]>([]);
  const [unsure, setUnsure] = useState<Guess[]>([]);
  const [question, setQuestion] = useState<string | null>(null);
  const [writing, setWriting] = useState(false);
  const [status, setStatus] = useState("");
  const [problem, setProblem] = useState("");
  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const stopCamera = useRef<(() => void) | null>(null);
  const onSign = useRef<(frames: Frame[]) => void>(() => {});

  // Browser-only storage is read after the first render, like the conversations.
  // eslint-disable-next-line react-hooks/set-state-in-effect
  useEffect(() => setSamples(loadSamples()), []);
  useEffect(() => () => stopCamera.current?.(), []);

  const count = (word: string) => samples.filter((s) => s.word === word).length;
  const taught = [...new Set(samples.map((s) => s.word))].filter((w) => count(w) >= TIMES);
  const vocabulary = [...new Set([...WORDS, ...samples.map((s) => s.word)])];

  useEffect(() => {
    onSign.current = (frames) => {
      if (question !== null || writing) return;
      const seq = prepare(frames);
      if (!seq) {
        setStatus("ما نراش كتافك بالباهي. ابعد شوية على الكاميرا.");
        return;
      }
      if (teaching) {
        const next = [...samples, toSample(teaching, seq)];
        setSamples(next);
        saveSamples(next);
        const n = next.filter((s) => s.word === teaching).length;
        setStatus(n >= TIMES ? `تسجّلت الإشارة: ${teaching}` : `باهي. عاود «${teaching}» مرّة أخرى (${n} من ${TIMES})`);
        if (n >= TIMES) setTeaching(null);
        return;
      }
      const { best, guesses } = model ? model.recognise(seq) : matchMySigns(samples, seq);
      if (best) {
        setWords((w) => [...w, best.word]);
        setUnsure([]);
        setStatus(`تعرّفت على: ${best.word}`);
      } else {
        setUnsure(guesses);
        setStatus(guesses.length ? "موش متأكّد. اختار الكلمة ولّا عاود الإشارة." : "سجّل إشاراتك قبل، من القائمة لوطة.");
      }
    };
  }, [teaching, samples, model, question, writing]);

  const start = useCallback(async () => {
    setProblem("");
    setStage("loading");
    let stream: MediaStream | null = null;
    let closed = false;
    stopCamera.current = () => {
      closed = true;
      stream?.getTracks().forEach((t) => t.stop());
    };
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } } });
      const landmarker = await startLandmarker();
      const v = video.current;
      if (closed || !v) {
        stream.getTracks().forEach((t) => t.stop());
        landmarker.close();
        return;
      }
      v.srcObject = stream;
      await v.play();
      setStage("live");
      setStatus("");
      const segmenter = new Segmenter();
      let shown = -1;
      const loop = () => {
        if (closed) {
          landmarker.close();
          return;
        }
        requestAnimationFrame(loop);
        if (v.currentTime === shown || !v.videoWidth) return;
        shown = v.currentTime;
        const now = performance.now();
        const frame = toFrame(landmarker.detectForVideo(v, now), v.videoWidth, v.videoHeight, now);
        const sign = segmenter.push(frame);
        setSigning(segmenter.signing);
        if (canvas.current) draw(canvas.current, v, frame, segmenter.signing);
        if (sign) onSign.current(sign);
      };
      loop();
    } catch (e) {
      stopCamera.current?.();
      const denied = e instanceof DOMException && (e.name === "NotAllowedError" || e.name === "NotFoundError");
      setProblem(denied ? "الكاميرا مسكّرة. اسمح بيها من المتصفح وعاود." : "الكاميرا ما خدمتش. ثبّت من الأنترنات وعاود.");
      setStage("off");
    }
  }, []);

  async function openModel(file: File | undefined) {
    if (!file) return;
    try {
      openedModel = TrainedModel.parse(await file.text());
      setModel(openedModel);
      setTeaching(null);
      setUnsure([]);
      setProblem("");
    } catch {
      setProblem("الملف هذا موش متاع التعرّف على الإشارات.");
    }
  }

  async function write() {
    setWriting(true);
    setUnsure([]);
    setProblem("");
    try {
      const res = await fetch("/api/sign-question", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ signs: words }),
      });
      if (!res.ok) throw new Error(String(res.status));
      setQuestion(((await res.json()) as { question: string }).question);
    } catch {
      setQuestion(words.join(" ")); // still usable: the words themselves, for the person to confirm
    }
    setWriting(false);
  }

  function again() {
    setWords([]);
    setQuestion(null);
    setUnsure([]);
    setStatus("");
  }

  const button = "min-h-11 cursor-pointer rounded-full px-5 text-[0.88rem] disabled:opacity-50";
  const main = `${button} bg-accent font-medium text-accent-ink hover:bg-accent-2`;
  const quiet = `${button} bg-panel text-ink ring-1 ring-line-2 hover:bg-hover`;

  return (
    <section aria-label="السؤال بلغة الإشارة" className={`rounded-[22px] bg-panel p-3 shadow-soft ring-1 ring-line ${compact ? "max-h-[52dvh] overflow-y-auto" : ""}`}>
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 px-1">
        <p className="text-[0.85rem] font-medium text-ink">إسأل بلغة الإشارة التونسية</p>
        <span className="text-[0.74rem] text-muted">{model ? `نموذج فيه ${model.words.length} إشارة` : `إشاراتي: ${taught.length}`}</span>
      </div>

      {stage !== "live" ? (
        <div className={`flex items-center gap-3 rounded-2xl bg-panel-2 px-4 text-center ${compact ? "justify-center py-3" : "flex-col py-6"}`}>
          <span className="flex size-14 items-center justify-center rounded-full bg-accent-soft text-accent">
            <Svg d={ICON.camera} size={26} />
          </span>
          <p className={`max-w-[30rem] text-[0.86rem] leading-7 text-ink-2 ${compact ? "hidden" : ""}`}>
            سجّل كل إشارة مرّتين، ومن بعد إسأل بيها. بين إشارة وإشارة، هبّط يديك. الفيديو ما يخرجش من جهازك.
          </p>
          <button type="button" onClick={() => void start()} disabled={stage === "loading"} className={main}>
            {stage === "loading" ? "نحضّر في الكاميرا…" : "شعّل الكاميرا"}
          </button>
        </div>
      ) : null}

      <div className={`relative overflow-hidden rounded-2xl bg-[#1c1c20] ${stage === "live" ? "" : "hidden"}`}>
        <div className={`mx-auto aspect-[4/3] -scale-x-100 ${compact ? "max-h-[190px]" : "max-h-[320px]"}`}>
          <video ref={video} muted playsInline className="absolute inset-0 size-full object-contain" />
          <canvas ref={canvas} aria-hidden="true" className="absolute inset-0 size-full object-contain" />
        </div>
        <span className="absolute top-2.5 right-2.5 rounded-full bg-black/60 px-3 py-1 text-[0.78rem] text-[#ececef]">
          {signing ? "نقرا في الإشارة…" : teaching ? `اعمل إشارة «${teaching}» (${count(teaching) + 1} من ${TIMES})` : "اعمل إشارة"}
        </span>
      </div>

      {problem ? (
        <p role="alert" className="mt-3 rounded-xl bg-notice px-4 py-2 text-[0.86rem] text-notice-ink">
          {problem}
        </p>
      ) : null}
      <p role="status" aria-live="polite" className="mt-2 min-h-6 px-1 text-[0.86rem] text-ink-2">
        {status}
      </p>

      {unsure.length > 0 && question === null ? (
        <div className="flex flex-wrap gap-2 px-1 pb-2">
          {unsure.map((g) => (
            <button
              key={g.word}
              type="button"
              onClick={() => {
                setWords((w) => [...w, g.word]);
                setUnsure([]);
                setStatus("");
              }}
              className={quiet}
            >
              {g.word}؟
            </button>
          ))}
        </div>
      ) : null}

      {words.length > 0 ? (
        <div className="flex flex-col gap-3 rounded-2xl bg-panel-2 p-3.5">
          <ol aria-label="الإشارات اللي تعرّفت عليها" className="flex flex-wrap gap-2">
            {words.map((w, i) => (
              <li key={i} className="rounded-xl bg-panel px-3.5 py-1.5 text-[1rem] font-medium text-ink ring-1 ring-line-2">
                {w}
              </li>
            ))}
          </ol>
          {question !== null ? (
            <>
              <p className="text-[0.8rem] text-muted">فهمت السؤال هذا. صحيح؟</p>
              <p className="rounded-xl bg-user px-4 py-2.5 text-[1.05rem] text-ink">{question}</p>
            </>
          ) : null}
          <div className="flex flex-wrap gap-2">
            {question !== null ? (
              <button
                type="button"
                disabled={disabled}
                onClick={() => {
                  const q = question;
                  again();
                  onAsk(q);
                }}
                className={main}
              >
                إي، هاذا سؤالي
              </button>
            ) : (
              <>
                <button type="button" disabled={writing} onClick={() => void write()} className={main}>
                  {writing ? "نكتب في السؤال…" : "كمّلت، أكتب السؤال"}
                </button>
                <button type="button" onClick={() => setWords((w) => w.slice(0, -1))} className={quiet}>
                  نحّي آخر كلمة
                </button>
              </>
            )}
            <button type="button" onClick={again} className={quiet}>
              لا، نعاود
            </button>
          </div>
        </div>
      ) : null}

      <details className="mt-2 px-1" open={!compact && !model && taught.length < 3}>
        <summary className="min-h-9 cursor-pointer py-1.5 text-[0.82rem] text-ink-2">الإشارات متاعي</summary>
        {model ? (
          <button
            type="button"
            onClick={() => {
              openedModel = null;
              setModel(null);
            }}
            className={quiet}
          >
            ارجع لإشاراتي
          </button>
        ) : (
          <div className="flex flex-wrap gap-2">
            {vocabulary.map((w) => {
              const n = Math.min(TIMES, count(w));
              return (
                <button
                  key={w}
                  type="button"
                  disabled={stage !== "live"}
                  aria-pressed={teaching === w}
                  onClick={() => {
                    const next = samples.filter((s) => s.word !== w); // recording a sign again replaces it
                    setSamples(next);
                    saveSamples(next);
                    setTeaching(w);
                    setUnsure([]);
                    setStatus(`اعمل إشارة «${w}» وهبّط يديك`);
                  }}
                  className={`min-h-11 cursor-pointer rounded-xl px-3.5 text-[0.9rem] ring-1 disabled:opacity-50 ${
                    teaching === w ? "bg-accent text-accent-ink ring-accent" : "bg-panel-2 text-ink ring-line-2 hover:bg-hover"
                  }`}
                >
                  {w}{" "}
                  <span dir="ltr" className="text-[0.72rem] opacity-75">
                    {n >= TIMES ? "✓" : `${n}/${TIMES}`}
                  </span>
                </button>
              );
            })}
            <form
              className="flex gap-2"
              onSubmit={(e) => {
                e.preventDefault();
                const w = custom.trim().slice(0, 40);
                if (!w || stage !== "live") return;
                setTeaching(w);
                setCustom("");
                setStatus(`اعمل إشارة «${w}» وهبّط يديك`);
              }}
            >
              <input
                value={custom}
                onChange={(e) => setCustom(e.target.value)}
                aria-label="كلمة أخرى"
                placeholder="كلمة أخرى"
                className="min-h-11 w-32 rounded-xl bg-panel-2 px-3 text-[0.9rem] text-ink ring-1 ring-line-2"
              />
              <button type="submit" disabled={stage !== "live" || !custom.trim()} className={quiet}>
                سجّل
              </button>
            </form>
          </div>
        )}
        <label className="mt-3 flex cursor-pointer flex-wrap items-center gap-2 text-[0.78rem] text-muted">
          عندك ملف نموذج مدرّب؟ (يبقى في جهازك)
          <input type="file" accept=".json" onChange={(e) => void openModel(e.target.files?.[0])} className="max-w-60 text-[0.75rem]" />
        </label>
      </details>
    </section>
  );
}
