"use client";

// Accessible ways in and out, next to typing:
//   Sign  (Deaf users)  : webcam → signs recognised in the browser → words → confirmed question  (sign.tsx)
//   Voice (blind users) : microphone → /api/transcribe → question read back → answer read aloud (/api/speak)
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { prepareSpeech, record, say, transcribe } from "./audio";

export type InputMode = "text" | "sign" | "voice";

export function Svg({ d, size = 18 }: { d: string; size?: number }) {
  return (
    <svg aria-hidden="true" viewBox="0 0 24 24" width={size} height={size} fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round">
      <path d={d} />
    </svg>
  );
}
export const ICON = {
  text: "M4 7V5h16v2M9 19h6M12 5v14",
  sign: "M7 11V6a1.5 1.5 0 0 1 3 0v4M10 10V4.5a1.5 1.5 0 0 1 3 0V10M13 10V5.5a1.5 1.5 0 0 1 3 0V11M16 11V8a1.5 1.5 0 0 1 3 0v6a7 7 0 0 1-7 7h-1a6 6 0 0 1-5-2.7L3.5 15a1.5 1.5 0 0 1 2.4-1.8L7 14.5",
  voice: "M12 3a3 3 0 0 1 3 3v5a3 3 0 0 1-6 0V6a3 3 0 0 1 3-3zM5 11a7 7 0 0 0 14 0M12 18v3",
  camera: "M3 7h4l2-3h6l2 3h4v12H3zM12 17a4 4 0 1 0 0-8 4 4 0 0 0 0 8z",
  play: "M7 4l13 8-13 8z",
  pause: "M7 5h3v14H7zM14 5h3v14h-3z",
  repeat: "M3 12a9 9 0 1 0 3-6.7L3 8M3 3v5h5",
  next: "M5 4l10 8-10 8zM19 5v14",
};

/** Text · Sign · Voice. A real radio group: arrow keys move, the screen reader says which is on. */
export function ModeSwitch({ mode, onMode }: { mode: InputMode; onMode: (m: InputMode) => void }) {
  const items: { m: InputMode; label: string; hint: string }[] = [
    { m: "text", label: "كتابة", hint: "Texte" },
    { m: "sign", label: "إشارة", hint: "Langue des signes" },
    { m: "voice", label: "صوت", hint: "Voix" },
  ];
  return (
    <div role="radiogroup" aria-label="كيفاش تحب تسأل؟" className="mb-2.5 flex justify-center gap-1.5">
      {items.map(({ m, label, hint }) => {
        const on = mode === m;
        return (
          <button
            key={m}
            type="button"
            role="radio"
            aria-checked={on}
            onClick={() => onMode(m)}
            className={`flex min-h-11 cursor-pointer items-center gap-2 rounded-full px-4 text-[0.85rem] ring-1 transition ${
              on ? "bg-accent text-accent-ink ring-accent" : "bg-panel text-ink-2 ring-line hover:ring-line-2"
            }`}
          >
            <Svg d={ICON[m]} size={16} />
            <span>{label}</span>
            <span dir="ltr" className={`whitespace-nowrap text-[0.7rem] max-sm:sr-only ${on ? "text-accent-ink/80" : "text-faint"}`}>
              {hint}
            </span>
          </button>
        );
      })}
    </div>
  );
}

export function VoicePanel({ onAsk, disabled, compact }: { onAsk: (q: string) => void; disabled: boolean; compact?: boolean }) {
  const [stage, setStage] = useState<"idle" | "listening" | "thinking" | "confirm">("idle");
  const [heard, setHeard] = useState("");
  const [problem, setProblem] = useState("");
  const [level, setLevel] = useState(0);
  const recording = useRef<{ stop: () => void; cancel: () => void } | null>(null);
  const silence = useRef<(() => void) | null>(null);
  const alive = useRef(true);

  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
      recording.current?.cancel();
      silence.current?.();
    };
  }, []);

  const listen = useCallback(async () => {
    if (disabled) return;
    silence.current?.();
    setHeard("");
    setProblem("");
    setStage("listening");
    try {
      const r = await record(setLevel);
      if (!alive.current) return r.cancel();
      recording.current = r;
      const blob = await r.done;
      recording.current = null;
      if (!alive.current) return;
      if (!blob) {
        setProblem("ما سمعت شي. قرّب للميكرو وعاود.");
        setStage("idle");
        return;
      }
      setStage("thinking");
      const text = await transcribe(blob);
      if (!alive.current) return;
      if (!text) {
        setProblem("ما فهمتش الكلام. عاود بالشوية.");
        setStage("idle");
        return;
      }
      setHeard(text);
      setStage("confirm");
      silence.current = say(`سمعتك تقول: ${text} صحيح؟`);
    } catch (e) {
      if (!alive.current) return;
      const denied = e instanceof DOMException && (e.name === "NotAllowedError" || e.name === "NotFoundError");
      setProblem(denied ? "الميكرو مسكّر. اسمح بيه من المتصفح وعاود." : "التعرّف على الصوت ما يخدمش توّا. عاود بعد شوية.");
      setStage("idle");
    }
  }, [disabled]);

  // Space bar starts and stops, when focus is not in a control.
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const t = e.target as HTMLElement | null;
      if (e.code !== "Space" || e.repeat || t?.closest("input, textarea, button, a, [contenteditable]")) return;
      if (stage === "idle") void listen();
      else if (stage === "listening") recording.current?.stop();
      else return;
      e.preventDefault();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [stage, listen]);

  return (
    <section aria-label="السؤال بالصوت" className="rounded-[22px] bg-panel p-3 shadow-soft ring-1 ring-line">
      <p className="mb-2.5 px-1 text-[0.85rem] font-medium text-ink">إسأل بصوتك</p>
      {stage !== "confirm" ? (
        <div className={`flex items-center gap-3 rounded-2xl bg-panel-2 px-4 text-center ${compact ? "flex-row flex-wrap justify-center py-3" : "flex-col py-7"}`}>
          <button
            type="button"
            onClick={() => (stage === "listening" ? recording.current?.stop() : void listen())}
            disabled={disabled || stage === "thinking"}
            aria-label={stage === "listening" ? "وقّف التسجيل" : "احكي. ولّا اضغط على المسافة"}
            className={`relative flex ${compact ? "size-16" : "size-24"} cursor-pointer items-center justify-center rounded-full bg-accent text-accent-ink hover:bg-accent-2 disabled:opacity-50`}
          >
            {stage === "listening" ? (
              <span className="absolute inset-0 rounded-full bg-accent/35" style={{ transform: `scale(${1 + Math.min(0.5, level * 6)})` }} />
            ) : null}
            <span className="relative">
              <Svg d={ICON.voice} size={compact ? 28 : 40} />
            </span>
          </button>
          <p aria-live="polite" className="text-[0.86rem] text-ink-2">
            {stage === "listening" ? "نسمع فيك… كي تكمّل، اسكت شوية" : stage === "thinking" ? "نكتب في كلامك…" : "اضغط واحكي بالدارجة، بالفرنسية ولا بالعربية"}
            <span className="mx-1.5 text-faint">·</span>
            <kbd dir="ltr" className="rounded border border-line-2 bg-panel px-1.5 text-[0.75rem]">
              Space
            </kbd>
          </p>
          {problem ? (
            <p role="alert" className="rounded-xl bg-notice px-4 py-2 text-[0.86rem] text-notice-ink">
              {problem}
            </p>
          ) : null}
        </div>
      ) : (
        <div className="flex flex-col gap-3 rounded-2xl bg-panel-2 p-3.5">
          <p className="text-[0.8rem] text-muted">سمعتك تقول (تتقرالك بالصوت):</p>
          <p className="rounded-xl bg-user px-4 py-2.5 text-[1.05rem] text-ink">{heard}</p>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              autoFocus
              disabled={disabled}
              onClick={() => {
                silence.current?.();
                setStage("idle");
                setHeard("");
                onAsk(heard);
              }}
              className="min-h-11 cursor-pointer rounded-full bg-accent px-5 text-[0.88rem] font-medium text-accent-ink hover:bg-accent-2 disabled:opacity-50"
            >
              إي، ابعث
            </button>
            <button type="button" onClick={() => void listen()} className="min-h-11 cursor-pointer rounded-full bg-panel px-5 text-[0.88rem] text-ink ring-1 ring-line-2 hover:bg-hover">
              لا، نعاود
            </button>
          </div>
        </div>
      )}
    </section>
  );
}

/** Plain text to read aloud, without Markdown marks and [n] citations. Short sentences are grouped (≤ 180 characters). */
export function sentencesOf(text: string): string[] {
  return text
    .replace(/\*\*|__|`/g, "")
    .replace(/\[\d+\]/g, "")
    .split(/(?<=[.!؟?:])\s+|\n+/)
    .map((s) => s.replace(/^[-•\d.)\s]+/, "").trim())
    .filter((s) => s.length > 1)
    .reduce<string[]>((groups, s) => {
      const last = groups[groups.length - 1];
      if (last && last.length + s.length < 180) groups[groups.length - 1] = `${/[.!؟?:،]$/.test(last) ? last : `${last}.`} ${s}`;
      else groups.push(s.slice(0, 600));
      return groups;
    }, []);
}

/** Reads an answer aloud sentence by sentence, with the sentence shown large. R repeat · → next · P pause. */
export function ReadAloud({ text }: { text: string }) {
  const sentences = useMemo(() => sentencesOf(text), [text]);
  const [i, setI] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [failed, setFailed] = useState(false);
  const [turn, setTurn] = useState(0); // goes up to read the same sentence again

  useEffect(() => {
    if (!playing || i >= sentences.length) return;
    if (sentences[i + 1]) void prepareSpeech(sentences[i + 1]).catch(() => {}); // the next one is ready in time
    return say(sentences[i], (how) => {
      setFailed(how === "failed");
      if (how === "ok") setI((n) => n + 1);
      else setPlaying(false);
    });
  }, [i, playing, turn, sentences]);

  const repeat = useCallback(() => {
    setI((n) => Math.min(n, sentences.length - 1));
    setPlaying(true);
    setTurn((n) => n + 1);
  }, [sentences.length]);

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const t = e.target as HTMLElement | null;
      if (t?.closest("input, textarea, [contenteditable]")) return;
      if (e.key === "r" || e.key === "R") repeat();
      else if (e.key === "ArrowLeft") setI((n) => Math.min(n + 1, sentences.length - 1));
      else if (e.key === "p" || e.key === "P") setPlaying((p) => !p);
      else return;
      e.preventDefault();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [sentences.length, repeat]);

  if (sentences.length === 0) return null;
  const at = Math.min(i, sentences.length - 1);
  const done = i >= sentences.length;

  return (
    <section aria-label="قراءة الإجابة بالصوت" className="rounded-2xl bg-panel-2 p-3 ring-1 ring-line">
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={repeat}
          aria-label="عاود الجملة (R)"
          className="flex size-11 cursor-pointer items-center justify-center rounded-xl bg-panel text-ink ring-1 ring-line-2 hover:bg-hover"
        >
          <Svg d={ICON.repeat} size={19} />
        </button>
        <button
          type="button"
          onClick={() => (done ? (setI(0), setPlaying(true)) : setPlaying((p) => !p))}
          aria-label={playing && !done ? "وقّف القراءة (P)" : "اقرا (P)"}
          className="flex size-12 cursor-pointer items-center justify-center rounded-full bg-accent text-accent-ink hover:bg-accent-2"
        >
          <Svg d={playing && !done ? ICON.pause : ICON.play} size={20} />
        </button>
        <button
          type="button"
          onClick={() => setI(Math.min(at + 1, sentences.length - 1))}
          aria-label="الجملة الجاية (←)"
          className="flex size-11 cursor-pointer items-center justify-center rounded-xl bg-panel text-ink ring-1 ring-line-2 hover:bg-hover"
        >
          <span className="-scale-x-100">
            <Svg d={ICON.next} size={19} />
          </span>
        </button>
        <div className="min-w-[10rem] flex-1">
          <p className="flex flex-wrap items-baseline justify-between gap-x-3 text-[0.75rem] text-muted">
            <span>
              {done ? "كمّلت القراءة" : "نقرالك الإجابة"} · الجملة {at + 1} من {sentences.length}
            </span>
            <span dir="ltr" className="text-[0.7rem] text-faint">
              {failed ? "voix indisponible" : "voix de synthèse"}
            </span>
          </p>
          <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-line">
            <div className="h-full bg-accent transition-[width]" style={{ width: `${((at + (done ? 1 : 0)) / sentences.length) * 100}%` }} />
          </div>
        </div>
      </div>
      <p aria-live="polite" className="mt-3 rounded-xl bg-accent-soft px-4 py-3 text-[1.15rem] leading-8 text-ink">
        {sentences[at]}
      </p>
      <p className="mt-2 text-[0.72rem] text-muted">
        <kbd dir="ltr">R</kbd> عاود · <kbd dir="ltr">←</kbd> الجاية · <kbd dir="ltr">P</kbd> وقّف/كمّل · <kbd dir="ltr">Space</kbd> سؤال جديد
      </p>
    </section>
  );
}
