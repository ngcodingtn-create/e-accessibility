"use client";

import { useChat } from "@ai-sdk/react";
import type { UIMessage } from "ai";
import { useEffect, useRef, useState } from "react";

// What the `retrieve` tool in app/api/chat/route.ts sends back.
type Passage = {
  n: number;
  title: string;
  section: string;
  source: string;
  source_url: string;
  saved_on: string;
};
type RetrieveOutput = { results: Passage[]; below_threshold: boolean };

const EXAMPLES: { lang: string; text: string }[] = [
  { lang: "aeb-Arab", text: "شنوّة الأوراق اللي لازمني باش نعمل passeport؟" },
  { lang: "aeb-Latn", text: "kifech nkharrej bita9a 3adad 3 (bulletin n°3) en ligne?" },
  { lang: "fr", text: "Comment obtenir une attestation d'affiliation à la CNSS en ligne ?" },
  { lang: "ar", text: "ما هي إجراءات تجديد رخصة السياقة؟" },
];

const SITE_NAMES: Record<string, string> = {
  khadamet: "Khadamet",
  sicad: "SICAD",
  interieur: "Ministère de l'Intérieur",
  iort: "IORT",
  idaraty: "Idaraty",
};

function hostname(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return "";
  }
}

// [1], [2][4], [1, 3]
const CITATION = /\[(\d+(?:\s*[,،]\s*\d+)*)\]/g;

/** Everything the page needs from one assistant message. */
function readAnswer(message: UIMessage) {
  const sources = new Map<number, Passage>();
  const texts: string[] = [];
  let searching = false;
  let searchFailed = false;
  let belowThreshold = false;

  for (const part of message.parts) {
    if (part.type === "text") {
      if (part.text.trim()) texts.push(part.text);
    } else if (part.type === "tool-retrieve") {
      // The last search decides: a second, better search clears the first one's warning.
      searching = part.state === "input-streaming" || part.state === "input-available";
      searchFailed = part.state === "output-error";
      if (part.state === "output-available") {
        const output = part.output as RetrieveOutput;
        belowThreshold = Boolean(output?.below_threshold);
        for (const passage of output?.results ?? []) sources.set(passage.n, passage);
      }
    }
  }

  const text = texts.join("\n").replace(/\*\*/g, "");
  const cited = new Set<number>();
  for (const match of text.matchAll(CITATION)) {
    for (const n of match[1].split(/[,،]/)) cited.add(Number(n));
  }

  // Show the passages the answer points to. If it cites nothing, show what was found,
  // except when the search itself came back weak: then the list would only mislead.
  const all = [...sources.values()].sort((a, b) => a.n - b.n);
  const citedSources = all.filter((s) => cited.has(s.n));
  const shown = citedSources.length > 0 ? citedSources : belowThreshold ? [] : all;

  return { text, sources, shown, searching, searchFailed, belowThreshold };
}

function CitationMark({ n, source }: { n: number; source?: Passage }) {
  const className =
    "mx-0.5 inline-block min-w-5 rounded border border-line bg-surface px-1 text-center align-baseline text-xs font-medium leading-5 text-accent no-underline";
  if (!source) {
    return (
      <span dir="ltr" className={className}>
        {n}
      </span>
    );
  }
  return (
    <a
      dir="ltr"
      href={source.source_url}
      target="_blank"
      rel="noreferrer"
      title={source.title}
      aria-label={`المصدر ${n} — Source ${n} : ${source.title}`}
      className={`${className} hover:border-accent`}
    >
      {n}
    </a>
  );
}

/** One line of the answer, with [n] turned into links to the passages. */
function AnswerLine({ line, sources }: { line: string; sources: Map<number, Passage> }) {
  const pieces: React.ReactNode[] = [];
  let last = 0;
  for (const match of line.matchAll(CITATION)) {
    if (match.index > last) pieces.push(line.slice(last, match.index));
    for (const raw of match[1].split(/[,،]/)) {
      const n = Number(raw);
      pieces.push(<CitationMark key={`${match.index}-${n}`} n={n} source={sources.get(n)} />);
    }
    last = match.index + match[0].length;
  }
  if (last < line.length) pieces.push(line.slice(last));
  // dir="auto" per line: an Arabic line reads right-to-left, a French one left-to-right.
  return <p dir="auto">{pieces}</p>;
}

function Searching() {
  return (
    <p role="status" className="flex items-center gap-2 text-sm text-muted">
      <span aria-hidden="true" className="searching-dot inline-block size-1.5 rounded-full bg-accent" />
      <span>
        نلوّج في المواقع الرسمية… <span aria-hidden="true">·</span>{" "}
        <span lang="fr" dir="ltr">
          Recherche dans les pages officielles…
        </span>
      </span>
    </p>
  );
}

function Sources({ items }: { items: Passage[] }) {
  if (items.length === 0) return null;
  return (
    <section className="mt-4 border-t border-line pt-3">
      <h3 className="text-xs font-semibold tracking-wide text-muted">
        المصادر <span aria-hidden="true">·</span>{" "}
        <span lang="fr" dir="ltr">
          Sources
        </span>
      </h3>
      <ol className="mt-2 space-y-2">
        {items.map((source) => {
          const site = SITE_NAMES[source.source] ?? source.source;
          const host = hostname(source.source_url);
          const savedOn = source.saved_on?.slice(0, 10);
          return (
            <li key={source.n} className="flex gap-2 text-sm">
              <span
                dir="ltr"
                className="mt-1 h-5 min-w-5 shrink-0 rounded border border-line bg-surface px-1 text-center text-xs font-medium leading-5 text-accent"
              >
                <span className="sr-only">المصدر </span>
                {source.n}
              </span>
              <div className="min-w-0">
                <a
                  href={source.source_url}
                  target="_blank"
                  rel="noreferrer"
                  dir="auto"
                  className="block font-medium text-accent underline decoration-line underline-offset-4 hover:decoration-accent"
                >
                  {source.title}
                  {source.section ? ` — ${source.section}` : ""}
                </a>
                {/* Separate flex items, so the Latin and Arabic pieces cannot reorder each other. */}
                <p className="flex flex-wrap gap-x-1.5 text-xs text-muted">
                  <span dir="ltr">
                    {site}
                    {host ? ` (${host})` : ""}
                  </span>
                  {savedOn ? (
                    <>
                      <span aria-hidden="true">·</span>
                      <span>نسخة محفوظة</span>
                      <span aria-hidden="true">·</span>
                      <span lang="fr" dir="ltr">
                        copie du <time dateTime={savedOn}>{savedOn}</time>
                      </span>
                    </>
                  ) : null}
                </p>
              </div>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

function AssistantMessage({ message, streaming }: { message: UIMessage; streaming: boolean }) {
  const { text, sources, shown, searching, searchFailed, belowThreshold } = readAnswer(message);
  const lines = text.split("\n").filter((line) => line.trim() !== "");

  return (
    <article className="py-1">
      <h2 className="sr-only">
        المساعد — <span lang="fr">Assistant</span>
      </h2>
      {lines.length > 0 ? (
        <div className="space-y-2 break-words">
          {lines.map((line, i) => (
            <AnswerLine key={i} line={line} sources={sources} />
          ))}
        </div>
      ) : null}

      {streaming && (searching || lines.length === 0) ? <Searching /> : null}

      {searchFailed ? (
        <p role="alert" className="mt-2 text-sm text-error">
          البحث ما خدمش توّا. <span aria-hidden="true">·</span>{" "}
          <span lang="fr" dir="ltr">
            La recherche n&apos;a pas fonctionné.
          </span>
        </p>
      ) : null}

      {belowThreshold && !searching && lines.length > 0 ? (
        <p role="note" className="mt-3 rounded-md bg-notice-bg px-3 py-2 text-sm text-notice-ink">
          ما لقيناش معلومة واضحة على السؤال هذا في الصفحات الرسمية المحفوظة. اتّصل بالإدارة المعنيّة باش تتأكّد.
          <span lang="fr" dir="ltr" className="mt-1 block">
            Aucun passage assez proche de cette question dans les pages officielles enregistrées. Contactez
            l&apos;administration concernée pour confirmer.
          </span>
        </p>
      ) : null}

      {lines.length > 0 ? <Sources items={shown} /> : null}
    </article>
  );
}

function UserMessage({ message }: { message: UIMessage }) {
  const text = message.parts.map((part) => (part.type === "text" ? part.text : "")).join("");
  return (
    <article className="ms-auto w-fit max-w-[85%] rounded-lg bg-tint px-3.5 py-2">
      <h2 className="sr-only">
        إنت — <span lang="fr">Vous</span>
      </h2>
      <p dir="auto" className="whitespace-pre-wrap break-words">
        {text}
      </p>
    </article>
  );
}

export default function Page() {
  const { messages, sendMessage, status, error, stop, regenerate } = useChat();
  const [input, setInput] = useState("");
  const endRef = useRef<HTMLDivElement>(null);

  const busy = status === "submitted" || status === "streaming";
  // After an error the field stays usable, so a failed answer never locks the page.
  const canAsk = status === "ready" || status === "error";
  const last = messages[messages.length - 1];

  // Keep the newest text in view while the answer streams in, unless the reader scrolled back up.
  useEffect(() => {
    if (messages.length === 0) return;
    const page = document.documentElement;
    const nearBottom = window.innerHeight + window.scrollY >= page.scrollHeight - 320;
    if (status === "submitted" || nearBottom) endRef.current?.scrollIntoView({ block: "end" });
  }, [messages, status]);

  function ask(text: string) {
    const question = text.trim();
    if (!question || !canAsk) return;
    sendMessage({ text: question });
    setInput("");
  }

  return (
    <div className="mx-auto flex min-h-dvh w-full max-w-2xl flex-col px-4">
      <header className="pt-8 pb-5">
        <h1 className="text-xl font-semibold tracking-tight">
          Derja e-Access
        </h1>
        <p className="mt-2 text-[0.95rem] text-muted">
          إسأل على الإجراءات الإدارية بالدارجة، بالعربية ولا بالفرنسية. الإجابة تجي كان من المواقع الرسمية، ومعاها
          المصادر.
        </p>
        <p lang="fr" dir="ltr" className="mt-1 text-sm text-muted">
          Posez votre question sur une démarche administrative en derja, en arabe ou en français. La réponse vient
          uniquement des pages officielles, avec leurs sources.
        </p>
      </header>

      <main className="flex flex-1 flex-col">
        {messages.length === 0 ? (
          <section aria-labelledby="examples-title" className="border-t border-line pt-5">
            <h2 id="examples-title" className="text-xs font-semibold tracking-wide text-muted">
              أمثلة <span aria-hidden="true">·</span>{" "}
              <span lang="fr" dir="ltr">
                Exemples
              </span>
            </h2>
            <ul className="mt-3 flex flex-col gap-2">
              {EXAMPLES.map((example) => (
                <li key={example.text}>
                  <button
                    type="button"
                    lang={example.lang}
                    dir="auto"
                    disabled={!canAsk}
                    onClick={() => ask(example.text)}
                    className="w-full cursor-pointer rounded-lg border border-line bg-surface px-3.5 py-2.5 text-start text-[0.95rem] hover:border-accent disabled:cursor-default disabled:opacity-60"
                  >
                    {example.text}
                  </button>
                </li>
              ))}
            </ul>
          </section>
        ) : null}

        <div
          role="log"
          aria-live="polite"
          aria-busy={busy}
          aria-label="المحادثة — Conversation"
          className="flex flex-1 flex-col gap-5 pb-6"
        >
          {messages.map((message) =>
            message.role === "user" ? (
              <UserMessage key={message.id} message={message} />
            ) : (
              <AssistantMessage key={message.id} message={message} streaming={busy && message === last} />
            ),
          )}

          {/* Sent, but the answer has not started arriving yet. */}
          {status === "submitted" && last?.role === "user" ? <Searching /> : null}

          {status === "error" ? (
            <div role="alert" className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-error">
              <p>
                صار مشكل وما نجّمناش نجاوبو. <span aria-hidden="true">·</span>{" "}
                <span lang="fr" dir="ltr">
                  Une erreur est survenue, la réponse n&apos;a pas pu être générée.
                </span>
              </p>
              <button
                type="button"
                onClick={() => regenerate()}
                className="cursor-pointer rounded border border-current px-2 py-0.5 font-medium"
              >
                عاود <span aria-hidden="true">·</span>{" "}
                <span lang="fr" dir="ltr">
                  Réessayer
                </span>
              </button>
              {error?.message ? <span className="sr-only">{error.message}</span> : null}
            </div>
          ) : null}

          <div ref={endRef} className="scroll-mb-40" />
        </div>
      </main>

      <footer className="sticky bottom-0 border-t border-line bg-paper pt-3 pb-4">
        <form
          className="flex items-stretch gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            ask(input);
          }}
        >
          <label htmlFor="question" className="sr-only">
            سؤالك — Votre question
          </label>
          <input
            id="question"
            type="text"
            // An empty field follows the page (right-to-left); once there is text, its own script decides.
            dir={input ? "auto" : "rtl"}
            value={input}
            onChange={(event) => setInput(event.target.value)}
            disabled={!canAsk}
            maxLength={500}
            autoComplete="off"
            enterKeyHint="send"
            placeholder="أكتب سؤالك / Votre question"
            className="min-w-0 flex-1 rounded-lg border border-line bg-surface px-3.5 py-2.5 text-base placeholder:text-muted disabled:opacity-60"
          />
          {busy ? (
            <button
              type="button"
              onClick={() => stop()}
              className="shrink-0 cursor-pointer rounded-lg border border-line bg-surface px-4 font-medium text-ink hover:border-accent"
            >
              وقّف
              <span lang="fr" dir="ltr" className="hidden sm:inline">
                {" "}
                · Arrêter
              </span>
              <span lang="fr" className="sr-only sm:hidden">
                {" "}
                Arrêter
              </span>
            </button>
          ) : (
            <button
              type="submit"
              disabled={!canAsk || input.trim() === ""}
              className="shrink-0 cursor-pointer rounded-lg bg-accent px-4 font-medium text-accent-ink disabled:cursor-default disabled:opacity-50"
            >
              ابعث
              <span lang="fr" dir="ltr" className="hidden sm:inline">
                {" "}
                · Envoyer
              </span>
              <span lang="fr" className="sr-only sm:hidden">
                {" "}
                Envoyer
              </span>
            </button>
          )}
        </form>
        <p className="mt-2 text-xs text-muted">
          الإجابات مأخوذة من نسخ محفوظة من المواقع الرسمية؛ ثبّت ديما من المصدر.
          <span lang="fr" dir="ltr" className="block">
            Réponses tirées de copies des pages officielles ; vérifiez toujours la source.
          </span>
        </p>
      </footer>
    </div>
  );
}
