"use client";

import type { UIMessage } from "ai";
import { useState } from "react";
import { Icon } from "./mark";

// What the `retrieve` tool in app/api/chat/route.ts sends back.
export type Passage = { n: number; title: string; section: string; source: string; source_url: string; saved_on: string };
type RetrieveOutput = { results: Passage[]; below_threshold: boolean };
type RetrieveInput = { query?: string; raw_query?: string };

export const SITE_NAMES: Record<string, string> = {
  khadamet: "Khadamet",
  sicad: "SICAD",
  interieur: "Ministère de l'Intérieur",
  iort: "JORT · IORT",
  idaraty: "Idaraty",
  manual: "Saved page",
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

type Search = { state: string; query: string; found: number; below: boolean };

/** Everything the page needs from one assistant message. */
function readAnswer(message: UIMessage) {
  const sources = new Map<number, Passage>();
  const texts: string[] = [];
  const searches: Search[] = [];
  let belowThreshold = false;
  let searchFailed = false;

  for (const part of message.parts) {
    if (part.type === "text") {
      if (part.text) texts.push(part.text);
    } else if (part.type === "tool-retrieve") {
      const input = (part.input ?? {}) as RetrieveInput;
      const output = part.state === "output-available" ? (part.output as RetrieveOutput) : null;
      searches.push({
        state: part.state,
        query: input.query ?? input.raw_query ?? "",
        found: output?.results?.length ?? 0,
        below: Boolean(output?.below_threshold),
      });
      // The last search decides: a second, better search clears the first one's warning.
      searchFailed = part.state === "output-error";
      if (output) {
        belowThreshold = Boolean(output.below_threshold);
        for (const passage of output.results ?? []) sources.set(passage.n, passage);
      }
    }
  }

  const text = texts.join("\n").replace(/\*\*/g, "").replace(/^#+\s*/gm, "");
  const cited = new Set<number>();
  for (const match of text.matchAll(CITATION)) for (const n of match[1].split(/[,،]/)) cited.add(Number(n));

  // Show the passages the answer points to. If it cites nothing, show what was found,
  // except when the search came back weak: then the list would only mislead.
  const all = [...sources.values()].sort((a, b) => a.n - b.n);
  const citedSources = all.filter((s) => cited.has(s.n));
  const shown = citedSources.length > 0 ? citedSources : belowThreshold ? [] : all;
  const searching = searches.some((s) => s.state === "input-streaming" || s.state === "input-available");

  return { text, sources, shown, searches, searching, searchFailed, belowThreshold };
}

function Cite({ n, source }: { n: number; source?: Passage }) {
  const cls =
    "mx-0.5 inline-flex h-[1.15rem] min-w-[1.15rem] items-center justify-center rounded-[5px] bg-panel-2 px-1 align-[0.12em] text-[0.68rem] font-semibold leading-none text-ink-2 no-underline ring-1 ring-line-2 transition-colors";
  if (!source) return <span dir="ltr" className={cls}>{n}</span>;
  return (
    <a
      dir="ltr"
      href={source.source_url}
      target="_blank"
      rel="noreferrer"
      title={`${source.title}${source.section ? ` — ${source.section}` : ""}`}
      aria-label={`المصدر ${n}: ${source.title}`}
      className={`${cls} hover:bg-accent hover:text-accent-ink hover:ring-accent`}
    >
      {n}
    </a>
  );
}

/** One line of text with [n] turned into links to the passages. */
function Inline({ text, sources }: { text: string; sources: Map<number, Passage> }) {
  const pieces: React.ReactNode[] = [];
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    if (match.index > last) pieces.push(text.slice(last, match.index));
    for (const raw of match[1].split(/[,،]/)) {
      const n = Number(raw);
      pieces.push(<Cite key={`${match.index}-${n}`} n={n} source={sources.get(n)} />);
    }
    last = match.index + match[0].length;
  }
  if (last < text.length) pieces.push(text.slice(last));
  return <>{pieces}</>;
}

type Block =
  | { kind: "p"; text: string }
  | { kind: "h"; text: string }
  | { kind: "ul" | "ol"; items: string[] };

const BULLET = /^\s*[-•*]\s+/;
const NUMBER = /^\s*(\d+|[٠-٩]+)[.)-]\s+/;

/** The model writes plain lines, "- " bullets and "1. " steps. Group them into blocks. */
function toBlocks(text: string): Block[] {
  const blocks: Block[] = [];
  for (const raw of text.split("\n")) {
    const line = raw.trimEnd();
    if (!line.trim()) continue;
    const kind = BULLET.test(line) ? "ul" : NUMBER.test(line) ? "ol" : null;
    if (kind) {
      const item = line.replace(kind === "ul" ? BULLET : NUMBER, "");
      const prev = blocks[blocks.length - 1];
      if (prev && prev.kind === kind) prev.items.push(item);
      else blocks.push({ kind, items: [item] });
    } else if (/[:：]\s*$/.test(line) && line.length < 80) {
      blocks.push({ kind: "h", text: line.trim() });
    } else {
      blocks.push({ kind: "p", text: line.trim() });
    }
  }
  return blocks;
}

function Prose({ text, sources, streaming }: { text: string; sources: Map<number, Passage>; streaming: boolean }) {
  const blocks = toBlocks(text);
  return (
    <div className="space-y-3 break-words text-[0.97rem] leading-8 text-ink">
      {blocks.map((b, i) => {
        const caret = streaming && i === blocks.length - 1 ? " caret" : "";
        if (b.kind === "h")
          return (
            <p key={i} dir="auto" className={`pt-1 font-semibold text-ink${caret}`}>
              <Inline text={b.text} sources={sources} />
            </p>
          );
        if (b.kind === "p")
          return (
            <p key={i} dir="auto" className={caret.trim()}>
              <Inline text={b.text} sources={sources} />
            </p>
          );
        const List = b.kind === "ol" ? "ol" : "ul";
        return (
          <List
            key={i}
            dir="auto"
            className={`space-y-1.5 ps-5 marker:text-faint ${b.kind === "ol" ? "list-decimal" : "list-disc"}`}
          >
            {b.items.map((item, j) => (
              <li key={j} className={caret && j === b.items.length - 1 ? "caret" : ""}>
                <Inline text={item} sources={sources} />
              </li>
            ))}
          </List>
        );
      })}
    </div>
  );
}

function SearchSteps({ searches, streaming }: { searches: Search[]; streaming: boolean }) {
  if (searches.length === 0) return null;
  return (
    <ul className="mb-3 space-y-1.5" aria-label="البحث في المصادر">
      {searches.map((s, i) => {
        const running = s.state === "input-streaming" || s.state === "input-available";
        return (
          <li key={i} className="rise flex min-w-0 items-center gap-2 text-[0.8rem] text-muted">
            {running && streaming ? (
              <span aria-hidden="true" className="pulse-dot size-1.5 shrink-0 rounded-full bg-accent-2" />
            ) : (
              <Icon name="search" size={13} className="shrink-0 text-faint" />
            )}
            <span className={running && streaming ? "shimmer" : ""}>
              {running ? "نلوّج في الصفحات الرسمية" : s.state === "output-error" ? "البحث ما خدمش" : `لقيت ${s.found} مقاطع`}
            </span>
            {s.query ? (
              <span dir="auto" className="min-w-0 truncate rounded-md bg-panel px-1.5 py-0.5 text-[0.75rem] text-faint ring-1 ring-line">
                {s.query}
              </span>
            ) : null}
          </li>
        );
      })}
    </ul>
  );
}

function Sources({ items }: { items: Passage[] }) {
  if (items.length === 0) return null;
  return (
    <section className="rise mt-5">
      <h3 className="mb-2 text-[0.72rem] font-medium tracking-wide text-faint">
        المصادر <span aria-hidden="true">·</span> <span lang="fr" dir="ltr">Sources</span>
      </h3>
      <ol className="grid gap-2 sm:grid-cols-2">
        {items.map((s) => {
          const site = SITE_NAMES[s.source] ?? s.source;
          const host = hostname(s.source_url);
          return (
            <li key={s.n} className="min-w-0">
              <a
                href={s.source_url}
                target="_blank"
                rel="noreferrer"
                className="group flex h-full min-w-0 gap-2.5 rounded-xl bg-panel p-2.5 ring-1 ring-line transition-colors hover:bg-panel-2 hover:ring-line-2"
              >
                <span
                  dir="ltr"
                  className="flex size-5 shrink-0 items-center justify-center rounded-[5px] bg-panel-2 text-[0.68rem] font-semibold text-ink-2 ring-1 ring-line-2 group-hover:bg-accent group-hover:text-accent-ink group-hover:ring-accent"
                >
                  {s.n}
                </span>
                <span className="min-w-0 flex-1">
                  <span dir="auto" className="line-clamp-2 block text-[0.82rem] leading-5 text-ink">
                    {s.title}
                    {s.section ? <span className="text-muted"> — {s.section}</span> : null}
                  </span>
                  <span className="mt-1 flex flex-wrap items-center gap-x-1.5 text-[0.7rem] text-faint">
                    <span dir="ltr">{site}</span>
                    {host ? (
                      <>
                        <span aria-hidden="true">·</span>
                        <span dir="ltr">{host}</span>
                      </>
                    ) : null}
                    {s.saved_on ? (
                      <>
                        <span aria-hidden="true">·</span>
                        <span dir="ltr">
                          <time dateTime={s.saved_on.slice(0, 10)}>{s.saved_on.slice(0, 10)}</time>
                        </span>
                      </>
                    ) : null}
                  </span>
                </span>
                <Icon name="link" size={13} className="mt-0.5 shrink-0 text-faint group-hover:text-ink-2" />
              </a>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

export function AssistantMessage({ message, streaming }: { message: UIMessage; streaming: boolean }) {
  const { text, sources, shown, searches, searching, searchFailed, belowThreshold } = readAnswer(message);
  const hasText = text.trim().length > 0;
  const writing = streaming && !searching;

  return (
    <article className="min-w-0">
      <h2 className="sr-only">المساعد</h2>
      <SearchSteps searches={searches} streaming={streaming} />

      {hasText ? <Prose text={text} sources={sources} streaming={writing} /> : null}
      {streaming && !hasText && !searching ? <Thinking /> : null}

      {searchFailed && !streaming ? (
        <p role="alert" className="mt-3 text-sm text-error">
          البحث ما خدمش توّا. عاود بعد شوية.
        </p>
      ) : null}

      {belowThreshold && !streaming && hasText ? (
        <p role="note" className="rise mt-4 rounded-xl bg-notice px-3.5 py-2.5 text-[0.85rem] leading-6 text-notice-ink">
          ما لقيناش معلومة واضحة على السؤال هذا في الصفحات الرسمية المحفوظة. اتّصل بالإدارة المعنيّة باش تتأكّد.
        </p>
      ) : null}

      {hasText && !streaming ? <Sources items={shown} /> : null}
      {hasText && !streaming ? <CopyAnswer text={text} sources={shown} /> : null}
    </article>
  );
}

/** Copies the answer as plain text, with the sources' links at the end. */
function CopyAnswer({ text, sources }: { text: string; sources: Passage[] }) {
  const [copied, setCopied] = useState(false);
  const plain =
    text.trim() +
    (sources.length ? `\n\nالمصادر:\n${sources.map((s) => `[${s.n}] ${s.title} — ${s.source_url}`).join("\n")}` : "");
  return (
    <div className="mt-3 flex">
      <button
        type="button"
        onClick={async () => {
          try {
            await navigator.clipboard.writeText(plain);
            setCopied(true);
            setTimeout(() => setCopied(false), 1600);
          } catch {
            setCopied(false);
          }
        }}
        aria-label={copied ? "تنسخت" : "انسخ الإجابة"}
        className="flex cursor-pointer items-center gap-1.5 rounded-lg px-2 py-1 text-[0.75rem] text-faint transition-colors hover:bg-hover hover:text-ink"
      >
        <Icon name={copied ? "check" : "copy"} size={13} />
        <span>{copied ? "تنسخت" : "انسخ"}</span>
      </button>
    </div>
  );
}

export function Thinking() {
  return (
    <p role="status" className="flex items-center gap-2 text-[0.85rem] text-muted">
      <span aria-hidden="true" className="pulse-dot size-1.5 rounded-full bg-accent-2" />
      <span className="shimmer">نخمّم…</span>
    </p>
  );
}

export function UserMessage({ message }: { message: UIMessage }) {
  const text = message.parts.map((p) => (p.type === "text" ? p.text : "")).join("");
  return (
    <article className="flex justify-end">
      <h2 className="sr-only">إنت</h2>
      <p
        dir="auto"
        className="max-w-[85%] rounded-2xl rounded-se-md bg-user px-4 py-2.5 text-[0.95rem] leading-7 whitespace-pre-wrap break-words text-ink ring-1 ring-line"
      >
        {text}
      </p>
    </article>
  );
}
