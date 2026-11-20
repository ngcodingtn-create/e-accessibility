"use client";

import { useChat } from "@ai-sdk/react";
import type { UIMessage } from "ai";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { AssistantMessage, Thinking, UserMessage } from "./ui/answer";
import { Composer } from "./ui/composer";
import { loadConversations, newId, saveConversations, titleOf, type Conversation } from "./ui/history";
import { Icon, Mark } from "./ui/mark";
import { EXAMPLES, Sidebar } from "./ui/sidebar";
import { SourcesView } from "./ui/sources-view";

type Health = { chunks: number; llm_model?: string; sources?: Record<string, number> };

function greeting(hour: number): string {
  if (hour >= 5 && hour < 12) return "صباح الخير";
  if (hour >= 12 && hour < 18) return "نهارك زين";
  return "مساء الخير";
}

export default function Page() {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState<string>("");
  const [view, setView] = useState<"chat" | "sources">("chat");
  const [drawer, setDrawer] = useState(false);
  const [health, setHealth] = useState<Health | null>(null);
  const [hello, setHello] = useState("أهلا بيك");
  const [pending, setPending] = useState<string | null>(null);

  // Browser-only state is read after the first render, so the server HTML and the first client render match.
  useEffect(() => {
    queueMicrotask(() => {
      setConversations(loadConversations());
      setActiveId(newId());
      setHello(greeting(new Date().getHours()));
    });
    fetch("/api/health")
      .then((r) => r.json())
      .then((h: Health) => setHealth(h))
      .catch(() => setHealth(null));
  }, []);

  const active = conversations.find((c) => c.id === activeId);

  const persist = useCallback((id: string, messages: UIMessage[]) => {
    if (messages.length === 0) return;
    setConversations((list) => {
      const rest = list.filter((c) => c.id !== id);
      const next = [{ id, title: titleOf(messages), updatedAt: Date.now(), messages }, ...rest];
      saveConversations(next);
      return next;
    });
  }, []);

  function startNew(question?: string) {
    setActiveId(newId());
    setView("chat");
    setDrawer(false);
    setPending(question ?? null);
  }

  function remove(id: string) {
    setConversations((list) => {
      const next = list.filter((c) => c.id !== id);
      saveConversations(next);
      return next;
    });
    if (id === activeId) startNew();
  }

  return (
    <div className="flex h-full">
      <Sidebar
        open={drawer}
        onClose={() => setDrawer(false)}
        view={view}
        onView={(v) => {
          setView(v);
          setDrawer(false);
        }}
        onNew={() => startNew()}
        onExample={(text) => startNew(text)}
        conversations={conversations}
        activeId={activeId}
        onOpen={(id) => {
          setActiveId(id);
          setView("chat");
          setDrawer(false);
        }}
        onDelete={remove}
        chunks={health?.chunks ?? null}
      />

      <main className="relative flex min-w-0 flex-1 flex-col bg-stage">
        <header className="flex h-14 shrink-0 items-center justify-between px-3 sm:px-4">
          <button
            type="button"
            onClick={() => setDrawer(true)}
            aria-label="حلّ القائمة"
            className="flex size-8 cursor-pointer items-center justify-center rounded-lg text-muted hover:bg-hover hover:text-ink md:invisible"
          >
            <Icon name="menu" size={17} />
          </button>
          <div role="tablist" aria-label="العرض" className="flex rounded-xl bg-side p-1 ring-1 ring-line">
            {(
              [
                ["chat", "محادثة"],
                ["sources", "المصادر"],
              ] as const
            ).map(([v, label]) => (
              <button
                key={v}
                type="button"
                role="tab"
                aria-selected={view === v}
                onClick={() => setView(v)}
                className={`cursor-pointer rounded-lg px-5 py-1 text-[0.8rem] transition-colors ${
                  view === v ? "bg-panel-2 text-ink shadow-sm ring-1 ring-line-2" : "text-muted hover:text-ink"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={() => startNew()}
            aria-label="محادثة جديدة"
            title="محادثة جديدة"
            className="flex size-8 cursor-pointer items-center justify-center rounded-lg text-muted hover:bg-hover hover:text-ink"
          >
            <Icon name="new" size={16} />
          </button>
        </header>

        {view === "sources" ? (
          <div className="min-h-0 flex-1 overflow-y-auto">
            <SourcesView counts={health?.sources ?? null} />
          </div>
        ) : activeId ? (
          <ChatPane
            key={activeId}
            id={activeId}
            initial={active?.messages ?? []}
            hello={hello}
            model={health?.llm_model ?? "gemini-3.8-flash"}
            pending={pending}
            onPendingUsed={() => setPending(null)}
            onSave={persist}
          />
        ) : null}
      </main>
    </div>
  );
}

type PaneProps = {
  id: string;
  initial: UIMessage[];
  hello: string;
  model: string;
  pending: string | null;
  onPendingUsed: () => void;
  onSave: (id: string, messages: UIMessage[]) => void;
};

function ChatPane({ id, initial, hello, model, pending, onPendingUsed, onSave }: PaneProps) {
  const { messages, sendMessage, status, stop, regenerate, error } = useChat({ id, messages: initial });
  const [input, setInput] = useState("");
  const scroller = useRef<HTMLDivElement>(null);
  const stick = useRef(true);

  const busy = status === "submitted" || status === "streaming";
  const canAsk = status === "ready" || status === "error";
  const last = messages[messages.length - 1];

  // An example picked in the sidebar is sent as soon as the new conversation exists.
  useEffect(() => {
    if (pending && status === "ready" && messages.length === 0) {
      sendMessage({ text: pending });
      onPendingUsed();
    }
  }, [pending, status, messages.length, sendMessage, onPendingUsed]);

  // Save when an answer is complete (and once more if the reader stops it half-way).
  useEffect(() => {
    if (status === "ready" || status === "error") onSave(id, messages);
  }, [status, id, messages, onSave]);

  // Follow the stream while the reader is at the bottom; let them scroll back up freely.
  useLayoutEffect(() => {
    const el = scroller.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [messages, status]);

  function ask(text: string) {
    const q = text.trim();
    if (!q || !canAsk) return;
    stick.current = true;
    sendMessage({ text: q });
    setInput("");
  }

  if (messages.length === 0) {
    return (
      <div className="flex min-h-0 flex-1 flex-col items-center overflow-y-auto px-4">
        <div className="flex w-full max-w-[44rem] flex-1 flex-col justify-center pb-[12vh]">
          <h1 className="rise mb-7 flex items-center justify-center gap-3 text-[1.9rem] font-normal tracking-tight text-ink sm:text-[2.2rem]">
            <Mark size={34} />
            <span>{hello}</span>
          </h1>
          <Composer
            value={input}
            onChange={setInput}
            onSend={() => ask(input)}
            onStop={stop}
            busy={busy}
            disabled={!canAsk}
            model={model}
            autoFocus
            tall
          />
          <p className="mt-3 text-center text-[0.74rem] text-faint">
            الإجابات من نسخ محفوظة من المواقع الرسمية، وتنجم تغلط. ثبّت ديما من المصدر.
          </p>
          <ul className="mt-8 flex flex-wrap justify-center gap-2">
            {EXAMPLES.map((e) => (
              <li key={e.text}>
                <button
                  type="button"
                  lang={e.lang}
                  dir="auto"
                  onClick={() => ask(e.text)}
                  className="max-w-[20rem] cursor-pointer truncate rounded-full bg-side px-3.5 py-1.5 text-[0.8rem] text-ink-2 ring-1 ring-line transition-colors hover:bg-panel-2 hover:text-ink hover:ring-line-2"
                >
                  {e.text}
                </button>
              </li>
            ))}
          </ul>
        </div>
      </div>
    );
  }

  return (
    <>
      <div
        ref={scroller}
        onScroll={(e) => {
          const el = e.currentTarget;
          stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
        }}
        className="min-h-0 flex-1 overflow-y-auto"
      >
        <div
          role="log"
          aria-live="polite"
          aria-busy={busy}
          aria-label="المحادثة"
          className="mx-auto flex w-full max-w-[44rem] flex-col gap-7 px-4 pt-4 pb-10"
        >
          {messages.map((m) =>
            m.role === "user" ? (
              <UserMessage key={m.id} message={m} />
            ) : (
              <AssistantMessage key={m.id} message={m} streaming={busy && m === last} />
            ),
          )}
          {status === "submitted" && last?.role === "user" ? <Thinking /> : null}
          {status === "error" ? (
            <div role="alert" className="flex flex-wrap items-center gap-3 text-[0.85rem] text-error">
              <span>صار مشكل وما نجّمناش نجاوبو.</span>
              <button
                type="button"
                onClick={() => regenerate()}
                className="cursor-pointer rounded-full px-3 py-0.5 ring-1 ring-current hover:bg-panel"
              >
                عاود
              </button>
              {error?.message ? <span className="sr-only">{error.message}</span> : null}
            </div>
          ) : null}
        </div>
      </div>
      <div className="shrink-0 px-4 pb-3 pt-1">
        <div className="mx-auto w-full max-w-[44rem]">
          <Composer
            value={input}
            onChange={setInput}
            onSend={() => ask(input)}
            onStop={stop}
            busy={busy}
            disabled={!canAsk}
            model={model}
          />
          <p className="mt-2 text-center text-[0.7rem] text-faint">ثبّت ديما من المصدر الرسمي قبل ما تتنقّل.</p>
        </div>
      </div>
    </>
  );
}
