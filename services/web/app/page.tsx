"use client";

import { Chat, useChat } from "@ai-sdk/react";
import type { UIMessage } from "ai";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { AssistantMessage, Thinking, UserMessage } from "./ui/answer";
import { Composer } from "./ui/composer";
import { ModeSwitch, ReadAloud, VoicePanel, type InputMode } from "./ui/access";
import { SignPanel } from "./ui/sign";
import { loadConversations, newId, saveConversations, titleOf, type Conversation } from "./ui/history";
import { Icon, Mark } from "./ui/mark";
import { EXAMPLES, Sidebar } from "./ui/sidebar";
import { SourcesView } from "./ui/sources-view";
import { ThemeToggle } from "./ui/theme";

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
  const [mode, setMode] = useState<InputMode>("text");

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

  const persist = useCallback((id: string, messages: UIMessage[]) => {
    if (messages.length === 0) return;
    setConversations((list) => {
      const old = list.find((c) => c.id === id);
      // Same messages as already saved (e.g. just reopened): keep its place in the list.
      if (old && old.messages === messages) return list;
      const rest = list.filter((c) => c.id !== id);
      const next = [{ id, title: titleOf(messages), updatedAt: Date.now(), messages }, ...rest];
      saveConversations(next);
      return next;
    });
  }, []);

  // One live Chat per conversation, kept here rather than inside the chat view. Switching conversations
  // used to unmount the view, and the SDK stops an unmounted chat: an answer still streaming was lost.
  // Now it keeps streaming in the background and is saved when it finishes.
  const [chats] = useState(() => new Map<string, Chat<UIMessage>>());
  const chatFor = (id: string): Chat<UIMessage> => {
    let chat = chats.get(id);
    if (!chat) {
      chat = new Chat<UIMessage>({
        id,
        messages: conversations.find((c) => c.id === id)?.messages ?? [],
        onFinish: ({ messages }) => persist(id, messages),
      });
      chats.set(id, chat);
    }
    return chat;
  };

  function startNew(question?: string) {
    setActiveId(newId());
    setView("chat");
    setDrawer(false);
    setPending(question ?? null);
  }

  function remove(id: string) {
    chats.get(id)?.stop();
    chats.delete(id);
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
          <div className="flex items-center gap-0.5">
            <ThemeToggle />
            <button
              type="button"
              onClick={() => startNew()}
              aria-label="محادثة جديدة"
              title="محادثة جديدة"
              className="flex size-8 cursor-pointer items-center justify-center rounded-lg text-muted hover:bg-hover hover:text-ink"
            >
              <Icon name="new" size={16} />
            </button>
          </div>
        </header>

        {view === "sources" ? (
          <div className="min-h-0 flex-1 overflow-y-auto">
            <SourcesView counts={health?.sources ?? null} />
          </div>
        ) : activeId ? (
          <ChatPane
            key={activeId}
            id={activeId}
            chat={chatFor(activeId)}
            hello={hello}
            model={health?.llm_model ?? "gemini-3.5-flash"}
            pending={pending}
            onPendingUsed={() => setPending(null)}
            onSave={persist}
            mode={mode}
            onMode={setMode}
          />
        ) : null}
      </main>
    </div>
  );
}

type PaneProps = {
  id: string;
  chat: Chat<UIMessage>;
  hello: string;
  model: string;
  pending: string | null;
  onPendingUsed: () => void;
  onSave: (id: string, messages: UIMessage[]) => void;
  mode: InputMode;
  onMode: (m: InputMode) => void;
};

const textOf = (m: UIMessage | undefined) => m?.parts.map((p) => (p.type === "text" ? p.text : "")).join("") ?? "";

function ChatPane({ id, chat, hello, model, pending, onPendingUsed, onSave, mode, onMode }: PaneProps) {
  const { messages, sendMessage, status, stop, regenerate, error } = useChat({ chat });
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

  // Save as the answer arrives (at most every 600 ms), so a reload or a closed tab loses nothing.
  // A finished answer is saved at once; the Chat's onFinish also saves answers that end in the background.
  const lastSave = useRef(0);
  useEffect(() => {
    if (messages.length === 0) return;
    const settled = status === "ready" || status === "error";
    const wait = settled ? 0 : Math.max(0, 600 - (Date.now() - lastSave.current));
    const timer = setTimeout(() => {
      lastSave.current = Date.now();
      onSave(id, messages);
    }, wait);
    return () => clearTimeout(timer);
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

  const inputArea = (tall: boolean) => (
    <>
      <ModeSwitch mode={mode} onMode={onMode} />
      {mode === "sign" ? (
        <SignPanel onAsk={ask} disabled={!canAsk} compact={!tall} />
      ) : mode === "voice" ? (
        <VoicePanel onAsk={ask} disabled={!canAsk} compact={!tall} />
      ) : (
        <Composer
          value={input}
          onChange={setInput}
          onSend={() => ask(input)}
          onStop={stop}
          busy={busy}
          disabled={!canAsk}
          model={model}
          autoFocus={tall}
          tall={tall}
        />
      )}
    </>
  );
  const answered = status === "ready" && last?.role === "assistant" ? textOf(last) : "";

  if (messages.length === 0) {
    return (
      <div className="flex min-h-0 flex-1 flex-col items-center overflow-y-auto px-4">
        <div className="flex w-full max-w-[44rem] flex-1 flex-col justify-center pb-[12vh]">
          <h1 className="rise flex items-center justify-center gap-3 text-[1.85rem] font-normal tracking-tight text-ink sm:text-[2.2rem]">
            <Mark size={34} />
            <span>{hello}</span>
          </h1>
          <p className="rise mx-auto mt-2 mb-7 max-w-[34rem] text-center text-[0.92rem] leading-7 text-muted">
            إسأل على أي إجراء إداري تونسي بالدارجة، بالعربية ولا بالفرنسية. الإجابة تجي كان من الصفحات الرسمية، ومعاها المصدر.
          </p>
          {inputArea(true)}
          <p className="mt-3 text-center text-[0.74rem] text-faint">
            الإجابات من نسخ محفوظة من المواقع الرسمية، وتنجم تغلط. ثبّت ديما من المصدر.
          </p>
          <ul className="mt-8 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            {EXAMPLES.map((e) => (
              <li key={e.text} className="min-w-0">
                <button
                  type="button"
                  onClick={() => ask(e.text)}
                  className="group flex h-full w-full min-w-0 cursor-pointer items-start gap-3 rounded-2xl bg-panel p-3.5 text-start ring-1 ring-line transition hover:-translate-y-px hover:ring-line-2 hover:shadow-soft"
                >
                  <span className="flex size-8 shrink-0 items-center justify-center rounded-xl bg-accent-soft text-accent">
                    <Icon name={e.icon} size={16} />
                  </span>
                  <span className="min-w-0 flex-1">
                    <span className="block text-[0.86rem] font-medium text-ink">{e.topic}</span>
                    <span lang={e.lang} dir="auto" className="mt-0.5 block truncate text-[0.8rem] text-muted group-hover:text-ink-2">
                      {e.text}
                    </span>
                  </span>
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
          {answered && mode === "voice" ? <ReadAloud key={last.id} text={answered} /> : null}
          {/* A saved question whose answer never arrived (tab closed, network cut): offer to ask again. */}
          {status === "ready" && last?.role === "user" ? (
            <div className="flex flex-wrap items-center gap-3 text-[0.85rem] text-muted">
              <span>الإجابة ما وصلتش.</span>
              <button
                type="button"
                onClick={() => regenerate()}
                className="cursor-pointer rounded-full px-3 py-0.5 text-ink ring-1 ring-line-2 hover:bg-hover"
              >
                إسأل من جديد
              </button>
            </div>
          ) : null}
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
          {inputArea(false)}
          <p className="mt-2 text-center text-[0.7rem] text-faint">ثبّت ديما من المصدر الرسمي قبل ما تتنقّل.</p>
        </div>
      </div>
    </>
  );
}
