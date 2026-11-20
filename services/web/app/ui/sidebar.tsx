"use client";

import { Icon, Mark } from "./mark";
import type { Conversation } from "./history";
import { ThemeSwitch } from "./theme";

export const EXAMPLES: { lang: string; text: string; topic: string; icon: "passport" | "gavel" | "idcard" | "car" }[] = [
  { lang: "aeb-Arab", text: "شنوّة الأوراق اللي لازمني باش نعمل passeport؟", topic: "جواز السفر", icon: "passport" },
  { lang: "aeb-Latn", text: "kifech ntalla3 bita9a 3adad 3 en ligne?", topic: "بطاقة عدد 3", icon: "gavel" },
  { lang: "fr", text: "Comment renouveler ma carte d'identité nationale ?", topic: "بطاقة التعريف", icon: "idcard" },
  { lang: "ar", text: "ما هي إجراءات إحالة ملكية عربة؟", topic: "إحالة ملكية عربة", icon: "car" },
];

type Props = {
  open: boolean;
  onClose: () => void;
  view: "chat" | "sources";
  onView: (v: "chat" | "sources") => void;
  onNew: () => void;
  onExample: (text: string) => void;
  conversations: Conversation[];
  activeId: string;
  onOpen: (id: string) => void;
  onDelete: (id: string) => void;
  chunks: number | null;
};

function NavButton({ icon, label, active, onClick }: { icon: Parameters<typeof Icon>[0]["name"]; label: string; active?: boolean; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-current={active ? "page" : undefined}
      className={`flex w-full cursor-pointer items-center gap-2.5 rounded-lg px-2.5 py-1.5 text-start text-[0.86rem] transition-colors ${
        active ? "bg-hover text-ink" : "text-ink-2 hover:bg-hover hover:text-ink"
      }`}
    >
      <Icon name={icon} size={15} className="shrink-0 text-muted" />
      <span>{label}</span>
    </button>
  );
}

export function Sidebar(p: Props) {
  return (
    <>
      {/* Phone: a dimmed backdrop behind the drawer. */}
      <div
        aria-hidden="true"
        onClick={p.onClose}
        className={`fixed inset-0 z-30 bg-black/60 transition-opacity md:hidden ${p.open ? "opacity-100" : "pointer-events-none opacity-0"}`}
      />
      <aside
        aria-label="القائمة"
        className={`fixed inset-y-0 start-0 z-40 flex w-[17rem] flex-col border-e border-line bg-side transition-transform duration-200 md:static md:z-auto md:w-64 md:translate-x-0 ${
          p.open ? "visible translate-x-0" : "invisible translate-x-full md:visible md:translate-x-0"
        }`}
      >
        <div className="flex items-center justify-between px-3.5 pt-3.5 pb-2">
          <div className="flex items-center gap-2">
            <Mark size={18} />
            <span dir="ltr" className="text-[0.9rem] font-medium tracking-tight text-ink">
              Derja e-Access
            </span>
          </div>
          <button
            type="button"
            onClick={p.onClose}
            aria-label="سكّر القائمة"
            className="flex size-7 cursor-pointer items-center justify-center rounded-md text-muted hover:bg-hover hover:text-ink md:hidden"
          >
            <Icon name="close" size={15} />
          </button>
        </div>

        <nav className="space-y-0.5 px-2 pt-1">
          <NavButton icon="new" label="محادثة جديدة" onClick={p.onNew} />
          <NavButton icon="chat" label="المحادثة" active={p.view === "chat"} onClick={() => p.onView("chat")} />
          <NavButton icon="sources" label="المصادر الرسمية" active={p.view === "sources"} onClick={() => p.onView("sources")} />
        </nav>

        <div className="mt-5 min-h-0 flex-1 overflow-y-auto px-2 pb-3">
          <h2 className="px-2.5 pb-1.5 text-[0.72rem] text-faint">أمثلة</h2>
          <ul className="space-y-0.5">
            {EXAMPLES.map((e) => (
              <li key={e.text}>
                <button
                  type="button"
                  lang={e.lang}
                  dir="auto"
                  onClick={() => p.onExample(e.text)}
                  className="block w-full cursor-pointer truncate rounded-lg px-2.5 py-1.5 text-start text-[0.83rem] text-ink-2 transition-colors hover:bg-hover hover:text-ink"
                >
                  {e.text}
                </button>
              </li>
            ))}
          </ul>

          <h2 className="px-2.5 pt-5 pb-1.5 text-[0.72rem] text-faint">المحادثات</h2>
          {p.conversations.length === 0 ? (
            <p className="px-2.5 text-[0.8rem] leading-6 text-faint">المحادثات متاعك تتسجّل هوني، في المتصفّح متاعك برك.</p>
          ) : (
            <ul className="space-y-0.5">
              {p.conversations.map((c) => (
                <li key={c.id} className="group relative">
                  <button
                    type="button"
                    dir="auto"
                    onClick={() => p.onOpen(c.id)}
                    aria-current={c.id === p.activeId ? "page" : undefined}
                    className={`block w-full cursor-pointer truncate rounded-lg py-1.5 ps-2.5 pe-8 text-start text-[0.83rem] transition-colors ${
                      c.id === p.activeId ? "bg-hover text-ink" : "text-ink-2 hover:bg-hover hover:text-ink"
                    }`}
                  >
                    {c.title}
                  </button>
                  <button
                    type="button"
                    onClick={() => p.onDelete(c.id)}
                    aria-label={`فسّخ المحادثة: ${c.title}`}
                    title="فسّخ"
                    className="absolute end-1 top-1/2 flex size-6 -translate-y-1/2 cursor-pointer items-center justify-center rounded-md text-faint opacity-0 transition hover:bg-panel-2 hover:text-error focus:opacity-100 group-hover:opacity-100"
                  >
                    <Icon name="trash" size={13} />
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="flex items-center justify-between gap-2 border-t border-line px-3.5 py-3">
          <div className="flex min-w-0 items-center gap-2.5">
            <span className="flex size-7 shrink-0 items-center justify-center rounded-full bg-panel ring-1 ring-line">
              <Mark size={13} />
            </span>
            <div className="min-w-0 leading-tight">
              <p className="text-[0.8rem] text-ink-2">قاعدة المعارف</p>
              <p className="truncate text-[0.7rem] text-faint">
                {p.chunks === null ? "…" : `${p.chunks.toLocaleString("fr-FR")} مقطع · 4 مواقع`}
              </p>
            </div>
          </div>
          <ThemeSwitch />
        </div>
      </aside>
    </>
  );
}
