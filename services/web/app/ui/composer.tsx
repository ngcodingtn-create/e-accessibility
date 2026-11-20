"use client";

import { useEffect, useRef } from "react";
import { Icon } from "./mark";

type Props = {
  value: string;
  onChange: (value: string) => void;
  onSend: () => void;
  onStop: () => void;
  busy: boolean;
  disabled: boolean;
  model: string;
  autoFocus?: boolean;
  tall?: boolean;
};

/** The question box: grows with the text, Enter sends, Shift+Enter adds a line. */
export function Composer({ value, onChange, onSend, onStop, busy, disabled, model, autoFocus, tall }: Props) {
  const ref = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 220)}px`;
  }, [value]);

  useEffect(() => {
    if (autoFocus) ref.current?.focus();
  }, [autoFocus]);

  const canSend = !disabled && !busy && value.trim().length > 0;

  return (
    <form
      className="rounded-[22px] bg-panel p-1.5 ring-1 ring-line shadow-[0_0_0_6px_rgba(255,255,255,0.015),0_20px_60px_-20px_rgba(0,0,0,0.9)] transition focus-within:ring-line-2"
      onSubmit={(e) => {
        e.preventDefault();
        if (canSend) onSend();
      }}
    >
      <label htmlFor="question" className="sr-only">
        سؤالك
      </label>
      <textarea
        id="question"
        ref={ref}
        rows={tall ? 3 : 1}
        dir={value ? "auto" : "rtl"}
        value={value}
        maxLength={800}
        disabled={disabled}
        enterKeyHint="send"
        placeholder="إسأل على أي إجراء إداري… بالدارجة، بالعربية ولا بالفرنسية"
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            if (canSend) onSend();
          }
        }}
        className={`block w-full resize-none bg-transparent px-3.5 pt-2.5 text-[0.95rem] leading-7 text-ink placeholder:text-faint focus:outline-none disabled:opacity-60 ${tall ? "min-h-[5.5rem]" : "min-h-[2.75rem]"}`}
      />
      <div className="flex items-center justify-between gap-2 px-1.5 pb-1 pt-1">
        <span className="flex items-center gap-1.5 rounded-full px-2 py-1 text-[0.72rem] text-faint">
          <Icon name="sources" size={13} />
          <span>4 مواقع رسمية</span>
        </span>
        <div className="flex items-center gap-2">
          <span dir="ltr" className="text-[0.74rem] text-muted">
            {model.replace(/^gemini-/i, "Gemini ").replace(/-flash/i, " Flash").replace(/-/g, " ")}
          </span>
          {busy ? (
            <button
              type="button"
              onClick={onStop}
              aria-label="وقّف الإجابة"
              title="وقّف"
              className="flex size-8 cursor-pointer items-center justify-center rounded-full bg-ink text-stage transition hover:bg-ink-2"
            >
              <Icon name="stop" size={14} />
            </button>
          ) : (
            <button
              type="submit"
              disabled={!canSend}
              aria-label="ابعث السؤال"
              title="ابعث"
              className="flex size-8 cursor-pointer items-center justify-center rounded-full bg-accent text-accent-ink transition hover:bg-accent-2 disabled:cursor-default disabled:bg-panel-2 disabled:text-faint"
            >
              <Icon name="send" size={15} />
            </button>
          )}
        </div>
      </div>
    </form>
  );
}
