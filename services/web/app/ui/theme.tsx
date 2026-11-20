"use client";

import { useSyncExternalStore } from "react";
import { Icon } from "./mark";

export type Theme = "system" | "light" | "dark";
const KEY = "derja-e-access.theme";
const listeners = new Set<() => void>();

function read(): Theme {
  try {
    const t = window.localStorage.getItem(KEY);
    return t === "light" || t === "dark" ? t : "system";
  } catch {
    return "system";
  }
}

export function setTheme(theme: Theme) {
  try {
    if (theme === "system") window.localStorage.removeItem(KEY);
    else window.localStorage.setItem(KEY, theme);
  } catch {
    // Storage blocked: the choice still applies to this page.
  }
  if (theme === "system") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
  listeners.forEach((l) => l());
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function useTheme(): Theme {
  return useSyncExternalStore(subscribe, read, () => "system");
}

const OPTIONS: { value: Theme; icon: "monitor" | "sun" | "moon"; label: string }[] = [
  { value: "system", icon: "monitor", label: "كيف الجهاز" },
  { value: "light", icon: "sun", label: "فاتح" },
  { value: "dark", icon: "moon", label: "داكن" },
];

/** Three-way switch: follow the device, light, or dark. */
export function ThemeSwitch() {
  const theme = useTheme();
  return (
    <div role="radiogroup" aria-label="المظهر" className="flex rounded-lg bg-panel-2 p-0.5 ring-1 ring-line">
      {OPTIONS.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={theme === o.value}
          aria-label={o.label}
          title={o.label}
          onClick={() => setTheme(o.value)}
          className={`flex size-7 cursor-pointer items-center justify-center rounded-md transition-colors ${
            theme === o.value ? "bg-panel text-ink shadow-soft ring-1 ring-line" : "text-faint hover:text-ink"
          }`}
        >
          <Icon name={o.icon} size={14} />
        </button>
      ))}
    </div>
  );
}

function subscribeScheme(listener: () => void) {
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  mq.addEventListener("change", listener);
  return () => mq.removeEventListener("change", listener);
}

/** Whether the device itself is set to dark. */
function useDeviceDark(): boolean {
  return useSyncExternalStore(subscribeScheme, () => window.matchMedia("(prefers-color-scheme: dark)").matches, () => false);
}

/** One button that flips between light and dark, for the top bar. */
export function ThemeToggle() {
  const theme = useTheme();
  const deviceDark = useDeviceDark();
  const isDark = theme === "dark" || (theme === "system" && deviceDark);
  return (
    <button
      type="button"
      onClick={() => setTheme(isDark ? "light" : "dark")}
      aria-label={isDark ? "المظهر الفاتح" : "المظهر الداكن"}
      title={isDark ? "فاتح" : "داكن"}
      className="flex size-8 cursor-pointer items-center justify-center rounded-lg text-muted hover:bg-hover hover:text-ink"
    >
      <Icon name={isDark ? "sun" : "moon"} size={16} />
    </button>
  );
}
