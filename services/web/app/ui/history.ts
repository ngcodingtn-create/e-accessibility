// Saved conversations, kept in this browser only (localStorage). Every access is guarded:
// storage can be missing or full (private windows, blocked site data), and the chat must still work.
import type { UIMessage } from "ai";

export type Conversation = { id: string; title: string; updatedAt: number; messages: UIMessage[] };

const KEY = "derja-e-access.conversations.v1";
const MAX = 40;

export function loadConversations(): Conversation[] {
  try {
    const raw = window.localStorage.getItem(KEY);
    const list = raw ? (JSON.parse(raw) as Conversation[]) : [];
    return Array.isArray(list) ? list.filter((c) => c && c.id && Array.isArray(c.messages)) : [];
  } catch {
    return [];
  }
}

export function saveConversations(list: Conversation[]) {
  try {
    window.localStorage.setItem(KEY, JSON.stringify(list.slice(0, MAX)));
  } catch {
    // Storage full or blocked: the conversation stays on screen, it just isn't remembered.
  }
}

export function titleOf(messages: UIMessage[]): string {
  const first = messages.find((m) => m.role === "user");
  const text = first?.parts.map((p) => (p.type === "text" ? p.text : "")).join(" ").trim() ?? "";
  return text.length > 60 ? `${text.slice(0, 58)}…` : text || "محادثة";
}

export function newId(): string {
  try {
    return crypto.randomUUID();
  } catch {
    return `c-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
  }
}
