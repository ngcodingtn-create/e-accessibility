// Which model writes the answers. Default: Gemini on Vertex AI. Set LLM_PROVIDER=deepseek to switch.
import { vertex } from "./vertex";
import { deepSeek } from "@ai-sdk/deepseek";
import type { JSONValue, LanguageModel } from "ai";

export type ChatModel = {
  model: LanguageModel;
  providerOptions: Record<string, Record<string, JSONValue>>;
};

/**
 * gemini-3.5-flash is the default: on 20 Nov 2026 it answered in about 1 s on every call, while
 * gemini-3.8-flash varied from 1.2 s to 26.5 s for the same one-word prompt (5 calls each, Vertex `global`).
 */
export const DEFAULT_MODEL = "gemini-3.5-flash";

export function chatModel(): ChatModel {
  if (process.env.LLM_PROVIDER === "deepseek") {
    return {
      model: deepSeek("deepseek-flash"),
      providerOptions: { deepseek: { thinking: { type: "disabled" } } },
    };
  }

  const id = process.env.LLM_MODEL ?? DEFAULT_MODEL;
  // gemini-3.8-flash rejects "minimal"; "low" is its lowest level. Override with LLM_THINKING.
  const thinkingLevel = process.env.LLM_THINKING ?? (id.includes("3.8") ? "low" : "minimal");
  return {
    model: vertex()(id),
    providerOptions: { vertex: { thinkingConfig: { thinkingLevel } } },
  };
}
