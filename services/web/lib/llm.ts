// Which model writes the answers. Default: Gemini on Vertex AI. Set LLM_PROVIDER=deepseek to switch.
import { vertex } from "./vertex";
import { deepSeek } from "@ai-sdk/deepseek";
import type { JSONValue, LanguageModel } from "ai";

export type ChatModel = {
  model: LanguageModel;
  providerOptions: Record<string, Record<string, JSONValue>>;
};

export function chatModel(): ChatModel {
  if (process.env.LLM_PROVIDER === "deepseek") {
    return {
      model: deepSeek("deepseek-flash"),
      providerOptions: { deepseek: { thinking: { type: "disabled" } } },
    };
  }

  return {
    model: vertex()(process.env.LLM_MODEL ?? "gemini-3.8-flash"),
    // "low" is the lowest level this model accepts ("minimal" is rejected).
    providerOptions: { vertex: { thinkingConfig: { thinkingLevel: "low" } } },
  };
}
