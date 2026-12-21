// POST /api/speak — one sentence in, a WAV of it read aloud out.
// Uses Gemini speech for now: the team's own Derja voice (VoxCPM) needs a GPU server.
import { generateSpeech } from "ai";
import { z } from "zod";
import { vertex } from "@/lib/vertex";

export const maxDuration = 30;

// Google limits requests per minute for each model separately, so the next one takes over when one is full.
const MODELS = [
  process.env.TTS_MODEL ?? "gemini-3.8-flash-tts",
  "gemini-2.5-flash-lite-preview-tts",
  "gemini-3.1-flash-tts-preview",
  "gemini-2.5-flash-tts",
];
const Body = z.object({ text: z.string().trim().min(1).max(600) });

export async function POST(req: Request) {
  const body = Body.safeParse(await req.json().catch(() => null));
  if (!body.success) return Response.json({ error: "Expected `text` of 1 to 600 characters." }, { status: 400 });
  for (const id of MODELS) {
    try {
      const { audio } = await generateSpeech({
        model: vertex().speechModel(id),
        text: body.data.text,
        voice: "Kore",
        maxRetries: 0,
        abortSignal: req.signal,
      });
      return new Response(new Uint8Array(audio.uint8Array), {
        headers: { "Content-Type": audio.mediaType, "Cache-Control": "no-store" },
      });
    } catch (error) {
      if (req.signal.aborted) break;
      console.error("[speak]", id, error instanceof Error ? error.message : error);
    }
  }
  return Response.json({ error: "Speech is not available right now." }, { status: 502 });
}
