// Checks that Google Cloud sign-in works and times the candidate models.
// Run: npm run llm:check
import { createGoogleVertex } from "@ai-sdk/google-vertex";
import { generateText, embed } from "ai";

const vertex = createGoogleVertex(
  process.env.GOOGLE_VERTEX_API_KEY
    ? { apiKey: process.env.GOOGLE_VERTEX_API_KEY }
    : { project: process.env.GOOGLE_VERTEX_PROJECT, location: process.env.GOOGLE_VERTEX_LOCATION ?? "global" },
);
const models = (process.argv[2] ?? "gemini-3.8-flash,gemini-3.5-flash-lite,gemini-4-neon,gemini-4-hydrogen").split(",");
const prompt =
  "جاوب بالدارجة التونسية في جملتين: شنوّة الوثائق اللي لازمني باش نعمل passeport؟ (إذا ما تعرفش قول ما نعرفش)";

async function main() {
  for (const id of models) {
    const t0 = Date.now();
    try {
      const { text, usage } = await generateText({ model: vertex(id), prompt, maxOutputTokens: 400 });
      console.log(`OK   ${id.padEnd(24)} ${String(Date.now() - t0).padStart(6)} ms  out=${usage?.outputTokens ?? "?"}  ${text.replace(/\s+/g, " ").slice(0, 110)}`);
    } catch (e) {
      console.log(`FAIL ${id.padEnd(24)} ${String(Date.now() - t0).padStart(6)} ms  ${String((e as Error).message).replace(/\s+/g, " ").slice(0, 160)}`);
    }
  }
  const t0 = Date.now();
  try {
    const { embedding } = await embed({
      model: vertex.embeddingModel(process.env.EMBED_MODEL ?? "gemini-embedding-001"),
      value: "جواز السفر",
      providerOptions: { vertex: { outputDimensionality: 768 } },
    });
    console.log(`OK   embedding dims=${embedding.length} ${Date.now() - t0} ms`);
  } catch (e) {
    console.log(`FAIL embedding ${String((e as Error).message).replace(/\s+/g, " ").slice(0, 200)}`);
  }
}
main();
