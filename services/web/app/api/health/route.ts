// GET /api/health — is the knowledge base loaded, and from where.
import { connection } from "next/server";
import { getStore } from "@/lib/store";

// No `export const runtime = "nodejs"`: not supported when cacheComponents is on (see next.config.ts).

export async function GET() {
  // The answer depends on files or a database that change after the build: wait for a real request,
  // otherwise Next.js would compute this once at build time and serve it forever.
  await connection();
  const embedModel = process.env.EMBED_MODEL ?? "gemini-embedding-001";
  try {
    const store = await getStore();
    const stats = await store.stats();
    return Response.json({
      status: "ok",
      chunks: stats.chunks,
      procedures: stats.procedures.length,
      store: store.name,
      has_embeddings: stats.hasEmbeddings,
      embed_model: embedModel,
      llm_model: process.env.LLM_PROVIDER === "deepseek" ? "deepseek-flash" : (process.env.LLM_MODEL ?? "gemini-3.5-flash"),
      sources: stats.sources,
    });
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    const notBuilt = error instanceof Error && error.name === "IndexNotBuiltError";
    return Response.json(
      {
        status: "error",
        error: notBuilt ? "index_not_built" : "internal_error",
        detail,
        chunks: 0,
        procedures: 0,
        store: process.env.DATABASE_URL ? "neon" : "local",
        has_embeddings: false,
        embed_model: embedModel,
      },
      { status: 503 },
    );
  }
}
