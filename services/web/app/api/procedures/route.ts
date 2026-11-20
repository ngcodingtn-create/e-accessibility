// GET /api/procedures — every procedure in the knowledge base:
// [{ procedure_id, title, source, langs, chunks }]
import { connection } from "next/server";
import { getStore } from "@/lib/store";

// No `export const runtime = "nodejs"`: not supported when cacheComponents is on (see next.config.ts).

export async function GET() {
  await connection(); // read at request time, not once at build time
  try {
    const store = await getStore();
    const { procedures } = await store.stats();
    return Response.json(
      procedures.map(({ procedure_id, title, source, langs, chunks }) => ({ procedure_id, title, source, langs, chunks })),
    );
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    if (error instanceof Error && error.name === "IndexNotBuiltError") {
      return Response.json({ error: "index_not_built", detail }, { status: 503 });
    }
    console.error("GET /api/procedures failed:", error);
    return Response.json({ error: "internal_error", detail }, { status: 500 });
  }
}
