// POST /api/retrieve — search the knowledge base. Contract: ai_docs/rag/API.md (plus `source` and `mode`).
import { z } from "zod";
import { retrieve } from "@/lib/retrieve";

// No `export const runtime = "nodejs"`: next.config.ts turns on cacheComponents, and Next.js 16 does not
// support the `runtime` export in that mode (Node.js is the only runtime it uses).

const isoDate = z
  .string()
  .regex(/^\d{4}-\d{2}-\d{2}$/, "expected a date like 2026-10-30")
  .refine((value) => !Number.isNaN(Date.parse(value)), "not a real date");

const requestSchema = z.object({
  query: z.string().trim().min(1, "query must not be empty").max(2000),
  raw_query: z.string().max(2000).nullish(),
  procedure_id: z.string().max(200).nullish(),
  source: z.string().max(100).nullish(),
  as_of: isoDate.nullish(),
  top_k: z.number().int().min(1).max(20).optional(),
  mode: z.enum(["hybrid", "lexical", "dense"]).optional(),
});

function failure(status: number, error: string, detail: string) {
  return Response.json({ error, detail }, { status });
}

export async function POST(request: Request) {
  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return failure(400, "invalid_request", "The request body is not valid JSON.");
  }

  const parsed = requestSchema.safeParse(body);
  if (!parsed.success) {
    const detail = parsed.error.issues
      .map((issue) => `${issue.path.join(".") || "body"}: ${issue.message}`)
      .join("; ");
    return failure(400, "invalid_request", detail);
  }

  try {
    return Response.json(await retrieve(parsed.data));
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (error instanceof Error && error.name === "IndexNotBuiltError") {
      return failure(503, "index_not_built", message);
    }
    console.error("POST /api/retrieve failed:", error);
    return failure(500, "internal_error", message);
  }
}
