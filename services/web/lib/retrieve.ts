// Hybrid search: word search + meaning search, fused by reciprocal rank. Port of rag.retrieve (ai_docs/rag/PLAN.md).
import { expandQuery } from "./glossary";
import { arabiziToArabic, looksArabizi, normalize } from "./normalize";
import { getStore } from "./store";
import type { Chunk, Hit, RetrieveOptions, RetrieveResult, ScoredChunk } from "./types";

/** How many candidates each leg contributes to the fusion. */
const LEG_SIZE = 30;
/** Reciprocal rank fusion constant: score = Σ 1 / (RRF_K + rank). */
const RRF_K = 60;
const DEFAULT_TOP_K = 5;
const MAX_TOP_K = 20;
/** Names written in `retrievers`, as in ai_docs/rag/API.md. */
const LEXICAL = "bm25";
const DENSE = "dense";

/** Today's date in Tunisia, as YYYY-MM-DD. */
function today(): string {
  return new Intl.DateTimeFormat("en-CA", { timeZone: "Africa/Tunis" }).format(new Date());
}

/** In force on `asOf`: valid_from ≤ asOf < valid_to (a missing bound always passes), and not abrogated. */
export function inForce(chunk: Chunk, asOf: string): boolean {
  if (chunk.status === "abrogated") return false;
  const day = asOf.slice(0, 10);
  if (chunk.valid_from && chunk.valid_from.slice(0, 10) > day) return false;
  if (chunk.valid_to && chunk.valid_to.slice(0, 10) <= day) return false;
  return true;
}

/** Keeps the first of each group of strings that normalize to the same text; drops empty ones. */
function distinct(texts: (string | null | undefined)[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const text of texts) {
    const key = normalize(text ?? "");
    if (!key || seen.has(key)) continue;
    seen.add(key);
    out.push(text!.trim());
  }
  return out;
}

/**
 * The question as typed and as rewritten, plus what is added to them:
 * a rough Arabic-script version of Arabizi text, and the glossary's formal names.
 */
export function buildVariants(query: string, rawQuery?: string | null): { base: string[]; expanded: string[] } {
  const base = distinct([query, rawQuery]);
  const converted = base.filter(looksArabizi).map(arabiziToArabic);
  const known = distinct([...base, ...converted]);
  // Glossary names that one of the variants already contains add nothing.
  const said = known.map((text) => ` ${normalize(text)} `);
  const fromGlossary = known.flatMap(expandQuery).filter((name) => !said.some((text) => text.includes(` ${normalize(name)} `)));
  const expanded = distinct([...known, ...fromGlossary]).slice(base.length);
  return { base, expanded };
}

function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`timed out after ${ms} ms`)), ms);
    promise.then(
      (value) => (clearTimeout(timer), resolve(value)),
      (error) => (clearTimeout(timer), reject(error)),
    );
  });
}

export async function retrieve(opts: RetrieveOptions): Promise<RetrieveResult> {
  const started = performance.now();
  const mode = opts.mode ?? "hybrid";
  const requested = Number.isFinite(opts.top_k) ? Math.floor(opts.top_k as number) : DEFAULT_TOP_K;
  const topK = Math.min(MAX_TOP_K, Math.max(1, requested));
  const asOf = opts.as_of || today();

  const { base, expanded } = buildVariants(opts.query, opts.raw_query);
  const variants = [...base, ...expanded];
  const finish = (results: ScoredChunk[], belowThreshold: boolean): RetrieveResult => ({
    results,
    expanded_queries: expanded,
    below_threshold: belowThreshold,
    latency_ms: Math.round(performance.now() - started),
  });
  if (base.length === 0) return finish([], true);

  const store = await getStore();
  const keep = (hit: Hit) =>
    inForce(hit.chunk, asOf) &&
    (!opts.procedure_id || hit.chunk.procedure_id === opts.procedure_id) &&
    (!opts.source || hit.chunk.source === opts.source);
  // The store cannot filter, so more candidates are fetched than needed and filtered here, before ranks are
  // assigned. A procedure or source filter can discard most candidates, hence the larger pool.
  const pool = opts.procedure_id || opts.source ? LEG_SIZE * 10 : LEG_SIZE * 2;

  const lexicalLeg = async (): Promise<Hit[]> => {
    if (mode === "dense") return [];
    const hits = await store.lexical(distinct(variants.map(normalize)), pool);
    return hits.filter(keep).slice(0, LEG_SIZE);
  };

  // Meaning search needs stored vectors and credentials for the embedding model. When either is missing,
  // or the model is slow to answer, this leg is skipped and the answer comes from word search alone.
  const denseLeg = async (): Promise<Hit[]> => {
    if (mode === "lexical") return [];
    try {
      if (store.name === "local" && !(await store.stats()).hasEmbeddings) return [];
      const run = async () => {
        const { embedTexts } = await import("./embed");
        const [vector] = await embedTexts([opts.query], "query");
        return store.dense(vector, pool);
      };
      const hits = await withTimeout(run(), Number(process.env.RAG_DENSE_TIMEOUT_MS ?? 8000));
      return hits.filter(keep).slice(0, LEG_SIZE);
    } catch (error) {
      // Always logged: a silent fallback would hide a broken sign-in or index in production.
      console.warn("retrieve: dense search skipped:", (error as Error)?.message ?? error);
      return [];
    }
  };

  const [lexicalHits, denseHits] = await Promise.all([lexicalLeg(), denseLeg()]);

  // Reciprocal rank fusion: a chunk's score is the sum of 1 / (60 + its rank) over the legs that found it.
  const fused = new Map<string, ScoredChunk & { bestRank: number }>();
  const legs: [string, Hit[]][] = [
    [LEXICAL, lexicalHits],
    [DENSE, denseHits],
  ];
  for (const [name, hits] of legs) {
    hits.forEach((hit, i) => {
      const rank = i + 1;
      const entry = fused.get(hit.chunk.chunk_id);
      if (entry) {
        entry.score += 1 / (RRF_K + rank);
        entry.retrievers.push(name);
        entry.bestRank = Math.min(entry.bestRank, rank);
      } else {
        fused.set(hit.chunk.chunk_id, { ...hit.chunk, score: 1 / (RRF_K + rank), retrievers: [name], bestRank: rank });
      }
    });
  }
  const results: ScoredChunk[] = [...fused.values()]
    .sort((a, b) => b.score - a.score || a.bestRank - b.bestRank || a.chunk_id.localeCompare(b.chunk_id))
    .slice(0, topK)
    .map((entry) => {
      const { bestRank, ...chunk } = entry;
      void bestRank;
      return chunk;
    });

  // below_threshold = "nothing relevant was found": the caller must refuse or hand off instead of answering.
  let belowThreshold: boolean;
  if (results.length === 0) {
    belowThreshold = true;
  } else if (denseHits.length > 0) {
    // Meaning search ran: its best cosine similarity is the most reliable signal.
    belowThreshold = denseHits[0].score < Number(process.env.RAG_MIN_SCORE ?? 0.64);
  } else {
    // Word search only. The floor depends on how the store scores:
    // - local store (BM25, k1 1.5, b 0.75, idf = ln(1 + (N - df + 0.5) / (df + 0.5))): one occurrence of a word
    //   in a chunk of average length scores exactly its idf, so 1.0 is one match on a word present in about a third
    //   of the chunks (idf ≈ 1.1). Rarer words score well above it: a word present in 7% of the chunks ≈ 2.7.
    //   Below 1.0, the only matches are words that are almost everywhere ("خدمة", "شروط", "ملف"...),
    //   which says nothing about the question.
    // - Neon store (ts_rank_cd, values far below 1): no floor, any word match counts.
    // RAG_MIN_LEXICAL overrides both. This is a weak signal either way: a question that shares one ordinary
    // word with a chunk passes. The cosine threshold above is the one to tune on the evaluation.
    const floor = Number(process.env.RAG_MIN_LEXICAL ?? (store.name === "local" ? 1.0 : 0));
    belowThreshold = lexicalHits.length === 0 || lexicalHits[0].score < floor;
  }

  return finish(results, belowThreshold);
}
