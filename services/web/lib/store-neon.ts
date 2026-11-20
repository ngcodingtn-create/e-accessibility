// Store backed by Neon Postgres: word search on the `tsv` column, meaning search with pgvector.
// Table and indexes: db/schema.sql. Rows are written by scripts/ingest.ts.
import { neon } from "@neondatabase/serverless";
import type { Chunk, Hit, ProcedureInfo, Store } from "./types";
import { tokenize } from "./normalize";

const COLUMNS =
  "chunk_id, source, procedure_id, lang, title, section, text, source_url, saved_on, valid_from, valid_to, status";
/** Upper bound on distinct words sent to Postgres in one search. */
const MAX_TOKENS = 64;
/** BM25 parameters, the same as lib/store-local.ts. */
const K1 = 1.5;
const B = 0.75;
/** pgvector's HNSW index returns at most `hnsw.ef_search` rows (default 40). */
const DEFAULT_EF_SEARCH = 40;

type Row = Record<string, unknown>;

function toHit(row: Row): Hit {
  const chunk: Chunk = {
    chunk_id: row.chunk_id as string,
    source: row.source as string,
    procedure_id: row.procedure_id as string,
    lang: row.lang as Chunk["lang"],
    title: row.title as string,
    section: (row.section as string | null) ?? "",
    text: row.text as string,
    source_url: row.source_url as string,
    saved_on: row.saved_on as string,
    valid_from: (row.valid_from as string | null) ?? null,
    valid_to: (row.valid_to as string | null) ?? null,
    status: row.status as Chunk["status"],
  };
  return { chunk, score: Number(row.score) };
}

/**
 * All distinct words of all queries, joined with OR, in to_tsquery syntax.
 * Words keep only letters, digits and combining marks and are quoted, so nothing typed by a
 * user can be read as a tsquery operator. Returns null when no usable word is left.
 */
export function toOrTsquery(normalizedQueries: string[]): string | null {
  const tokens = new Set<string>();
  for (const query of normalizedQueries) {
    // Same stemming as the indexed text (scripts/ingest.ts stores tokenize(text)), so "جواز" matches "الجواز".
    for (const word of tokenize(query)) {
      for (const token of word.split(/[^\p{L}\p{N}\p{M}]+/u)) {
        if (token.length >= 2 && tokens.size < MAX_TOKENS) tokens.add(token);
      }
    }
  }
  if (tokens.size === 0) return null;
  return [...tokens].map((token) => `'${token}'`).join(" | ");
}

export function createNeonStore(): Store {
  const url = process.env.DATABASE_URL;
  if (!url) throw new Error("DATABASE_URL is not set, so the Neon store cannot be used.");
  const sql = neon(url);

  return {
    name: "neon",

    async lexical(normalizedQueries, limit) {
      const tsquery = toOrTsquery(normalizedQueries);
      if (!tsquery || limit <= 0) return [];
      const terms = tsquery.split(" | ").map((t) => t.slice(1, -1));
      // BM25 in SQL, the same formula and parameters as the local store (lib/store-local.ts).
      // Postgres's own ts_rank has no inverse document frequency, so common Derja words such as
      // «لازمني» counted as much as «جواز» and Hit@1 fell from 89% to 68%.
      // tf = positions of the term in the chunk, dl = positions in the chunk, df from ts_stat.
      const rows = await sql.query(
        `WITH stats AS (
           SELECT count(*)::float AS n,
                  avg((SELECT coalesce(sum(array_length(p.positions, 1)), 0) FROM unnest(tsv) p))::float AS avgdl
           FROM chunks),
         df AS (
           SELECT word, ndoc FROM ts_stat('SELECT tsv FROM chunks') WHERE word = ANY($1::text[])),
         cand AS (
           SELECT c.chunk_id, u.lexeme, array_length(u.positions, 1)::float AS tf,
                  (SELECT sum(array_length(p.positions, 1)) FROM unnest(c.tsv) p)::float AS dl
           FROM chunks c, unnest(c.tsv) u
           WHERE c.tsv @@ to_tsquery('simple', $2) AND u.lexeme = ANY($1::text[])),
         scored AS (
           SELECT cand.chunk_id,
                  sum(ln(1 + (stats.n - df.ndoc + 0.5) / (df.ndoc + 0.5))
                      * cand.tf * (${K1} + 1)
                      / (cand.tf + ${K1} * (1 - ${B} + ${B} * cand.dl / nullif(stats.avgdl, 0)))) AS score
           FROM cand JOIN df ON df.word = cand.lexeme CROSS JOIN stats
           GROUP BY cand.chunk_id)
         SELECT ${COLUMNS.split(", ").map((c) => `c.${c}`).join(", ")}, s.score
         FROM scored s JOIN chunks c USING (chunk_id)
         ORDER BY s.score DESC, c.chunk_id
         LIMIT $3`,
        [terms, tsquery, limit],
      );
      return rows.map(toHit);
    },

    async dense(queryEmbedding, limit) {
      if (queryEmbedding.length === 0 || limit <= 0) return [];
      const text = `SELECT ${COLUMNS}, 1 - (embedding <=> $1::vector) AS score
         FROM chunks
         WHERE embedding IS NOT NULL
         ORDER BY embedding <=> $1::vector
         LIMIT $2`;
      const params = [`[${queryEmbedding.join(",")}]`, limit];
      if (limit <= DEFAULT_EF_SEARCH) return (await sql.query(text, params)).map(toHit);
      // Asking for more rows than the index returns by default: raise the setting for this query only.
      const efSearch = Math.min(1000, Math.floor(limit));
      const [, rows] = await sql.transaction([
        sql.query(`SET LOCAL hnsw.ef_search = ${efSearch}`),
        sql.query(text, params),
      ]);
      return rows.map(toHit);
    },

    async stats() {
      const [totals, groups, bySource] = await Promise.all([
        sql.query("SELECT count(*)::int AS chunks, count(embedding)::int AS embedded FROM chunks"),
        sql.query(
          `SELECT procedure_id, min(title) AS title, min(source) AS source,
                  array_agg(DISTINCT lang ORDER BY lang) AS langs, count(*)::int AS chunks
           FROM chunks
           GROUP BY procedure_id
           ORDER BY procedure_id`,
        ),
        sql.query("SELECT source, count(*)::int AS n FROM chunks GROUP BY source"),
      ]);
      const sources = Object.fromEntries(bySource.map((row) => [row.source as string, Number(row.n)]));
      const procedures: ProcedureInfo[] = groups.map((row) => ({
        procedure_id: row.procedure_id as string,
        title: row.title as string,
        source: row.source as string,
        langs: row.langs as ProcedureInfo["langs"],
        chunks: Number(row.chunks),
      }));
      const chunks = Number(totals[0]?.chunks ?? 0);
      return { chunks, procedures, hasEmbeddings: Number(totals[0]?.embedded ?? 0) > 0, sources };
    },
  };
}
