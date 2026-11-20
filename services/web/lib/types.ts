// The contract every module shares. Mirrors ai_docs/rag/PLAN.md, plus `source`.
export type Lang = "ar" | "fr";
export type Status = "in_force" | "abrogated" | "unknown";

export type Chunk = {
  chunk_id: string; // `${source}:${doc_slug}#${n}`
  source: string; // khadamet | sicad | interieur | iort | idaraty
  procedure_id: string; // stable slug of the service / procedure / legal text
  lang: Lang;
  title: string; // service or procedure title
  section: string; // heading the chunk falls under, "" if none
  text: string; // "<title> — <section>\n<body>", original text
  source_url: string;
  saved_on: string; // ISO date the page was fetched
  valid_from: string | null;
  valid_to: string | null;
  status: Status;
};

export type RetrieveRequest = {
  query: string; // normalized / rewritten query (formal Arabic or French works best)
  raw_query?: string | null; // what the citizen typed
  procedure_id?: string | null;
  source?: string | null;
  as_of?: string | null; // ISO date, defaults to today
  top_k?: number; // default 5
};

export type ScoredChunk = Chunk & { score: number; retrievers: string[] };

export type RetrieveResult = {
  results: ScoredChunk[];
  expanded_queries: string[];
  below_threshold: boolean;
  latency_ms: number;
};

export type RetrieveMode = "hybrid" | "lexical" | "dense";
export type RetrieveOptions = RetrieveRequest & { mode?: RetrieveMode };

export type Hit = { chunk: Chunk; score: number };
export type ProcedureInfo = { procedure_id: string; title: string; source: string; langs: Lang[]; chunks: number };

/** A place chunks live. Two implementations: local files (lib/store-local.ts) and Neon (lib/store-neon.ts). */
export interface Store {
  name: "local" | "neon";
  /** Word search. `normalizedQueries` are already passed through normalize(). Best first. */
  lexical(normalizedQueries: string[], limit: number): Promise<Hit[]>;
  /** Meaning search. `score` is cosine similarity (higher is closer). Best first. Empty if no embeddings. */
  dense(queryEmbedding: number[], limit: number): Promise<Hit[]>;
  stats(): Promise<{ chunks: number; procedures: ProcedureInfo[]; hasEmbeddings: boolean; sources: Record<string, number> }>;
}

/** data/embeddings.json, written by scripts/ingest.ts and read by the local store. */
export type EmbeddingsFile = { model: string; dim: number; ids: string[]; vectors: number[][] };
