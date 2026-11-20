// The local store: chunks read from a JSONL file, word search with an in-memory BM25 index,
// and meaning search by comparing the query vector with every stored vector.
// Good for a few thousand chunks; beyond that use the Neon store.
import fs from "node:fs";
import path from "node:path";
import { tokenize } from "./normalize";
import type { Chunk, EmbeddingsFile, Hit, Lang, ProcedureInfo, Store } from "./types";

const K1 = 1.5;
const B = 0.75;

/** Thrown when neither data/chunks.jsonl nor fixtures/chunks.jsonl can be read. The API answers 503 `index_not_built`. */
export class IndexNotBuiltError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "IndexNotBuiltError";
  }
}

type Posting = { docs: number[]; tfs: number[] };

type Embeddings = {
  signature: string;
  model: string;
  dim: number;
  /** rows[i] is the position in `chunks` of the i-th stored vector. */
  rows: Int32Array;
  /** All vectors back to back, each scaled to length 1 so a dot product is the cosine similarity. */
  data: Float32Array;
};

type LocalIndex = {
  signature: string;
  file: string;
  usingFixtures: boolean;
  chunks: Chunk[];
  byId: Map<string, number>;
  postings: Map<string, Posting>;
  docLength: Float64Array;
  averageLength: number;
  procedures: ProcedureInfo[];
  embeddingsFile: string;
  embeddings: Embeddings | null;
};

const cache = globalThis as typeof globalThis & { __ragLocalIndex?: LocalIndex };

function signatureOf(file: string): string | null {
  try {
    const stat = fs.statSync(file);
    return `${file}:${stat.size}:${stat.mtimeMs}`;
  } catch {
    return null;
  }
}

/** data/ by default. `RAG_DATA_DIR=fixtures` forces the fixtures; any other value is ignored (used to test against known content). */
function locate(): { file: string; signature: string; usingFixtures: boolean } {
  // Statically scoped paths, so the production build bundles only data/ and fixtures/ (not the whole project).
  const dataDir = process.env.RAG_DATA_DIR === "fixtures" ? path.join(process.cwd(), "fixtures") : path.join(process.cwd(), "data");
  const candidates = [path.join(dataDir, "chunks.jsonl"), path.join(process.cwd(), "fixtures", "chunks.jsonl")];
  for (const [i, file] of candidates.entries()) {
    const signature = signatureOf(file);
    if (signature) return { file, signature, usingFixtures: i === 1 || path.basename(dataDir) === "fixtures" };
  }
  throw new IndexNotBuiltError(`No chunks found. Looked for ${candidates.join(" and ")}. Run "npm run chunk" first.`);
}

function readChunks(file: string): Chunk[] {
  const chunks: Chunk[] = [];
  const seen = new Set<string>();
  let skipped = 0;
  for (const line of fs.readFileSync(file, "utf8").split("\n")) {
    if (!line.trim()) continue;
    try {
      const chunk = JSON.parse(line) as Chunk;
      if (typeof chunk.chunk_id !== "string" || typeof chunk.text !== "string" || seen.has(chunk.chunk_id)) {
        skipped++;
        continue;
      }
      seen.add(chunk.chunk_id);
      chunks.push(chunk);
    } catch {
      skipped++; // a half-written last line while the file is being produced
    }
  }
  if (skipped > 0) console.warn(`store-local: skipped ${skipped} unreadable or duplicate line(s) in ${file}`);
  return chunks;
}

function build(file: string, signature: string, usingFixtures: boolean): LocalIndex {
  const chunks = readChunks(file);
  const byId = new Map<string, number>();
  const postings = new Map<string, Posting>();
  const docLength = new Float64Array(chunks.length);
  const procedures = new Map<string, ProcedureInfo>();
  let total = 0;

  chunks.forEach((chunk, doc) => {
    byId.set(chunk.chunk_id, doc);

    const counts = new Map<string, number>();
    const tokens = tokenize(`${chunk.title} ${chunk.section} ${chunk.text}`);
    for (const token of tokens) counts.set(token, (counts.get(token) ?? 0) + 1);
    for (const [token, tf] of counts) {
      let posting = postings.get(token);
      if (!posting) postings.set(token, (posting = { docs: [], tfs: [] }));
      posting.docs.push(doc);
      posting.tfs.push(tf);
    }
    docLength[doc] = tokens.length;
    total += tokens.length;

    const info = procedures.get(chunk.procedure_id);
    if (info) {
      info.chunks++;
      if (!info.langs.includes(chunk.lang)) info.langs.push(chunk.lang);
    } else {
      procedures.set(chunk.procedure_id, {
        procedure_id: chunk.procedure_id,
        title: chunk.title,
        source: chunk.source,
        langs: [chunk.lang] as Lang[],
        chunks: 1,
      });
    }
  });

  return {
    signature,
    file,
    usingFixtures,
    chunks,
    byId,
    postings,
    docLength,
    averageLength: chunks.length > 0 ? total / chunks.length : 0,
    procedures: [...procedures.values()].map((p) => ({ ...p, langs: [...p.langs].sort() })),
    embeddingsFile: path.join(path.dirname(file), "embeddings.json"),
    embeddings: null,
  };
}

/** The index, rebuilt only when the chunks file changes on disk. */
function getIndex(): LocalIndex {
  const { file, signature, usingFixtures } = locate();
  const cached = cache.__ragLocalIndex;
  if (cached && cached.signature === signature) return cached;
  const index = build(file, signature, usingFixtures);
  cache.__ragLocalIndex = index;
  return index;
}

/** Vectors are loaded on the first dense search, and again only if embeddings.json changes. */
function getEmbeddings(index: LocalIndex): Embeddings | null {
  const signature = signatureOf(index.embeddingsFile);
  if (!signature) return (index.embeddings = null);
  if (index.embeddings?.signature === signature) return index.embeddings;

  const file = JSON.parse(fs.readFileSync(index.embeddingsFile, "utf8")) as EmbeddingsFile;
  if (!Array.isArray(file.ids) || !Array.isArray(file.vectors) || file.ids.length !== file.vectors.length) {
    throw new Error(`${index.embeddingsFile}: "ids" and "vectors" must be arrays of the same length`);
  }
  const dim = file.dim ?? file.vectors[0]?.length ?? 0;
  const rows: number[] = [];
  const data = new Float32Array(file.ids.length * dim);
  let kept = 0;
  file.ids.forEach((id, i) => {
    const doc = index.byId.get(id);
    const vector = file.vectors[i];
    if (doc === undefined || !vector || vector.length !== dim) return; // vector of a chunk that no longer exists
    let sum = 0;
    for (let d = 0; d < dim; d++) sum += vector[d] * vector[d];
    const length = Math.sqrt(sum) || 1;
    for (let d = 0; d < dim; d++) data[kept * dim + d] = vector[d] / length;
    rows.push(doc);
    kept++;
  });
  index.embeddings = { signature, model: file.model, dim, rows: Int32Array.from(rows), data: data.subarray(0, kept * dim) };
  return index.embeddings;
}

function lexical(index: LocalIndex, normalizedQueries: string[], limit: number): Hit[] {
  // All query variants are pooled into one bag of distinct words: a chunk that matches the user's words
  // AND the glossary's formal equivalents scores higher than one that matches a single variant.
  const terms = new Set<string>();
  for (const query of normalizedQueries) for (const token of tokenize(query)) terms.add(token);

  const n = index.chunks.length;
  const scores = new Float64Array(n);
  const touched: number[] = [];
  for (const term of terms) {
    const posting = index.postings.get(term);
    if (!posting) continue;
    const df = posting.docs.length;
    const idf = Math.log(1 + (n - df + 0.5) / (df + 0.5)); // always positive
    for (let i = 0; i < df; i++) {
      const doc = posting.docs[i];
      const tf = posting.tfs[i];
      const lengthRatio = index.averageLength > 0 ? index.docLength[doc] / index.averageLength : 1;
      if (scores[doc] === 0) touched.push(doc);
      scores[doc] += (idf * tf * (K1 + 1)) / (tf + K1 * (1 - B + B * lengthRatio));
    }
  }
  return touched
    .sort((a, b) => scores[b] - scores[a] || a - b)
    .slice(0, limit)
    .map((doc) => ({ chunk: index.chunks[doc], score: scores[doc] }));
}

function dense(index: LocalIndex, queryEmbedding: number[], limit: number): Hit[] {
  const embeddings = getEmbeddings(index);
  if (!embeddings || embeddings.rows.length === 0) return [];
  const { dim, data, rows } = embeddings;
  if (queryEmbedding.length !== dim) {
    throw new Error(`Query vector has ${queryEmbedding.length} dimensions, stored vectors have ${dim}. Run "npm run ingest" again.`);
  }
  let sum = 0;
  for (const x of queryEmbedding) sum += x * x;
  const length = Math.sqrt(sum) || 1;
  const query = Float32Array.from(queryEmbedding, (x) => x / length);

  const scored: { doc: number; score: number }[] = new Array(rows.length);
  for (let r = 0; r < rows.length; r++) {
    let dot = 0;
    const offset = r * dim;
    for (let d = 0; d < dim; d++) dot += data[offset + d] * query[d];
    scored[r] = { doc: rows[r], score: dot };
  }
  return scored
    .sort((a, b) => b.score - a.score || a.doc - b.doc)
    .slice(0, limit)
    .map(({ doc, score }) => ({ chunk: index.chunks[doc], score }));
}

export function createLocalStore(): Store {
  return {
    name: "local",
    async lexical(normalizedQueries, limit) {
      return lexical(getIndex(), normalizedQueries, limit);
    },
    async dense(queryEmbedding, limit) {
      return dense(getIndex(), queryEmbedding, limit);
    },
    async stats() {
      const index = getIndex();
      return {
        chunks: index.chunks.length,
        procedures: index.procedures,
        sources: index.chunks.reduce<Record<string, number>>((acc, c) => ((acc[c.source] = (acc[c.source] ?? 0) + 1), acc), {}),
        // Cheap check: the vectors themselves are only read when a dense search needs them.
        hasEmbeddings: index.embeddings ? index.embeddings.rows.length > 0 : fs.existsSync(index.embeddingsFile),
      };
    },
  };
}
