// Embeds every chunk and writes data/embeddings.json; also fills Neon when DATABASE_URL is set.
//   npm run ingest            only chunks whose text changed are sent to the embedding model
//   npm run ingest -- --force embed everything again
// Reads data/chunks.jsonl (from `npm run chunk`), or fixtures/chunks.jsonl if that file is missing.
import { createHash } from "node:crypto";
import { access, mkdir, readFile, rename, writeFile } from "node:fs/promises";
import path from "node:path";
import { neon } from "@neondatabase/serverless";
import { EMBED_DIM, EMBED_MODEL, embedTexts } from "../lib/embed";
import { tokenize } from "../lib/normalize";
import type { Chunk, EmbeddingsFile } from "../lib/types";

const ROOT = process.cwd();
const DATA = path.join(ROOT, "data");
const CHUNK_FILES = [path.join(DATA, "chunks.jsonl"), path.join(ROOT, "fixtures", "chunks.jsonl")];
const EMBEDDINGS_FILE = path.join(DATA, "embeddings.json");
const HASHES_FILE = path.join(DATA, "embeddings.hashes.json");
/** Texts handed to embedTexts at a time; progress is saved to disk after each group. */
const GROUP = 400;
/** Rows per INSERT sent to Neon (each row carries a 768-number vector, about 7 kB). */
const DB_BATCH = 100;

/** Sidecar of data/embeddings.json: what each stored vector was computed from. */
type HashesFile = { model: string; dim: number; hashes: Record<string, string> };

const exists = (file: string) => access(file).then(() => true, () => false);
const rel = (file: string) => path.relative(ROOT, file).replace(/\\/g, "/");
const seconds = (since: number) => `${((Date.now() - since) / 1000).toFixed(1)} s`;
const round5 = (x: number) => Math.round(x * 1e5) / 1e5 || 0; // `|| 0` turns -0 into 0

/** The text that gets embedded: "<title> — <section>\n<text>", without repeating a heading the text already starts with. */
function embedInput(chunk: Chunk): string {
  const heading = chunk.section ? `${chunk.title} — ${chunk.section}` : chunk.title;
  return chunk.text.startsWith(heading) ? chunk.text : `${heading}\n${chunk.text}`;
}

const hashOf = (input: string) => createHash("sha256").update(input).digest("hex");

async function readJson<T>(file: string): Promise<T | null> {
  try {
    return JSON.parse(await readFile(file, "utf8")) as T;
  } catch {
    return null;
  }
}

async function readChunks(): Promise<{ file: string; chunks: Chunk[] }> {
  for (const file of CHUNK_FILES) {
    if (!(await exists(file))) continue;
    const chunks: Chunk[] = [];
    const seen = new Set<string>();
    const lines = (await readFile(file, "utf8")).split(/\r?\n/);
    lines.forEach((line, index) => {
      if (!line.trim()) return;
      let chunk: Chunk;
      try {
        chunk = JSON.parse(line) as Chunk;
      } catch {
        throw new Error(`${rel(file)} line ${index + 1} is not valid JSON`);
      }
      if (!chunk.chunk_id || typeof chunk.text !== "string") {
        throw new Error(`${rel(file)} line ${index + 1} has no chunk_id or text`);
      }
      if (seen.has(chunk.chunk_id)) throw new Error(`${rel(file)} line ${index + 1}: duplicate chunk_id ${chunk.chunk_id}`);
      seen.add(chunk.chunk_id);
      chunks.push(chunk);
    });
    return { file, chunks };
  }
  console.error(
    `No chunks found. Looked for ${CHUNK_FILES.map(rel).join(" and ")}.\nRun \`npm run scrape\` then \`npm run chunk\` first.`,
  );
  process.exit(1);
}

/** Writes embeddings.json and its sidecar for the chunks that have a vector, in chunk order. */
async function save(chunks: Chunk[], vectors: Map<string, number[]>, hashes: Map<string, string>) {
  const ids = chunks.map((chunk) => chunk.chunk_id).filter((id) => vectors.has(id));
  const embeddings: EmbeddingsFile = {
    model: EMBED_MODEL,
    dim: EMBED_DIM,
    ids,
    vectors: ids.map((id) => vectors.get(id)!),
  };
  const sidecar: HashesFile = {
    model: EMBED_MODEL,
    dim: EMBED_DIM,
    hashes: Object.fromEntries(ids.map((id) => [id, hashes.get(id)!])),
  };
  await mkdir(DATA, { recursive: true });
  // Write to a temporary name first so a reader never sees a half-written file.
  await writeFile(`${EMBEDDINGS_FILE}.tmp`, JSON.stringify(embeddings));
  await rename(`${EMBEDDINGS_FILE}.tmp`, EMBEDDINGS_FILE);
  await writeFile(HASHES_FILE, JSON.stringify(sidecar));
  return ids.length;
}

async function syncNeon(url: string, chunks: Chunk[], vectors: Map<string, number[]>) {
  const sql = neon(url);
  const [found] = await sql.query("SELECT to_regclass('public.chunks') IS NOT NULL AS ready");
  if (!found?.ready) {
    console.error("Neon: table `chunks` does not exist yet. Run `npm run db:setup`, then `npm run ingest` again.");
    process.exit(1);
  }

  const noNul = (value: string) => value.replace(/\u0000/g, ""); // Postgres text cannot hold NUL
  let written = 0;
  for (let start = 0; start < chunks.length; start += DB_BATCH) {
    const rows = chunks.slice(start, start + DB_BATCH).map((chunk) => {
      const vector = vectors.get(chunk.chunk_id);
      return {
        chunk_id: chunk.chunk_id,
        source: chunk.source,
        procedure_id: chunk.procedure_id,
        lang: chunk.lang,
        title: noNul(chunk.title),
        section: noNul(chunk.section ?? ""),
        text: noNul(chunk.text),
        source_url: chunk.source_url,
        saved_on: chunk.saved_on,
        valid_from: chunk.valid_from ?? null,
        valid_to: chunk.valid_to ?? null,
        status: chunk.status ?? "unknown",
        text_norm: noNul(tokenize(chunk.text).join(" ")),
        embedding: vector ? `[${vector.join(",")}]` : null,
      };
    });
    // One JSON parameter per batch; Postgres unpacks it into rows.
    await sql.query(
      `INSERT INTO chunks (chunk_id, source, procedure_id, lang, title, section, text, source_url,
                           saved_on, valid_from, valid_to, status, text_norm, embedding)
       SELECT r.chunk_id, r.source, r.procedure_id, r.lang, r.title, r.section, r.text, r.source_url,
              r.saved_on, r.valid_from, r.valid_to, r.status, r.text_norm, r.embedding::vector
       FROM jsonb_to_recordset($1::jsonb) AS r(
         chunk_id text, source text, procedure_id text, lang text, title text, section text, text text,
         source_url text, saved_on text, valid_from text, valid_to text, status text, text_norm text, embedding text)
       ON CONFLICT (chunk_id) DO UPDATE SET
         source = EXCLUDED.source, procedure_id = EXCLUDED.procedure_id, lang = EXCLUDED.lang,
         title = EXCLUDED.title, section = EXCLUDED.section, text = EXCLUDED.text,
         source_url = EXCLUDED.source_url, saved_on = EXCLUDED.saved_on, valid_from = EXCLUDED.valid_from,
         valid_to = EXCLUDED.valid_to, status = EXCLUDED.status, text_norm = EXCLUDED.text_norm,
         embedding = EXCLUDED.embedding`,
      [JSON.stringify(rows)],
    );
    written += rows.length;
    process.stdout.write(`\rNeon: upserted ${written}/${chunks.length}`);
  }
  process.stdout.write("\n");

  const removed = await sql.query(
    `DELETE FROM chunks
     WHERE chunk_id NOT IN (SELECT jsonb_array_elements_text($1::jsonb))
     RETURNING chunk_id`,
    [JSON.stringify(chunks.map((chunk) => chunk.chunk_id))],
  );
  const [total] = await sql.query("SELECT count(*)::int AS chunks, count(embedding)::int AS embedded FROM chunks");
  return { written, removed: removed.length, total: Number(total.chunks), embedded: Number(total.embedded) };
}

async function main() {
  const force = process.argv.includes("--force");
  const started = Date.now();

  const { file, chunks } = await readChunks();
  if (chunks.length === 0) {
    console.error(`${rel(file)} is empty, nothing to ingest.`);
    process.exit(1);
  }
  console.log(`Read ${chunks.length} chunks from ${rel(file)}`);

  // What we already have from a previous run.
  const vectors = new Map<string, number[]>();
  const hashes = new Map<string, string>();
  const previous = force ? null : await readJson<EmbeddingsFile>(EMBEDDINGS_FILE);
  const previousHashes = force ? null : await readJson<HashesFile>(HASHES_FILE);
  const usable =
    previous?.model === EMBED_MODEL &&
    previous.dim === EMBED_DIM &&
    previousHashes?.model === EMBED_MODEL &&
    previousHashes.dim === EMBED_DIM &&
    previous.ids.length === previous.vectors.length;
  const previousVectors = new Map<string, number[]>();
  if (usable) previous.ids.forEach((id, index) => previousVectors.set(id, previous.vectors[index]));

  const inputs = new Map<string, string>();
  const todo: Chunk[] = [];
  for (const chunk of chunks) {
    const input = embedInput(chunk);
    const hash = hashOf(input);
    inputs.set(chunk.chunk_id, input);
    const old = previousVectors.get(chunk.chunk_id);
    if (old && old.length === EMBED_DIM && previousHashes?.hashes[chunk.chunk_id] === hash) {
      vectors.set(chunk.chunk_id, old);
      hashes.set(chunk.chunk_id, hash);
    } else {
      todo.push(chunk);
    }
  }
  const reused = vectors.size;
  const dropped = usable ? previous.ids.filter((id) => !inputs.has(id)).length : 0;
  console.log(`Model ${EMBED_MODEL}, ${EMBED_DIM} dimensions: ${reused} vectors reused, ${todo.length} to embed, ${dropped} old ones dropped`);

  const embedStarted = Date.now();
  try {
    for (let start = 0; start < todo.length; start += GROUP) {
      const group = todo.slice(start, start + GROUP);
      const result = await embedTexts(group.map((chunk) => inputs.get(chunk.chunk_id)!), "document");
      group.forEach((chunk, index) => {
        vectors.set(chunk.chunk_id, result[index].map(round5));
        hashes.set(chunk.chunk_id, hashOf(inputs.get(chunk.chunk_id)!));
      });
      console.log(`Embedded ${Math.min(start + GROUP, todo.length)}/${todo.length} (${seconds(embedStarted)})`);
      if (start + GROUP < todo.length) await save(chunks, vectors, hashes); // keep progress if a later group fails
    }
  } catch (error) {
    const kept = await save(chunks, vectors, hashes);
    console.error(`Embedding failed: ${String((error as Error).message).replace(/\s+/g, " ").slice(0, 300)}`);
    console.error(`Saved the ${kept} vectors done so far to ${rel(EMBEDDINGS_FILE)}. Run \`npm run ingest\` again to continue.`);
    process.exit(1);
  }
  const embedTime = seconds(embedStarted);

  const writeStarted = Date.now();
  const saved = await save(chunks, vectors, hashes);
  console.log(`Wrote ${rel(EMBEDDINGS_FILE)}: ${saved} vectors (embedding ${embedTime}, writing ${seconds(writeStarted)})`);

  const url = process.env.DATABASE_URL;
  if (url) {
    const dbStarted = Date.now();
    const result = await syncNeon(url, chunks, vectors);
    console.log(
      `Neon: ${result.written} rows upserted, ${result.removed} stale rows deleted, table now has ${result.total} rows (${result.embedded} with a vector) in ${seconds(dbStarted)}`,
    );
  } else {
    console.log("Neon: skipped, DATABASE_URL is not set (retrieval reads the local files).");
  }
  console.log(`Done in ${seconds(started)}`);
}

main().catch((error) => {
  console.error(`ingest failed: ${(error as Error).message}`);
  process.exit(1);
});
