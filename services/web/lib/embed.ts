// Turns text into vectors with Vertex AI (gemini-embedding-001, 768 dimensions).
// Used by scripts/ingest.ts (kind "document") and by retrieval (kind "query").
import { APICallError, embedMany } from "ai";
import { vertex } from "./vertex";

export const EMBED_DIM = 768;
export const EMBED_MODEL = process.env.EMBED_MODEL ?? "gemini-embedding-001";

/** Longer texts are cut here before being sent (the model reads about 2048 tokens per text). */
const MAX_CHARS = 6000;
/** The provider accepts up to 250 texts per call; we stay well under. */
const MAX_BATCH = Math.max(1, Math.min(100, Number(process.env.EMBED_BATCH) || 100));
/** A batch is also bounded by total size. Requests of 160 000 characters (about 54 000 tokens) were accepted in testing. */
const MAX_BATCH_CHARS = Number(process.env.EMBED_BATCH_CHARS) || 100_000;
const MAX_PARALLEL = Math.max(1, Number(process.env.EMBED_PARALLEL) || 4);
const MAX_ATTEMPTS = 6;

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

function statusOf(error: unknown): number | undefined {
  return APICallError.isInstance(error) ? error.statusCode : undefined;
}

/** 429 and 5xx are worth retrying, and so are network failures (no status at all). */
function isTransient(error: unknown): boolean {
  const status = statusOf(error);
  if (status !== undefined) return status === 408 || status === 429 || status >= 500;
  const text = String((error as Error)?.message ?? error);
  return /fetch failed|ECONNRESET|ETIMEDOUT|EAI_AGAIN|socket hang up|network/i.test(text);
}

/** Unit length, so a plain dot product between two vectors is their cosine similarity. */
function unit(vector: number[]): number[] {
  let sum = 0;
  for (const x of vector) sum += x * x;
  const length = Math.sqrt(sum);
  return length > 0 ? vector.map((x) => x / length) : vector;
}

async function embedBatch(values: string[], kind: "document" | "query"): Promise<number[][]> {
  for (let attempt = 1; ; attempt++) {
    try {
      const { embeddings } = await embedMany({
        model: vertex().embeddingModel(EMBED_MODEL),
        values,
        maxRetries: 0, // retries are handled here, so they are counted once
        providerOptions: {
          vertex: {
            outputDimensionality: EMBED_DIM,
            taskType: kind === "document" ? "RETRIEVAL_DOCUMENT" : "RETRIEVAL_QUERY",
            autoTruncate: true,
          },
        },
      });
      if (embeddings.length !== values.length) {
        throw new Error(`Embedding call returned ${embeddings.length} vectors for ${values.length} texts`);
      }
      for (const vector of embeddings) {
        if (vector.length !== EMBED_DIM) {
          throw new Error(`Embedding has ${vector.length} dimensions, expected ${EMBED_DIM} (model ${EMBED_MODEL})`);
        }
      }
      return embeddings.map(unit);
    } catch (error) {
      // A 400 on a batch usually means "too many texts or tokens in one request": split it and try again.
      if (statusOf(error) === 400 && values.length > 1) {
        const middle = Math.ceil(values.length / 2);
        const left = await embedBatch(values.slice(0, middle), kind);
        const right = await embedBatch(values.slice(middle), kind);
        return [...left, ...right];
      }
      if (!isTransient(error) || attempt >= MAX_ATTEMPTS) throw error;
      const wait = Math.min(30_000, 1000 * 2 ** (attempt - 1)) + Math.floor(Math.random() * 500);
      console.warn(`embed: ${statusOf(error) ?? "network error"}, retry ${attempt}/${MAX_ATTEMPTS - 1} in ${wait} ms`);
      await sleep(wait);
    }
  }
}

/** Groups texts into batches of at most MAX_BATCH items and MAX_BATCH_CHARS characters. */
function makeBatches(texts: string[]): number[][] {
  const batches: number[][] = [];
  let current: number[] = [];
  let chars = 0;
  texts.forEach((text, index) => {
    if (current.length > 0 && (current.length >= MAX_BATCH || chars + text.length > MAX_BATCH_CHARS)) {
      batches.push(current);
      current = [];
      chars = 0;
    }
    current.push(index);
    chars += text.length;
  });
  if (current.length > 0) batches.push(current);
  return batches;
}

/**
 * Embeds texts and returns one unit-length vector of EMBED_DIM numbers per text, in the same order.
 * `kind` tells the model whether the text is a stored passage or a search query.
 */
export async function embedTexts(texts: string[], kind: "document" | "query"): Promise<number[][]> {
  if (texts.length === 0) return [];
  // An empty string is rejected by the API, so it is replaced by a single space.
  const clean = texts.map((text) => (text.length > MAX_CHARS ? text.slice(0, MAX_CHARS) : text) || " ");
  const batches = makeBatches(clean);
  const out: number[][] = new Array(texts.length);

  let next = 0;
  async function worker() {
    while (next < batches.length) {
      const batch = batches[next++];
      const vectors = await embedBatch(batch.map((i) => clean[i]), kind);
      batch.forEach((textIndex, k) => (out[textIndex] = vectors[k]));
    }
  }
  await Promise.all(Array.from({ length: Math.min(MAX_PARALLEL, batches.length) }, worker));
  return out;
}
