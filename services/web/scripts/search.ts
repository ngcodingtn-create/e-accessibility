// Search the knowledge base from the terminal.
//   npx tsx --env-file=.env.local scripts/search.ts "<question>" [--top-k 5] [--mode hybrid|lexical|dense]
//       [--raw "<question as typed>"] [--procedure <id>] [--source <name>] [--as-of 2026-10-30] [--json]
import { retrieve } from "../lib/retrieve";
import { getStore } from "../lib/store";
import type { RetrieveMode, RetrieveOptions } from "../lib/types";

const USAGE =
  'Usage: npx tsx --env-file=.env.local scripts/search.ts "<question>" [--top-k 5] [--mode hybrid|lexical|dense]\n' +
  '       [--raw "<question as typed>"] [--procedure <id>] [--source <name>] [--as-of YYYY-MM-DD] [--json]';

function fail(message: string): never {
  console.error(`${message}\n${USAGE}`);
  process.exit(2);
}

function parseArgs(argv: string[]): { options: RetrieveOptions; json: boolean } {
  const words: string[] = [];
  const options: RetrieveOptions = { query: "" };
  let json = false;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const value = () => argv[++i] ?? fail(`${arg} needs a value.`);
    if (arg === "--top-k" || arg === "-k") {
      options.top_k = Number(value());
      if (!Number.isInteger(options.top_k) || options.top_k < 1) fail("--top-k must be a whole number, 1 or more.");
    } else if (arg === "--mode") {
      const mode = value();
      if (mode !== "hybrid" && mode !== "lexical" && mode !== "dense") fail("--mode must be hybrid, lexical or dense.");
      options.mode = mode as RetrieveMode;
    } else if (arg === "--raw") options.raw_query = value();
    else if (arg === "--procedure") options.procedure_id = value();
    else if (arg === "--source") options.source = value();
    else if (arg === "--as-of") options.as_of = value();
    else if (arg === "--json") json = true;
    else if (arg === "--help" || arg === "-h") {
      console.log(USAGE);
      process.exit(0);
    } else if (arg.startsWith("--")) fail(`Unknown option ${arg}.`);
    else words.push(arg);
  }
  options.query = words.join(" ").trim();
  if (!options.query) fail("No question given.");
  return { options, json };
}

function clip(text: string, width: number): string {
  const flat = text.replace(/\s+/g, " ").trim();
  return flat.length > width ? `${flat.slice(0, width - 1)}…` : flat;
}

async function main() {
  const { options, json } = parseArgs(process.argv.slice(2));
  const [result, store] = await Promise.all([retrieve(options), getStore()]);
  if (json) {
    console.log(JSON.stringify(result, null, 2));
    return;
  }

  const stats = await store.stats();
  console.log(
    `store: ${store.name} (${stats.chunks} chunks, ${stats.procedures.length} procedures, ` +
      `embeddings: ${stats.hasEmbeddings ? "yes" : "no"})   mode: ${options.mode ?? "hybrid"}   ${result.latency_ms} ms`,
  );
  console.log(`expanded queries: ${result.expanded_queries.length ? result.expanded_queries.join(" | ") : "(none)"}`);
  console.log(`below_threshold: ${result.below_threshold}`);
  if (result.results.length === 0) {
    console.log("No results.");
    return;
  }

  const rows = result.results.map((r, i) => [
    String(i + 1),
    r.score.toFixed(4),
    r.retrievers.join("+"),
    r.source,
    clip(r.title, 32),
    clip(r.section, 24),
    clip(r.text, 80),
  ]);
  const header = ["#", "score", "retrievers", "source", "title", "section", "text"];
  // The last column is free-width; the others are padded so the table lines up.
  const widths = header.map((h, c) => Math.max(h.length, ...rows.map((row) => row[c].length)));
  const line = (cells: string[]) =>
    cells.map((cell, c) => (c === cells.length - 1 ? cell : cell.padEnd(widths[c]))).join("  ");
  console.log("");
  console.log(line(header));
  console.log(line(widths.map((w) => "-".repeat(w))));
  for (const row of rows) console.log(line(row));
}

main().catch((error) => {
  console.error(error instanceof Error ? error.message : error);
  process.exit(1);
});
