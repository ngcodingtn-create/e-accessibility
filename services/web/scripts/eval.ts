// Measures retrieval on the gold questions, for word search, meaning search and both together.
//   npm run eval
// Reads data/gold/questions.jsonl, prints a markdown report and writes it to reports/eval.md.
import { access, mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { retrieve } from "../lib/retrieve";
import type { RetrieveMode } from "../lib/types";

const ROOT = process.cwd();
const GOLD_FILE = path.join(ROOT, "data", "gold", "questions.jsonl");
const REPORT_FILE = path.join(ROOT, "reports", "eval.md");
const MODES: RetrieveMode[] = ["lexical", "dense", "hybrid"];
/** Chunks requested per question. MRR is computed over these. */
const TOP_K = 5;
/** Questions asked at the same time. */
const PARALLEL = 4;

type Gold = {
  qid: string;
  question: string;
  lang: string;
  procedure_id: string | null; // null: the corpus has no answer (out of scope)
  source?: string | null;
};

/** Outcome of one question in one mode. `rank` is the 1-based position of the first right chunk, 0 if none. */
type Outcome = { gold: Gold; rank: number; below: boolean; latency: number; error: string | null };

const exists = (file: string) => access(file).then(() => true, () => false);
const pct = (part: number, whole: number) => (whole === 0 ? "n/a" : `${((100 * part) / whole).toFixed(1)}%`);
const mean = (values: number[]) => (values.length === 0 ? 0 : values.reduce((a, b) => a + b, 0) / values.length);

async function readGold(): Promise<Gold[]> {
  const lines = (await readFile(GOLD_FILE, "utf8")).split(/\r?\n/);
  const gold: Gold[] = [];
  lines.forEach((line, index) => {
    if (!line.trim()) return;
    try {
      const row = JSON.parse(line) as Gold;
      if (!row.question) throw new Error("no question");
      gold.push({ ...row, qid: row.qid ?? `line${index + 1}`, lang: row.lang ?? "unknown", procedure_id: row.procedure_id ?? null });
    } catch (error) {
      console.warn(`Skipping line ${index + 1} of the gold file: ${(error as Error).message}`);
    }
  });
  return gold;
}

async function ask(gold: Gold, mode: RetrieveMode): Promise<Outcome> {
  const started = Date.now();
  try {
    const result = await retrieve({ query: gold.question, raw_query: gold.question, top_k: TOP_K, mode });
    const index = gold.procedure_id === null ? -1 : result.results.findIndex((chunk) => chunk.procedure_id === gold.procedure_id);
    return { gold, rank: index + 1, below: result.below_threshold, latency: result.latency_ms ?? Date.now() - started, error: null };
  } catch (error) {
    const message = String((error as Error).message ?? error).replace(/\s+/g, " ").slice(0, 200);
    return { gold, rank: 0, below: false, latency: Date.now() - started, error: message };
  }
}

async function runMode(gold: Gold[], mode: RetrieveMode): Promise<Outcome[]> {
  const outcomes: Outcome[] = new Array(gold.length);
  let next = 0;
  async function worker() {
    while (next < gold.length) {
      const index = next++;
      outcomes[index] = await ask(gold[index], mode);
    }
  }
  await Promise.all(Array.from({ length: Math.min(PARALLEL, gold.length) }, worker));
  return outcomes;
}

function scoreRow(mode: string, lang: string, outcomes: Outcome[]): string {
  const n = outcomes.length;
  const hit1 = outcomes.filter((o) => o.rank === 1).length;
  const hit3 = outcomes.filter((o) => o.rank >= 1 && o.rank <= 3).length;
  const mrr = mean(outcomes.map((o) => (o.rank > 0 ? 1 / o.rank : 0)));
  return `| ${mode} | ${lang} | ${n} | ${pct(hit1, n)} | ${pct(hit3, n)} | ${n === 0 ? "n/a" : mrr.toFixed(3)} |`;
}

async function main() {
  if (!(await exists(GOLD_FILE))) {
    console.log(`No gold questions at ${path.relative(ROOT, GOLD_FILE).replace(/\\/g, "/")}, nothing to evaluate.`);
    process.exit(0);
  }
  const gold = await readGold();
  if (gold.length === 0) {
    console.log("The gold file has no questions, nothing to evaluate.");
    process.exit(0);
  }
  const inScope = gold.filter((g) => g.procedure_id !== null);
  const outOfScope = gold.filter((g) => g.procedure_id === null);
  const langs = [...new Set(inScope.map((g) => g.lang))].sort();

  const byMode = new Map<RetrieveMode, Outcome[]>();
  for (const mode of MODES) {
    const started = Date.now();
    const outcomes = await runMode(gold, mode);
    byMode.set(mode, outcomes);
    const failed = outcomes.filter((o) => o.error).length;
    console.error(`${mode}: ${gold.length} questions in ${((Date.now() - started) / 1000).toFixed(1)} s${failed ? `, ${failed} failed` : ""}`);
  }

  const lines: string[] = [];
  lines.push("# Retrieval evaluation", "");
  lines.push(
    `${new Date().toISOString().slice(0, 16).replace("T", " ")} UTC. ${gold.length} questions: ${inScope.length} with an expected procedure, ${outOfScope.length} out of scope. ` +
      `Store: ${process.env.DATABASE_URL ? "Neon (DATABASE_URL is set)" : "local files"}. Top ${TOP_K} chunks per question.`,
    "",
  );
  lines.push(
    "A hit is a returned chunk whose `procedure_id` is the expected one. Hit@1 and Hit@3 look at the first one and three chunks. " +
      `MRR is the average of 1 / (position of the first hit), 0 when there is none in the top ${TOP_K}.`,
    "",
  );

  lines.push("## Questions with an expected procedure", "");
  lines.push("| mode | lang | n | Hit@1 | Hit@3 | MRR |", "|---|---|---:|---:|---:|---:|");
  for (const mode of MODES) {
    const outcomes = byMode.get(mode)!.filter((o) => o.gold.procedure_id !== null);
    lines.push(scoreRow(mode, "all", outcomes));
    for (const lang of langs) lines.push(scoreRow(mode, lang, outcomes.filter((o) => o.gold.lang === lang)));
  }
  lines.push("");

  lines.push("## Out-of-scope questions", "");
  if (outOfScope.length === 0) {
    lines.push("None in the gold file.", "");
  } else {
    lines.push("Share of questions the retriever flagged as `below_threshold` (higher is better).", "");
    lines.push("| mode | n | below_threshold |", "|---|---:|---:|");
    for (const mode of MODES) {
      const outcomes = byMode.get(mode)!.filter((o) => o.gold.procedure_id === null);
      lines.push(`| ${mode} | ${outcomes.length} | ${pct(outcomes.filter((o) => o.below).length, outcomes.length)} |`);
    }
    lines.push("");
  }

  lines.push("## Speed and wrong refusals", "");
  lines.push("Wrong refusals: questions with an expected procedure that were flagged `below_threshold`.", "");
  lines.push("| mode | mean ms | wrong refusals | failed calls |", "|---|---:|---:|---:|");
  for (const mode of MODES) {
    const outcomes = byMode.get(mode)!;
    const answered = outcomes.filter((o) => !o.error);
    const scoped = answered.filter((o) => o.gold.procedure_id !== null);
    lines.push(
      `| ${mode} | ${Math.round(mean(answered.map((o) => o.latency)))} | ${pct(scoped.filter((o) => o.below).length, scoped.length)} | ${outcomes.length - answered.length} |`,
    );
  }
  lines.push("");

  const misses = MODES.flatMap((mode) =>
    byMode.get(mode)!.filter((o) => o.gold.procedure_id !== null && o.rank === 0).map((o) => ({ mode, o })),
  );
  if (misses.length > 0) {
    const missed = new Map<string, { gold: Gold; modes: string[] }>();
    for (const { mode, o } of misses) {
      const entry = missed.get(o.gold.qid) ?? { gold: o.gold, modes: [] };
      entry.modes.push(o.error ? `${mode} (failed)` : mode);
      missed.set(o.gold.qid, entry);
    }
    lines.push(`## Questions missed in the top ${TOP_K}`, "");
    lines.push("| qid | lang | expected | missed by | question |", "|---|---|---|---|---|");
    for (const { gold: g, modes } of missed.values()) {
      lines.push(`| ${g.qid} | ${g.lang} | ${g.procedure_id} | ${modes.join(", ")} | ${g.question.replace(/\|/g, "\\|").replace(/\s+/g, " ")} |`);
    }
    lines.push("");
  }

  const errors = [...new Set(MODES.flatMap((mode) => byMode.get(mode)!.filter((o) => o.error).map((o) => `${mode}: ${o.error}`)))];
  if (errors.length > 0) {
    lines.push("## Errors", "");
    for (const error of errors.slice(0, 10)) lines.push(`- ${error}`);
    lines.push("");
  }

  const report = lines.join("\n");
  console.log(report);
  await mkdir(path.dirname(REPORT_FILE), { recursive: true });
  await writeFile(REPORT_FILE, report);
  console.error(`Wrote ${path.relative(ROOT, REPORT_FILE).replace(/\\/g, "/")}`);

  const allFailed = MODES.every((mode) => byMode.get(mode)!.every((o) => o.error));
  if (allFailed) process.exit(1);
}

main().catch((error) => {
  console.error(`eval failed: ${(error as Error).message}`);
  process.exit(1);
});
