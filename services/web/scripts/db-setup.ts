// Creates the Neon table and indexes from db/schema.sql. Safe to run again.
//   npm run db:setup
import { readFile } from "node:fs/promises";
import path from "node:path";
import { neon } from "@neondatabase/serverless";

async function main() {
  const url = process.env.DATABASE_URL;
  if (!url) {
    console.error("DATABASE_URL is not set. Add your Neon connection string to .env.local, then run `npm run db:setup` again.");
    process.exit(1);
  }
  const sql = neon(url);
  const file = path.join(process.cwd(), "db", "schema.sql");
  const statements = (await readFile(file, "utf8"))
    .split("\n")
    .filter((line) => !line.trim().startsWith("--"))
    .join("\n")
    .split(/;\s*(?:\n|$)/)
    .map((statement) => statement.trim())
    .filter(Boolean);

  // The HTTP client runs one statement per call.
  for (const statement of statements) {
    const t0 = Date.now();
    await sql.query(statement);
    console.log(`ok  ${String(Date.now() - t0).padStart(5)} ms  ${statement.replace(/\s+/g, " ").slice(0, 80)}`);
  }

  const [row] = await sql.query("SELECT count(*)::int AS chunks, count(embedding)::int AS embedded FROM chunks");
  const [conv] = await sql.query("SELECT (SELECT count(*)::int FROM conversations) AS conversations, (SELECT count(*)::int FROM messages) AS messages");
  console.log(`Conversations: ${conv.conversations}, messages: ${conv.messages}.`);
  console.log(`Schema ready: ${statements.length} statements. Table chunks has ${row.chunks} rows (${row.embedded} with a vector).`);
  if (row.chunks === 0) console.log("Next: npm run ingest");
}

main().catch((error) => {
  console.error(`db:setup failed: ${(error as Error).message}`);
  process.exit(1);
});
