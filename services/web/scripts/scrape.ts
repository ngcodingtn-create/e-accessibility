// Fetches the official pages into data/raw/<source>/ and records them in data/sources.json.
// Only sites whose rules allow it. One request at a time, with a pause per site.
//   npm run scrape              all sites
//   npm run scrape -- khadamet  one site
// Pages already on disk are skipped; pass --force to refetch.
import { mkdir, readFile, writeFile, access } from "node:fs/promises";
import { createHash } from "node:crypto";
import path from "node:path";

const UA = "Mozilla/5.0 (compatible; derja-e-access-student-project)";
const RAW = path.join(process.cwd(), "data", "raw");
const SOURCES = path.join(process.cwd(), "data", "sources.json");
const today = new Date().toISOString().slice(0, 10);
const force = process.argv.includes("--force");
const only = process.argv.slice(2).filter((a) => !a.startsWith("--"));

export type SourceRow = {
  source: string;
  file: string; // relative to data/raw
  url: string;
  lang: "ar" | "fr";
  procedure_hint: string | null;
  saved_on: string;
  bytes: number;
};

type Target = { url: string; lang: "ar" | "fr"; procedure_hint: string | null };
type Site = { name: string; delayMs: number; targets: () => Promise<Target[]> };

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const exists = (p: string) => access(p).then(() => true, () => false);

async function get(url: string, timeoutMs = 45_000): Promise<string> {
  const res = await fetch(url, { headers: { "user-agent": UA, accept: "text/html,application/xml" }, signal: AbortSignal.timeout(timeoutMs) });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return await res.text();
}

const sites: Site[] = [
  {
    // National portal of online administrative services. robots.txt allows content pages.
    name: "khadamet",
    delayMs: 1500,
    targets: async () => {
      const xml = await get("https://khadamet.gov.tn/page-sitemap.xml");
      return [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => ({ url: m[1], lang: "ar" as const, procedure_hint: null }));
    },
  },
  {
    // Official procedure sheets. No robots.txt published; six pages only.
    name: "sicad",
    delayMs: 4000,
    targets: async () =>
      (
        [
          ["passport", "D1618"],
          ["cin", "D1309"],
          ["birth_certificate", "D2093"],
        ] as const
      ).flatMap(([hint, id]) => [
        { url: `http://www.sicad.gov.tn/Fr/Prestations_57_3_${id}`, lang: "fr" as const, procedure_hint: hint },
        { url: `http://www.sicad.gov.tn/Ar/_57_3_${id}`, lang: "ar" as const, procedure_hint: hint },
      ]),
  },
  {
    // Interior Ministry guidance. robots.txt: Crawl-delay 10. Parent site content is CC BY 4.0.
    name: "interieur",
    delayMs: 10_500,
    targets: async () =>
      (
        [
          ["cin", "01"],
          ["passport", "02"],
        ] as const
      ).flatMap(([hint, n]) => [
        { url: `https://services.interieur.gov.tn/wap/fr/docs/demarches/${n}.html`, lang: "fr" as const, procedure_hint: hint },
        { url: `https://services.interieur.gov.tn/wap/ar/docs/demarches/${n}.html`, lang: "ar" as const, procedure_hint: hint },
      ]),
  },
];

async function main() {
  const rows: SourceRow[] = (await exists(SOURCES)) ? JSON.parse(await readFile(SOURCES, "utf8")) : [];
  const byUrl = new Map(rows.map((r) => [r.url, r]));

  for (const site of sites) {
    if (only.length && !only.includes(site.name)) continue;
    const dir = path.join(RAW, site.name);
    await mkdir(dir, { recursive: true });
    let targets: Target[];
    try {
      targets = await site.targets();
    } catch (e) {
      console.log(`[${site.name}] could not list pages: ${(e as Error).message}`);
      continue;
    }
    console.log(`[${site.name}] ${targets.length} pages`);
    let fetched = 0, skipped = 0, failed = 0;
    for (const t of targets) {
      const id = createHash("sha1").update(t.url).digest("hex").slice(0, 12);
      const rel = `${site.name}/${id}.html`;
      if (!force && byUrl.has(t.url) && (await exists(path.join(RAW, rel)))) { skipped++; continue; }
      try {
        const html = await get(t.url);
        await writeFile(path.join(RAW, rel), html, "utf8");
        byUrl.set(t.url, { source: site.name, file: rel, url: t.url, lang: t.lang, procedure_hint: t.procedure_hint, saved_on: today, bytes: html.length });
        fetched++;
        process.stdout.write(".");
      } catch (e) {
        failed++;
        console.log(`\n[${site.name}] FAILED ${decodeURIComponent(t.url)}: ${(e as Error).message}`);
      }
      await writeFile(SOURCES, JSON.stringify([...byUrl.values()], null, 2), "utf8");
      await sleep(site.delayMs);
    }
    console.log(`\n[${site.name}] fetched ${fetched}, already had ${skipped}, failed ${failed}`);
  }
}

main();
