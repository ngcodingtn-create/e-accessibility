// Turns the pages in data/raw/ into data/chunks.jsonl (one Chunk per line).
//   npm run chunk
// Sources: khadamet, sicad, interieur (fetched by scripts/scrape.ts), iort (text files saved
// from the browser, see data/raw/iort/index.json) and any page saved by hand into
// data/raw/idaraty/ or data/raw/manual/ ("Save as → Web page, HTML only").
import { readFile, writeFile, readdir, access } from "node:fs/promises";
import { createHash } from "node:crypto";
import path from "node:path";
import * as cheerio from "cheerio";
import type { AnyNode } from "domhandler";
import type { Chunk, Lang } from "../lib/types";
import type { SourceRow } from "./scrape";

const DATA = path.join(process.cwd(), "data");
const RAW = path.join(DATA, "raw");
const MAX = 1500; // characters of body per chunk
const today = new Date().toISOString().slice(0, 10);

const exists = (p: string) => access(p).then(() => true, () => false);
const sha = (s: string, n = 10) => createHash("sha1").update(s).digest("hex").slice(0, n);
const clean = (s: string) => s.replace(/ /g, " ").replace(/[ \t]+/g, " ").replace(/ *\n */g, "\n").replace(/\n{2,}/g, "\n").trim();
const isArabic = (s: string) => (s.match(/[؀-ۿ]/g)?.length ?? 0) > s.length * 0.2;

type $ = cheerio.CheerioAPI;

/** Element → readable text: one line per block, "- " for list items, " | " between table cells. */
function toText($: $, el: AnyNode | cheerio.Cheerio<AnyNode>): string {
  const root = $(el as AnyNode).clone();
  root.find("script,style,noscript,svg,select,option,button,form,iframe").remove();
  root.find("br").replaceWith("\n");
  root.find("td,th").each((_, c) => { $(c).append(" | "); });
  root.find("li").each((_, c) => { $(c).prepend("\n- "); });
  root.find("p,div,tr,h1,h2,h3,h4,h5,h6,ul,ol,table,section,summary").each((_, c) => { $(c).append("\n"); });
  return clean(root.text().replace(/\| *\n/g, "\n").replace(/- *\n+/g, "- "));
}

/** Split a long body on line boundaries so no piece exceeds MAX. */
function pieces(body: string): string[] {
  if (body.length <= MAX) return [body];
  const out: string[] = [];
  let cur = "";
  for (const line of body.split("\n")) {
    if (cur && cur.length + line.length + 1 > MAX) { out.push(cur); cur = ""; }
    if (line.length > MAX) {
      for (const sentence of line.split(/(?<=[.؛!?؟])\s+/)) {
        if (cur && cur.length + sentence.length + 1 > MAX) { out.push(cur); cur = ""; }
        cur += (cur ? " " : "") + sentence;
      }
    } else cur += (cur ? "\n" : "") + line;
  }
  if (cur) out.push(cur);
  return out;
}

type Draft = { procedure_id: string; lang: Lang; title: string; section: string; body: string };
type Doc = { source: string; slug: string; url: string; saved_on: string };

const chunks: Chunk[] = [];
const seen = new Set<string>();
const perDoc = new Map<string, number>();

function emit(doc: Doc, d: Draft) {
  const body = clean(d.body);
  if (body.length < 25) return;
  for (const part of pieces(body)) {
    const key = sha(`${d.title}|${part}`.replace(/\s+/g, ""), 16);
    if (seen.has(key)) continue; // the same service is listed on several khadamet pages
    seen.add(key);
    const k = `${doc.source}:${doc.slug}`;
    const n = (perDoc.get(k) ?? 0) + 1;
    perDoc.set(k, n);
    const head = d.section && d.section !== d.title ? `${d.title} — ${d.section}` : d.title;
    chunks.push({
      chunk_id: `${k}#${String(n).padStart(2, "0")}`,
      source: doc.source,
      procedure_id: d.procedure_id,
      lang: d.lang,
      title: d.title,
      section: d.section,
      text: `${head}\n${part}`,
      source_url: doc.url,
      saved_on: doc.saved_on,
      valid_from: null,
      valid_to: null,
      status: "in_force",
    });
  }
}

// --- khadamet.gov.tn: one accordion item per online service ---------------------------------
function khadamet($: $, doc: Doc) {
  const page = clean($("h1").first().text() || $("title").text().split(" - ")[0]);
  const items = $("details.e-n-accordion-item");
  items.each((_, item) => {
    const title = clean($(item).find(".e-n-accordion-item-title-text").first().text());
    if (!title) return;
    const lines: string[] = [];
    $(item).find("li.eael-feature-list-item").each((_, li) => {
      const label = clean($(li).find(".eael-feature-list-title").text());
      const value = clean($(li).find(".eael-feature-list-content").text());
      if (label === "الخدمة") return; // repeats the title
      if (label || value) lines.push(value ? `${label}: ${value}` : label);
    });
    const links = new Set<string>();
    $(item).find("a[href^='http']").each((_, a) => {
      const href = $(a).attr("href")!;
      if (!href.includes("khadamet.gov.tn")) links.add(`${clean($(a).text()) || "رابط الخدمة"}: ${href}`);
    });
    const body = [`الهيكل: ${page}`, ...lines, ...links].join("\n");
    emit(doc, { procedure_id: `khadamet-${sha(title)}`, lang: "ar", title, section: page, body });
  });
  if (items.length === 0) {
    // FAQ, help and "about" pages: plain text under the page title
    const main = $("[data-elementor-type='wp-page']").first();
    const body = toText($, main.length ? main : $("main").first());
    if (body.length > 200 && !body.includes("لا توجد خدمات متاحة")) {
      emit(doc, { procedure_id: `khadamet-page-${doc.slug}`, lang: "ar", title: page, section: "", body });
    }
  }
}

// --- sicad.gov.tn: procedure sheet, one <li> per labelled block --------------------------------
function sicad($: $, doc: Doc, row: SourceRow) {
  const title = clean($("h3.sous_titre_prestation").first().text());
  if (!title) return;
  const pid = row.procedure_hint ?? `sicad-${doc.slug}`;
  $("ul.liste_pres").first().children("li").each((_, li) => {
    const label = clean($(li).children("p.arrow_p").first().text()).replace(/\s*:\s*$/, "");
    const copy = $(li).clone();
    copy.children("p.arrow_p").first().remove();
    emit(doc, { procedure_id: pid, lang: row.lang, title, section: label, body: toText($, copy) });
  });
}

// --- services.interieur.gov.tn: h3 = case (first time, renewal, loss…), h4 = block -------------
function interieur($: $, doc: Doc, row: SourceRow) {
  const root = $(".content-primary").first();
  const title = clean($("h1").first().text()) || clean($("title").text());
  const pid = row.procedure_hint ?? `interieur-${doc.slug}`;
  let section = "";
  let buf: string[] = [];
  const flush = () => { if (buf.length) emit(doc, { procedure_id: pid, lang: row.lang, title, section, body: buf.join("\n") }); buf = []; };
  root.find("h3,h4,p,ul,ol,div.alert").each((_, el) => {
    const tag = el.tagName.toLowerCase();
    if ($(el).parents("ul,ol,div.alert").length) return; // handled with its parent
    if (tag === "h3") { flush(); section = clean($(el).text()); }
    else if (tag === "h4") buf.push(`${clean($(el).text())}:`);
    else buf.push(toText($, el));
  });
  flush();
}

// --- pages saved by hand (idaraty or anything else): split on headings -------------------------
function generic($: $, doc: Doc, source: string) {
  $("header,footer,nav,aside,script,style,noscript,form").remove();
  const root = $("main").first().length ? $("main").first() : $("article").first().length ? $("article").first() : $("body");
  const title = clean($("h1").first().text()) || clean($("title").text());
  const lang: Lang = isArabic(root.text().slice(0, 3000)) ? "ar" : "fr";
  const pid = `${source}-${doc.slug}`;
  let section = "";
  let buf: string[] = [];
  const flush = () => { if (buf.length) emit(doc, { procedure_id: pid, lang, title, section, body: buf.join("\n") }); buf = []; };
  root.find("h2,h3,p,ul,ol,table").each((_, el) => {
    if ($(el).parents("ul,ol,table").length) return;
    const tag = el.tagName.toLowerCase();
    if (tag === "h2" || tag === "h3") { flush(); section = clean($(el).text()); }
    else buf.push(toText($, el));
  });
  flush();
}

// --- iort.gov.tn: legal texts saved as plain text; one chunk per article («الفصل») --------------
type IortRow = { file: string | null; title: string; type?: string; number?: string; date?: string | null; lang?: Lang; full_text?: boolean; topic?: string; source_url?: string; fetched_on?: string };
const TOPIC: Record<string, string> = { passport: "passport", cin: "cin", civil_status: "birth_certificate" };

async function iort() {
  const idx = path.join(RAW, "iort", "index.json");
  if (!(await exists(idx))) return;
  const rows: IortRow[] = JSON.parse(await readFile(idx, "utf8"));
  for (const r of rows) {
    if (!r.file || r.full_text === false) continue;
    const p = path.join(RAW, "iort", r.file);
    if (!(await exists(p))) continue;
    const text = clean(await readFile(p, "utf8"));
    const lang: Lang = r.lang ?? (isArabic(text.slice(0, 2000)) ? "ar" : "fr");
    const doc: Doc = { source: "iort", slug: r.file.replace(/\.txt$/, ""), url: r.source_url ?? "http://www.iort.gov.tn", saved_on: r.fetched_on ?? today };
    // Legal texts are filed under their own id so a law never outranks the procedure sheet by accident.
    const pid = `iort-${doc.slug}`;
    const parts = text.split(/\n(?=(?:الفصل|فصل)\s+(?:\d+|ال[؀-ۿ]+)|Article\s+(?:\d+|premier))/i);
    for (const part of parts) {
      const first = part.split("\n")[0];
      const section = /^(?:الفصل|فصل|Article)\s/i.test(first) ? first.replace(/[\s.:ـ–-]+$/, "").slice(0, 60) : "";
      emit(doc, { procedure_id: pid, lang, title: r.title, section, body: part });
    }
    void TOPIC;
  }
}

async function main() {
  const rows: SourceRow[] = (await exists(path.join(DATA, "sources.json"))) ? JSON.parse(await readFile(path.join(DATA, "sources.json"), "utf8")) : [];
  for (const row of rows) {
    const p = path.join(RAW, row.file);
    if (!(await exists(p))) continue;
    const $ = cheerio.load(await readFile(p, "utf8"));
    const doc: Doc = { source: row.source, slug: path.basename(row.file, ".html"), url: row.url, saved_on: row.saved_on };
    if (row.source === "khadamet") khadamet($, doc);
    else if (row.source === "sicad") sicad($, doc, row);
    else if (row.source === "interieur") interieur($, doc, row);
  }
  for (const folder of ["idaraty", "manual"]) {
    const dir = path.join(RAW, folder);
    if (!(await exists(dir))) continue;
    for (const f of (await readdir(dir)).filter((f) => /\.html?$/i.test(f))) {
      const $ = cheerio.load(await readFile(path.join(dir, f), "utf8"));
      const url = $("link[rel='canonical']").attr("href") ?? $("meta[property='og:url']").attr("content") ?? `file:${folder}/${f}`;
      generic($, { source: folder, slug: f.replace(/\.html?$/i, "").slice(0, 60), url, saved_on: today }, folder);
    }
  }
  await iort();

  await writeFile(path.join(DATA, "chunks.jsonl"), chunks.map((c) => JSON.stringify(c)).join("\n") + "\n", "utf8");
  const by = (f: (c: Chunk) => string) => Object.entries(chunks.reduce<Record<string, number>>((a, c) => ((a[f(c)] = (a[f(c)] ?? 0) + 1), a), {}));
  console.log(`chunks: ${chunks.length}`);
  console.log("by source:", by((c) => c.source).map(([k, v]) => `${k}=${v}`).join("  "));
  console.log("by lang:  ", by((c) => c.lang).map(([k, v]) => `${k}=${v}`).join("  "));
  console.log("procedures:", new Set(chunks.map((c) => c.procedure_id)).size);
  const len = chunks.map((c) => c.text.length).sort((a, b) => a - b);
  if (len.length) console.log(`chunk length: median ${len[len.length >> 1]}, max ${len[len.length - 1]}`);
}

main();
