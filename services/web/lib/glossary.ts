// Vocabulary bridge between how people write (Derja, Arabizi, French) and how official pages write
// (formal Arabic, French). The data is data/glossary.json: vocabulary only, never procedure facts.
import glossaryFile from "../data/glossary.json";
import { lightStem, normalize } from "./normalize";

export type GlossaryEntry = { id: string; terms: string[]; expansions: string[] };

type CompiledEntry = { id: string; terms: string[][]; expansions: string[] };

/** Same word form on both sides: normalized, then the Arabic article and French plural "s" removed. */
function words(text: string): string[] {
  return normalize(text).split(" ").filter(Boolean).map(lightStem);
}

const entries: GlossaryEntry[] = glossaryFile.entries;

const compiled: CompiledEntry[] = entries.map((entry) => ({
  id: entry.id,
  terms: entry.terms.map(words).filter((term) => term.length > 0),
  expansions: entry.expansions,
}));

const ARTICLES = new Set(["la", "le", "les", "l", "el", "il", "un", "une", "de", "du", "des", "d"]);

/** How specific a term is: its number of words, small French and Derja link words not counted. */
function weightOf(term: string[]): number {
  return term.filter((word) => !ARTICLES.has(word)).length;
}

function indexOfSequence(haystack: string[], needle: string[], from = 0): number {
  for (let i = from; i <= haystack.length - needle.length; i++) {
    let same = true;
    for (let j = 0; j < needle.length; j++) {
      if (haystack[i + j] !== needle[j]) {
        same = false;
        break;
      }
    }
    if (same) return i;
  }
  return -1;
}

/** Which glossary entries a question mentions, e.g. ["passport", "required_documents"]. */
export function matchGlossary(q: string): string[] {
  const query = words(q);
  type Match = { entry: number; start: number; end: number; weight: number };
  const matches: Match[] = [];
  compiled.forEach((entry, entryIndex) => {
    for (const term of entry.terms) {
      for (let at = indexOfSequence(query, term); at !== -1; at = indexOfSequence(query, term, at + 1)) {
        matches.push({ entry: entryIndex, start: at, end: at + term.length, weight: weightOf(term) });
      }
    }
  });
  // When two terms overlap, the more specific one wins: in "la carte grise", "la carte" (identity card)
  // overlaps "carte grise" (vehicle registration) and is ignored.
  const kept = matches.filter(
    (m) =>
      !matches.some(
        (other) => other.entry !== m.entry && other.start < m.end && m.start < other.end && other.weight > m.weight,
      ),
  );
  const ids: string[] = [];
  for (const m of kept.sort((a, b) => a.start - b.start)) {
    const id = compiled[m.entry].id;
    if (!ids.includes(id)) ids.push(id);
  }
  return ids;
}

/**
 * Extra query strings for the glossary terms found in `q`: the formal Arabic and French names of each thing
 * mentioned. "chnowa lazemni bech na3mel passeport" → ["جواز السفر"] ("passeport" is already in the question).
 * Returns [] when no term is found.
 */
export function expandQuery(q: string): string[] {
  const query = words(q);
  const out: string[] = [];
  for (const id of matchGlossary(q)) {
    const entry = compiled.find((e) => e.id === id)!;
    for (const expansion of entry.expansions) {
      if (out.includes(expansion)) continue;
      if (indexOfSequence(query, words(expansion)) !== -1) continue; // already said in the question
      out.push(expansion);
    }
  }
  return out;
}
