// Text normalization for search. Used on both sides: when indexing chunks and when reading a question.
// Port of rag.normalize from ai_docs/rag/PLAN.md.

/** Zero-width and direction marks that hide inside copied Arabic text. Removed, not turned into spaces. */
const INVISIBLE = /[​-‏‪-‮⁠-⁤⁦-⁩﻿­]/g;

/** Letter variants unified after accents and diacritics are gone. */
const LETTER_MAP: Record<string, string> = {
  "ٱ": "ا", // alef wasla (أ إ آ are handled by the decomposition below)
  "ى": "ي",
  "ة": "ه",
  "ک": "ك", // Persian kaf
  "ی": "ي", // Persian yeh
  "ہ": "ه",
  "ھ": "ه",
  "ڨ": "ق", // Tunisian "g"
  "ڤ": "ف", // Tunisian "v"
  "پ": "ب",
  "œ": "oe",
  "æ": "ae",
  "ß": "ss",
};
const LETTER_RE = new RegExp(`[${Object.keys(LETTER_MAP).join("")}]`, "g");

/**
 * Lowercases, removes accents, Arabic diacritics and tatweel, unifies Arabic letter variants
 * (أإآٱ→ا, ى→ي, ة→ه, ؤ→و, ئ→ي), converts Arabic-Indic digits, and turns punctuation into single spaces.
 * Calling it twice gives the same result as calling it once.
 */
export function normalize(text: string): string {
  return (
    text
      .replace(INVISIBLE, "")
      .toLowerCase()
      // Compatibility decomposition: é → e + accent, أ → ا + hamza mark, ؤ → و + hamza mark, ئ → ي + hamza mark,
      // and Arabic presentation forms (ﻻ) → plain letters. Dropping the marks then does most of the work.
      .normalize("NFKD")
      .replace(/\p{M}+/gu, "")
      .replace(/ـ/g, "") // tatweel
      .replace(LETTER_RE, (ch) => LETTER_MAP[ch])
      .replace(/[٠-٩]/g, (d) => String(d.charCodeAt(0) - 0x0660))
      .replace(/[۰-۹]/g, (d) => String(d.charCodeAt(0) - 0x06f0))
      .replace(/[^\p{L}\p{N}]+/gu, " ")
      .trim()
  );
}

// ---------------------------------------------------------------------------------------------------------------------
// Arabizi

const ARABIZI_DIGITS: Record<string, string> = { "2": "ء", "3": "ع", "5": "خ", "7": "ح", "8": "غ", "9": "ق" };
const ARABIZI_PAIRS: Record<string, string> = {
  ch: "ش",
  sh: "ش",
  kh: "خ",
  gh: "غ",
  th: "ث",
  dh: "ذ",
  ou: "و",
  oo: "و",
  ee: "ي",
};
const ARABIZI_LETTERS: Record<string, string> = {
  b: "ب",
  c: "ك",
  d: "د",
  f: "ف",
  g: "ق",
  h: "ه",
  j: "ج",
  k: "ك",
  l: "ل",
  m: "م",
  n: "ن",
  p: "ب",
  q: "ق",
  r: "ر",
  s: "س",
  t: "ت",
  v: "ف",
  w: "و",
  x: "كس",
  y: "ي",
  z: "ز",
};
const VOWELS = new Set(["a", "e", "i", "o", "u"]);

/** True when a word mixes Latin letters and digits ("na3mel", "9adech"): the usual sign of Arabizi. */
export function looksArabizi(text: string): boolean {
  return /[a-z]\d|\d[a-z]/i.test(text.normalize("NFKD").replace(/\p{M}+/gu, ""));
}

function arabiziWord(word: string): string {
  // Split into units: digraphs first, then single characters.
  const units: string[] = [];
  for (let i = 0; i < word.length; ) {
    const pair = word.slice(i, i + 2);
    if (ARABIZI_PAIRS[pair]) {
      units.push(pair);
      i += 2;
    } else {
      units.push(word[i]);
      i += 1;
    }
  }
  const isConsonant = (u: string | undefined) => u !== undefined && !VOWELS.has(u) && u !== "ou" && u !== "oo" && u !== "ee";

  let out = "";
  let previous = "";
  units.forEach((u, i) => {
    const first = i === 0;
    const last = i === units.length - 1;
    let ar: string;
    if (ARABIZI_PAIRS[u]) ar = ARABIZI_PAIRS[u];
    else if (ARABIZI_DIGITS[u]) ar = ARABIZI_DIGITS[u];
    else if (u === "a") {
      // Short vowels are not written in Arabic. A rough guess: "a" is long (ا) in an open syllable and short
      // (dropped) before two consonants: na3mel → نعمل, lazem → لازم. At the end of a word it is most often ة.
      if (first) ar = "ا";
      else if (last) ar = "ه";
      else ar = isConsonant(units[i + 1]) && isConsonant(units[i + 2]) ? "" : "ا";
    } else if (u === "e") ar = first ? "ا" : "";
    else if (u === "i") ar = first ? "ا" : "ي";
    else if (u === "o" || u === "u") ar = first ? "او" : "و";
    else ar = ARABIZI_LETTERS[u] ?? u; // other digits and unknown characters stay as they are
    // "ss", "ll": a doubled Latin consonant is one Arabic letter.
    if (ar !== "" && ar === previous && isConsonant(u)) return;
    out += ar;
    previous = ar;
  });
  return out;
}

/**
 * Rough, deterministic conversion of Arabizi to Arabic script: 3→ع 7→ح 9→ق 5→خ 8→غ 2→ء, then letter by letter.
 * Every word written in Latin letters is converted; numbers and words already in Arabic are left alone.
 * It is a fallback for word search, not a translation: the caller should use it only on text where
 * looksArabizi() is true, and keep the original text as well.
 */
export function arabiziToArabic(text: string): string {
  return normalize(text)
    .split(" ")
    .map((word) => (/[a-z]/.test(word) ? arabiziWord(word) : word))
    .join(" ");
}

// ---------------------------------------------------------------------------------------------------------------------
// Tokens

// Written in normalized form (no accents, ى→ي, ة→ه, أ→ا).
const STOPWORDS = new Set(
  [
    // Arabic
    "في من علي الي عن مع هذا هذه ذلك تلك التي الذي الذين ان او ثم قد لا ما لم لن هو هي هم كل عند لدي بين حتي اذا",
    "كان كانت يكون تكون تم يتم وهو وهي كما اي بها به له لها فيه فيها منه منها عليه عليها اليه اليها وذلك غير ايضا",
    // Derja
    "باش بش شنوه شنوا شنيه كيفاش وين متاع فما برشا نحب لازمني لازم يلزمني",
    // Arabizi
    "chnowa chnoua chnouwa chneya chnia kifech kifeh bech besh lazemni lazem yelzemni n7eb nheb mta3 fama barcha",
    // French
    "le la les un une des du de et ou en au aux pour par sur dans avec que qui quoi qu est sont ce cet cette ces",
    "il elle on je tu nous vous ne pas plus se sa son ses mon ma mes me te lui leur comment quel quelle quels quelles",
    "faire fait faut dois doit avoir etre ai as ont si mais donc car",
    // English
    "the of and to in for is are how what do does can",
  ]
    .join(" ")
    .split(" "),
);

const ARABIC_PREFIXES = ["وال", "بال", "كال", "فال", "لل", "ال"];

/**
 * Very light stemming, so that "الجواز" finds "جواز" and "passeports" finds "passeport":
 * removes the Arabic definite article (with an attached و ب ك ف ل) and one final French "s".
 * Expects an already normalized word.
 */
export function lightStem(word: string): string {
  if (/[ء-ي]/.test(word)) {
    for (const prefix of ARABIC_PREFIXES) {
      if (word.startsWith(prefix) && word.length - prefix.length >= 3) return word.slice(prefix.length);
    }
    return word;
  }
  if (word.length > 3 && word.endsWith("s") && /^[a-z]+$/.test(word)) return word.slice(0, -1);
  return word;
}

/** Normalizes, splits into words, drops one-character words and stopwords, and applies lightStem. */
export function tokenize(text: string): string[] {
  const tokens: string[] = [];
  for (const word of normalize(text).split(" ")) {
    if (word.length < 2 || STOPWORDS.has(word)) continue;
    const stem = lightStem(word);
    if (stem.length < 2 || STOPWORDS.has(stem)) continue;
    tokens.push(stem);
  }
  return tokens;
}
