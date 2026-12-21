# The project end to end: plan, what is built, how it runs

Updated 21 Dec 2026: Voice and Sign now exist in the app, on the branch `web/sign-voice` (section 3).
Written 20 Dec 2026 from three things read side by side:

- the project site, https://ngcodingtn-create.github.io/e-accesibility/ (all 10 pages). It is a **progress review dated 30 Oct 2026** and has not been redeployed since;
- the code on `main` (last commit 20 Nov 2026);
- the running systems: the Vercel deployment, Neon and Google Cloud.

The site describes the **plan**. The code shows **what exists**. They no longer match everywhere, so this file keeps them apart. Section 9 lists every place where they disagree. Read [00_project_overview.md](00_project_overview.md) first for the rules every agent follows.

---

## 1. The idea in one paragraph

A citizen asks about a Tunisian administrative procedure (passport, national ID card, birth extract, criminal record "بطاقة عدد 3", and so on) in **Tunisian Derja**. They can type it in Arabic script or Arabizi, say it, or sign it in Tunisian Sign Language. The system:

1. finds the official rule **in force**;
2. answers in Derja **only from that rule**, citing the source;
3. replies in the same channel: accessible text, a Derja voice, or a signing avatar.

Every turn is measured, and no new model ships unless it beats the live one. The project is a student project, not an official government service. The team is Ayhem, Belhaj and Med Amine.

## 2. The planned system (from the site)

```
                 ┌──────────── 01 Knowledge base ────────────┐
                 │ official pages & texts → parse & chunk →   │
                 │ validity dates → hybrid search             │
                 └───────────────▲───────────┬────────────────┘
                          POST /retrieve   passages in force
CITIZEN ASKS        UNDERSTAND   │           ▼         REASON                 RENDER
text  (Arabic/Arabizi) ─► 03 Arabizi normalizer ─┐                        ┌─► 03 accessible text (RTL, sources)
speech (Derja+French)  ─► 04 Whisper fine-tune  ─┼─► 02 Derja LLM ────────┼─► 04 Derja voice (VoxCPM)
sign  (camera video)   ─► 05 keypoints → signs ─┘  route · retrieve ·     └─► 05 signing avatar
                                                   write · check · handoff
                         06 improvement loop underneath: telemetry → dashboards → failure mining →
                            annotation → retraining → evaluation gate → registry → canary
```

### The six axes, as planned

| Axis | Goal | Planned approach | Site status (30 Oct) |
|---|---|---|---|
| 01 Knowledge base | Store official rules with source + validity dates; find those that answer a Derja question | Pages saved by hand (Idaraty blocks AI crawlers) → chunks by heading → BM25 + BGE-M3 dense + Derja glossary, fused with reciprocal rank fusion → keep only passages in force on the question's date → top 5 to the LLM. Later: laws split by «الفصل» with amendments, OCR, a reranker | Prototype being built |
| 02 Derja LLM | Answer in Derja without inventing anything | A trained router (TunBERT/MARBERT, "unknown" class) → `/retrieve` → numbered steps with citations → a check that every sentence is backed by a cited passage (NLI) → otherwise ask back or hand off to a human. Qwen3-8B or Gemma 4 (Apache-2.0); light LoRA on style and refusals only; vLLM / llama.cpp; LangGraph | Design done |
| 03 Text channel | Arabizi in, accessible text out | Digit map (3→ع 7→ح 9→ق 5→خ 8→غ 2→ء) + a small ByT5 trained on the TArC corpus; Derja in Arabic script, French/English kept in Latin script; WCAG 2.2 AA, RTL, NVDA/TalkBack tests | Design done |
| 04 Speech | Derja speech in and out | **TTS:** VoxCPM2 (2.3 B) fully fine-tuned, 147 steps, on Tn-TTS (4,730 clips ≈ 8.5 h), published as `Code-Quasar/voxcpm-tn`. **ASR:** fine-tune Whisper on ≈ 100 h of open Tunisian speech (LinTO, TunSwitch) | TTS model published, not evaluated |
| 05 Sign language | Tunisian Sign Language (LST) in, avatar out | Record 60–100 administrative signs with 8–12 Deaf signers (ATILS, AVAST, LaTICE/WebSign); isolated-sign classifier on keypoints; avatar from recorded clips, always captioned | Scoping with partners |
| 06 Improvement loop | Measure every turn, ship only what is better | Langfuse, Metabase, Label Studio, MLflow, GitHub Actions, all self-hosted; eval gate per model | Design done |

The full TTS write-up is in [tts/README.md](tts/README.md), and the planned HTTP interface is in [tts/API.md](tts/API.md).

### Decisions logged on the site (D1–D10)

| | Decision | Evidence given |
|---|---|---|
| D1 | Build the text path end to end first, then speech, the loop and sign | Speech and sign only deliver an answer |
| D2 | Facts come only from retrieval, never from model weights | Rules change |
| D3 | Index every passage with its validity dates | 2.7 % vs 98.3 % on date-specific legal questions (temporal misgrounding benchmark, 2026) |
| D4 | One text form: Derja in Arabic script, French/English in Latin script | Official documents use French terms |
| D5 | Route intents with a small trained classifier | Zero-shot LLMs scored 29–53 % on Tunisian intents; fine-tuned models ≈ 80 % (NADI 2026) |
| D6 | Fine-tune Whisper | Off-the-shelf large-v3 has an 82–94 % word error rate on Tunisian test sets |
| D7 | Sign: isolated signs, small vocabulary, avatar from recorded signs | No LST dictionary or corpus exists; the largest public set has 57 signs, as still images |
| D8 | Only licences that allow a public service (Apache-2.0, MIT, CC-BY) | Non-commercial models are baselines only |
| D9 | Self-host in Tunisia; consent before storing voice or video | Organic Law 2004-63 |
| D10 | No model ships unless it beats the live one, with no user group worse | Protects subgroups from silent regressions |

The six risks on the site are: no LST data; three people for six axes; the LLM inventing rules; legal portals hard to reach; voice and face are personal data; benchmarks are self-reported.

### The targets on the site

| Axis | Metric | Target |
|---|---|---|
| Knowledge base | Hit@1 on the gold questions | ≥ 80 % |
| Derja LLM | Sentences backed by a cited passage | 100 % of shipped answers |
| Text channel | Character error rate, Arabizi → Arabic | ≤ 10 % |
| Voice | Round-trip error vs. real speech · listening score | ≤ 1.5× · ≥ 3.5 / 5 |
| Speech recognition | Word error rate on Tunisian speech | ≤ 25 % |
| Sign | Top-1 accuracy on unseen signers | ≥ 70 % |
| Whole system | Task success on scripted procedures | ≥ 80 % |

---

## 3. What is actually built (Dec 2026)

There is **one running service**: `services/web`, a Next.js app that covers axis 01 and a first version of axes 02 and 03 for typed text. The branch `web/sign-voice` adds Voice and Sign to it. Nothing exists yet for the improvement loop. The VoxCPM model exists only on Hugging Face.

| Axis | Built? | Where | What exists |
|---|---|---|---|
| 01 Knowledge base | **Yes** | `services/web/lib/`, `scripts/` | Scraper, chunker, embeddings, Neon store, hybrid search, `/api/retrieve`, gold set and eval report |
| 02 Derja LLM | **Partly** | `services/web/app/api/chat/route.ts` | Gemini with a `retrieve` tool and a strict "answer only from passages, cite every sentence, say when not found" prompt. No trained router, no sentence-level citation check, no human handoff |
| 03 Text channel | **Partly** | `lib/normalize.ts`, `lib/glossary.ts`, `app/ui/` | Rule-based Arabizi→Arabic conversion for *search only*, a vocabulary glossary, and an RTL chat UI with numbered citations and light/dark themes. No ByT5 normalizer, no screen-reader testing recorded |
| 04 Speech | **Partly** (branch) | `app/ui/audio.ts`, `app/api/transcribe`, `app/api/speak` | Gemini writes down the question and reads the answer aloud. The team's `Code-Quasar/voxcpm-tn` is on Hugging Face and not connected |
| 05 Sign | **Partly** (branch) | `app/ui/sign.tsx`, `lib/sign/`, `services/sign/`, see [sign/README.md](sign/README.md) | In the browser: each person records their own signs and the app recognises them. Not measured on real webcams yet; no signing avatar. Also Ayhem's code: a real-time isolated-sign recognizer (209 LST signs from SooSL, one signer, not yet tested on other people) and a research study showing generated "other signers" do not replace real ones |
| 06 Improvement loop | No | — | One offline retrieval eval (`npm run eval`) is the only measurement |

The folders `services/rag`, `services/llm`, `services/asr` and `services/tts` that [00_project_overview.md](00_project_overview.md) lists **do not exist**. The Python RAG prototype planned in [rag/PLAN.md](rag/PLAN.md) was built instead as TypeScript inside `services/web`. `lib/retrieve.ts` and `lib/normalize.ts` say they are ports of it.

## 4. One question through the running app

Example: a user types `chnowa lazemni bech na3mel passeport?` at https://derja-e-access.vercel.app.

1. **Browser** (`app/page.tsx`, `app/ui/*`): `useChat` from `@ai-sdk/react` posts the conversation to `POST /api/chat`. Conversations are kept in **localStorage** only (`app/ui/history.ts`, key `derja-e-access.conversations.v1`, at most 40).
2. **Chat route** (`app/api/chat/route.ts`): `streamText` runs the model chosen in `lib/llm.ts` with the system prompt and one tool, `retrieve`. It keeps the last 12 messages, allows at most 4 steps, and sets `maxDuration` to 60 s.
3. **The model rewrites the question** into a short formal-Arabic search query plus the French term (for example `الوثائق المطلوبة لاستخراج جواز السفر passeport`). It passes the user's own words as `raw_query`, and it may search a second time.
4. **Retrieval** (`lib/retrieve.ts`):
   - `buildVariants` takes the query and the raw query. It adds an Arabic-script version of any Arabizi (`lib/normalize.ts`) and the formal names from `data/glossary.json` (`lib/glossary.ts`).
   - Two searches run in parallel:
     - **Word search:** BM25 locally, or Postgres `tsvector` / `ts_rank_cd` on Neon.
     - **Meaning search:** the query is embedded with `gemini-embedding-001` at 768 dimensions (`lib/embed.ts`), then searched with pgvector HNSW cosine on Neon. It has an 8 s timeout. If it fails, it is skipped and logged as `retrieve: dense search skipped`.
   - The two result lists are merged with **reciprocal rank fusion** (k = 60). Only chunks **in force today** (Africa/Tunis date; `valid_from`/`valid_to`/`status`) are kept, and the top 5 are returned.
   - `below_threshold` is true when meaning search's best cosine is under 0.64 (`RAG_MIN_SCORE`). Without meaning search it falls back to a word-score floor.
5. **Numbering:** each passage gets a citation number that stays the same for the whole answer, and text is cut to 1,500 characters. The model sees `n, title, section, text, source, source_url, saved_on, below_threshold`.
6. **The answer** streams back word by word (`smoothStream` with an Arabic word segmenter). The prompt asks for:
   - the user's language: Derja in Arabic script by default and for Arabizi, French for French;
   - a citation `[n]` after every fact;
   - conflicting sources shown side by side;
   - "not found in the official pages" when nothing matches.
7. **The UI** (`app/ui/answer.tsx`, `sources-view.tsx`) shows the numbered sources under the answer, with site names (Khadamet, SICAD, Ministère de l'Intérieur, JORT · IORT, Idaraty).

The other endpoints are:

| Endpoint | What it returns |
|---|---|
| `POST /api/retrieve` | Retrieval alone, in the shape of [rag/API.md](rag/API.md) plus a `source` field and filter |
| `GET /api/health` | Store, chunk and procedure counts, models |
| `GET /api/procedures` | The list of procedures |

## 5. The knowledge base pipeline

```
npm run scrape   → data/raw/<source>/   + data/sources.json (URL, lang, fetch date, bytes)
npm run chunk    → data/chunks.jsonl    (main text split by heading, ≤ 1,500 chars, one Chunk per line)
npm run db:setup → Neon tables from db/schema.sql (pgvector, GIN on tsv, HNSW on embedding)
npm run ingest   → embeddings (only changed chunks) → data/embeddings.json and, if DATABASE_URL is set, Neon
npm run eval     → reports/eval.md (Hit@1 / Hit@3 / MRR, lexical vs dense vs hybrid)
```

`data/raw/`, `data/chunks.jsonl` and `data/embeddings*.json` are gitignored because the repo is public. Only `data/sources.json`, `data/glossary.json` and the gold questions are committed.

| Source | What | How it gets in | In production |
|---|---|---|---|
| `khadamet.gov.tn` | National online-services portal, 66 pages, ≈ 400 services (Arabic) | `npm run scrape` (from its sitemap; robots.txt allows) | 812 chunks |
| `sicad.gov.tn` | Passport, CIN, birth extract sheets (FR + AR) | `npm run scrape` | 32 chunks |
| `services.interieur.gov.tn` | Interior Ministry procedures (FR + AR) | `npm run scrape` (10 s delay) | 22 chunks |
| `iort.gov.tn` (JORT) | Laws on passports, CIN, civil status | Saved from the browser into `data/raw/iort/` + `index.json` | 36 chunks |
| `idaraty.tn` | Procedure sheets | **By hand only** into `data/raw/idaraty/` (robots.txt blocks AI agents; terms forbid copying) | 0 |

In production, Neon has **902 chunks covering 431 procedures**, all with embeddings. `fixtures/chunks.jsonl` holds 8 sample chunks that are used when there is neither a database nor `data/chunks.jsonl`.

The schema also has `conversations` and `messages` tables, keyed by an anonymous `derja_uid` cookie. **No code uses them yet**: history still lives in localStorage.

### Measured retrieval (reports/eval.md, 20 Nov 2026)

There are 22 gold questions: 19 with an expected procedure across Derja, Arabizi, formal Arabic and French, plus 3 out of scope. Each question gets the top 5 chunks.

| Mode | Hit@1 | Hit@3 | MRR | Out-of-scope flagged | Mean latency |
|---|---:|---:|---:|---:|---:|
| Word search | 89.5 % | 89.5 % | 0.895 | 0 % | 384 ms |
| Meaning search | 78.9 % | 94.7 % | 0.861 | 100 % | 1,008 ms |
| **Hybrid (used)** | 84.2 % | 94.7 % | 0.895 | 100 % | 598 ms |

This meets the site's Hit@1 ≥ 80 % target on this small set. None of the other targets on the site has been measured.

## 6. Where it runs and how it is configured

| What | Where | Deploys |
|---|---|---|
| Project site (`site/`, Next.js static export) | GitHub Pages, https://ngcodingtn-create.github.io/e-accesibility/ | Push to `main` touching `site/**` → `.github/workflows/pages.yml` (Node 22, `PAGES_BASE_PATH`) |
| Chat app (`services/web`) | Vercel project **derja-e-access**, team `infolabtn`, root `services/web`, Node 24 | Push to `main` → production (https://derja-e-access.vercel.app); other branches → previews |
| Chunks + vectors | Neon Postgres (`DATABASE_URL`) | Filled from a laptop with `npm run ingest` |
| Answers + embeddings | Google Cloud **Vertex AI**, location `global` | — |

### Environment variables (`services/web`)

| Variable | Use |
|---|---|
| `GOOGLE_VERTEX_PROJECT`, `GOOGLE_VERTEX_LOCATION` | Vertex AI project and location (`global`) |
| `LLM_MODEL` | Answer model; `gemini-3.5-flash` on Vercel |
| `EMBED_MODEL` | `gemini-embedding-001`, 768 dims |
| `GCP_PROJECT_NUMBER`, `GCP_WORKLOAD_IDENTITY_POOL_ID`, `GCP_WORKLOAD_IDENTITY_POOL_PROVIDER_ID`, `GCP_SERVICE_ACCOUNT_EMAIL` | Keyless sign-in from Vercel (below) |
| `DATABASE_URL` | Neon. Without it, the app reads local files |
| Optional | `LLM_PROVIDER=deepseek` + `DEEPSEEK_API_KEY`; `LLM_THINKING`; `GOOGLE_VERTEX_API_KEY`; `GOOGLE_SERVICE_ACCOUNT_JSON`; `RAG_MIN_SCORE`, `RAG_MIN_LEXICAL`, `RAG_DENSE_TIMEOUT_MS`, `RAG_DATA_DIR`; `EMBED_BATCH*`, `EMBED_PARALLEL` |

**Keyless Google sign-in** (`lib/vertex.ts`): Vercel gives each function a short-lived OIDC token for the project. Google's Workload Identity Federation exchanges it for a Google token that acts as the service account `derja-vercel`. That account's only role is *Vertex AI User*. No service-account key exists.

- The trust provider is `derja-e-access` in the pool `vercel`.
- It accepts tokens only from the `infolabtn` team **and** the derja-e-access project, in every Vercel environment.
- The four `GCP_*` variables select it.
- **20 Dec 2026:** the old Google projects stopped working (the Preview one was suspended, the production one had billing turned off). Vertex AI was moved to a Google Cloud project with billing, with the same keyless setup, and the variables were updated for Production, Preview and Development.

**Running locally** (inside `services/web`):

```bash
npm install
npx vercel@latest link --project derja-e-access --scope infolabtn
npx vercel@latest env pull .env.local          # Development now has every variable except DATABASE_URL
# DATABASE_URL is a "sensitive" Vercel secret and cannot be pulled: paste it from Neon into .env.local
npm run dev                                    # http://localhost:3000
```

Locally, `lib/vertex.ts` uses the pulled `VERCEL_OIDC_TOKEN` for the same keyless sign-in. That token lasts about 12 hours: pull again to refresh it, then put `DATABASE_URL` back. Without the `GCP_*` variables, it falls back to `gcloud auth application-default login`. Check with `GET /api/health`: it should show `"store":"neon"` and `"chunks":902`.

## 7. Agreed interfaces

| From → To | Contract | State |
|---|---|---|
| Any channel → Derja LLM | `{ text, raw_text, modality, confidence }` | In design, not written |
| Derja LLM → Knowledge base | `POST /retrieve`, [rag/API.md](rag/API.md) | Implemented as `POST /api/retrieve` (TypeScript, same JSON, plus `source`) |
| Derja LLM → Voice | `POST /tts`, [tts/API.md](tts/API.md) | Proposed; no service yet |
| Every axis → Improvement loop | One trace per turn | In design |

## 8. What to build next

These follow the site's plan, ordered by its decision D1 (text spine first):

1. **Finish the text spine** (axes 02 + 03):
   - a citation check that blocks any sentence without a retrieved passage;
   - a human handoff when retrieval is empty or the check fails;
   - validity dates for IORT laws split by «الفصل» (today all 902 chunks have `valid_from`/`valid_to` = null and `status` = `in_force`, so the date filter never removes anything);
   - a measured Arabizi normalizer (ByT5 on TArC, CER ≤ 10 %).
2. **Measure faithfulness** of chat answers (target: 100 % of sentences cited). Grow the gold set beyond 22 questions.
3. **Speech:**
   - wrap `Code-Quasar/voxcpm-tn` in `services/tts` behind [tts/API.md](tts/API.md);
   - run the listening test;
   - fine-tune Whisper for input.
4. **Improvement loop:** log turns with consent, put the eval gate in GitHub Actions, then wire up the `conversations`/`messages` tables that already exist.
5. **Sign channel:** record other signers to test Ayhem's recognizer, narrow it to administrative signs with partners, and package it as `services/sign` ([sign/README.md](sign/README.md) §6).

## 9. Where the docs and reality disagree

| Item | What one says | What is true |
|---|---|---|
| Site URL | The root README and `site/README.md` say `…/e-accessibility/` | That URL returns **404**. The live site is at `…/e-accesibility/` (old repo name). The repo was renamed on 20 Nov, and the site has not been redeployed since 30 Oct |
| Site content | "Status as of 30 October 2026"; knowledge base on 3 Idaraty pages, BGE-M3, "first run pending"; Qwen3/Gemma LLM | 902 chunks from khadamet/sicad/interieur/IORT, Gemini embeddings and answers, eval done (Hit@1 84 %) |
| Service layout | [00_project_overview.md](00_project_overview.md): Python services in `services/rag`, `llm`, `asr`, `tts` | Only `services/web` (TypeScript) exists |
| RAG plan | [rag/PLAN.md](rag/PLAN.md), [rag/API.md](rag/API.md): Python, `uvicorn rag.api:app --port 8001`, `embed_model: BAAI/bge-m3` | TypeScript routes under `/api/*`, `gemini-embedding-001` |
| Crawling rule | Overview rule 5: "Do not crawl government websites" | `npm run scrape` fetches khadamet, sicad and interieur, whose robots.txt allows it, politely; Idaraty is still never fetched. The rule should name Idaraty, not all sites |
| Licences (D8) | Apache-2.0 / MIT models for a public service | Answers and embeddings come from Gemini, a hosted proprietary API; fine for the prototype, against D8/D9 for a real deployment |
| Hosting (D9) | Self-host in Tunisia | Vercel (Paris region `cdg1`), Neon and Google Cloud `global` |
| Model in `services/web/README.md` | "default `gemini-3.8-flash`" | `lib/llm.ts` and Vercel use `gemini-3.5-flash` |
| Chat history | `db/schema.sql` has conversation tables | They are unused; history is localStorage |
