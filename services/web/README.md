# Derja e-Access: the web app

**Just want to run it? See [QUICKSTART.md](../../QUICKSTART.md).**

A citizen asks about a Tunisian administrative procedure in Derja (Arabic script or Arabizi), French or
formal Arabic. The app searches pages scraped from official sites and answers **only** from them, with
numbered citations and the source link.

Next.js 16 · AI SDK 7 · Gemini on Google Cloud Vertex AI (answers + embeddings) · optional Neon Postgres.

## Sources

| Source | What | How it gets here | Rules |
|---|---|---|---|
| `khadamet.gov.tn` | National portal of online services, 66 pages, ≈ 400 services (Arabic) | `npm run scrape` | robots.txt allows content pages |
| `sicad.gov.tn` | Official sheets: passport, national ID card, birth extract (FR + AR) | `npm run scrape` | no robots.txt published |
| `services.interieur.gov.tn` | Interior Ministry guidance: ID card, passport (FR + AR) | `npm run scrape` | robots.txt allows, 10 s delay; parent site CC BY 4.0 |
| `iort.gov.tn` (JORT) | Laws on passports, ID card, civil status | saved from the browser into `data/raw/iort/` + `index.json` | no robots.txt; session-based site, see `data/raw/iort/RECIPE.md` |
| `idaraty.tn` | Procedure sheets (FR + AR) | **saved by hand** into `data/raw/idaraty/` | robots.txt blocks AI agents; terms require permission to copy. Not scraped, and **no Idaraty page is in the current index**. |

Scraped pages and derived data (`data/raw/`, `data/chunks.jsonl`, `data/embeddings.json`) are **not committed**:
the repository is public. `data/sources.json` keeps every URL and fetch date.

To add idaraty (or any) pages: open the page in your browser, **Ctrl+S → “Web page, HTML only”**, save into
`data/raw/idaraty/`, then run `npm run chunk && npm run ingest`.

## Setup (once)

```bash
npm install
cp .env.example .env.local      # then fill it in
gcloud auth application-default login   # local sign-in to Google Cloud
gcloud config set project <your-project-id>
```

Vertex AI must be enabled on the project (`gcloud services enable aiplatform.googleapis.com`).

## Build the index

```bash
npm run scrape    # ≈ 3 min, polite delays
npm run chunk     # data/raw → data/chunks.jsonl
npm run ingest    # embeddings → data/embeddings.json (+ Neon if DATABASE_URL is set)
npm run eval      # Hit@1 / Hit@3 / MRR table → reports/eval.md
```

Search from the terminal: `npx tsx --env-file=.env.local scripts/search.ts "chnowa lazemni bech na3mel passeport"`

## Run

```bash
npm run dev       # http://localhost:3000
```

API: `POST /api/chat` (streaming chat), `POST /api/retrieve`, `GET /api/health`, `GET /api/procedures`,
`POST /api/transcribe` (WAV → text), `POST /api/speak` (text → WAV), `POST /api/sign-question` (signed words → question).
`/api/retrieve` keeps the request/response shape of `ai_docs/rag/API.md`.

## Text, Sign and Voice

| Mode | How it works | Code |
|---|---|---|
| Text | question → search → cited answer | `app/page.tsx`, `app/api/chat` |
| Voice | microphone → `/api/transcribe` (Gemini) → read back and confirmed → answer read aloud by `/api/speak` (Gemini speech; the team's VoxCPM voice needs a GPU server) | `app/ui/access.tsx`, `app/ui/audio.ts` |
| Sign | webcam → MediaPipe points → one sign at a time → words → `/api/sign-question` → confirmed question. The video stays in the browser | `app/ui/sign.tsx`, `lib/sign/` |

Signs are named in one of two ways: compared with the signs the person recorded (kept in that browser), or by Ayhem's
209-sign model, opened from a file on the computer. `scripts/export-sign-model.py` makes that file from `sign_gru.pt`.
The browser port named 20 of 20 of the model's own training videos; it has not been measured on other signers.
The model was trained on SooSL videos (CC BY-NC-ND 4.0): never commit it or its videos, and never put them on the site.

## Models (measured 20 Nov 2026 on Vertex AI, `global` location)

| Model | Derja answer, 3 sentences | Notes |
|---|---|---|
| `gemini-3.8-flash`, thinking `low` | **1.8 s** | default (`LLM_MODEL`); good Derja, follows the passage |
| `gemini-3.5-flash`, thinking `minimal` | 1.3 s | fastest; fallback |
| `gemini-3.5-flash-lite` | 1.3–3.1 s | drifts toward formal Arabic |
| `gemini-4-hydrogen` | — | quota exhausted on this project |
| `gemini-embedding-001` @ 768 dims | 0.8 s | embeddings (Arabic + French in one space) |

Set `LLM_PROVIDER=deepseek` and `DEEPSEEK_API_KEY` to answer with `deepseek-flash` instead.

## Deploy on Vercel

Live project: **derja-e-access** (Vercel team `infolabtn`), connected to `ngcodingtn-create/e-accessibility`.
Root directory `services/web`, Node 24. Every push to `main` deploys to production; other branches get previews.

- **Data:** Neon Postgres (`DATABASE_URL`). Load or refresh it from your machine with
  `npm run scrape && npm run chunk && npm run db:setup && npm run ingest`.
- **Google Cloud, keyless:** Vercel's short-lived OIDC token is exchanged for a Google token through Workload
  Identity Federation (pool `vercel`, provider `derja-e-access`, which accepts only this Vercel project). It acts as
  the service account `derja-vercel`, whose only role is *Vertex AI User*. No key exists: the organization forbids them.
- **Vercel variables** (production + preview): `DATABASE_URL` (secret), `GOOGLE_VERTEX_PROJECT`, `GOOGLE_VERTEX_LOCATION`,
  `LLM_MODEL`, `EMBED_MODEL`, `GCP_PROJECT_NUMBER`, `GCP_SERVICE_ACCOUNT_EMAIL`, `GCP_WORKLOAD_IDENTITY_POOL_ID`,
  `GCP_WORKLOAD_IDENTITY_POOL_PROVIDER_ID`.

Locally nothing changes: `lib/vertex.ts` falls back to your `gcloud auth application-default login`.
