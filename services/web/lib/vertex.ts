// One Google Cloud (Vertex AI) client for answers and embeddings.
// Sign-in, first match wins:
//   1. GOOGLE_VERTEX_API_KEY         Vertex AI express-mode API key
//   2. GOOGLE_SERVICE_ACCOUNT_JSON   service-account key (the JSON file's content), for Vercel
//   3. application-default credentials: `gcloud auth application-default login` on your machine
import { createGoogleVertex } from "@ai-sdk/google-vertex";

export type Vertex = ReturnType<typeof createGoogleVertex>;
let provider: Vertex | null = null;

export function vertex(): Vertex {
  if (provider) return provider;
  const location = process.env.GOOGLE_VERTEX_LOCATION ?? "global";
  if (process.env.GOOGLE_VERTEX_API_KEY) {
    provider = createGoogleVertex({ apiKey: process.env.GOOGLE_VERTEX_API_KEY });
  } else if (process.env.GOOGLE_SERVICE_ACCOUNT_JSON) {
    const key = JSON.parse(process.env.GOOGLE_SERVICE_ACCOUNT_JSON) as { client_email: string; private_key: string; project_id?: string };
    provider = createGoogleVertex({
      project: process.env.GOOGLE_VERTEX_PROJECT ?? key.project_id,
      location,
      googleAuthOptions: { credentials: { client_email: key.client_email, private_key: key.private_key } },
    });
  } else {
    provider = createGoogleVertex({ project: process.env.GOOGLE_VERTEX_PROJECT, location });
  }
  return provider;
}
