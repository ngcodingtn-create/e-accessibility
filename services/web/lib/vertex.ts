// One Google Cloud (Vertex AI) client for answers and embeddings.
// Sign-in, first match wins:
//   1. GOOGLE_VERTEX_API_KEY            Vertex AI express-mode API key
//   2. GCP_WORKLOAD_IDENTITY_POOL_ID    on Vercel: keyless. Vercel's short-lived OIDC token is exchanged for a
//                                       Google token that acts as GCP_SERVICE_ACCOUNT_EMAIL (vercel.com/docs/oidc/gcp)
//   3. GOOGLE_SERVICE_ACCOUNT_JSON      a service-account key (the JSON file's content)
//   4. application-default credentials: `gcloud auth application-default login` on your machine
import { createGoogleVertex } from "@ai-sdk/google-vertex";
import { getVercelOidcToken } from "@vercel/oidc";
import { ExternalAccountClient } from "google-auth-library";

export type Vertex = ReturnType<typeof createGoogleVertex>;
let provider: Vertex | null = null;

function keylessAuthClient() {
  const number = process.env.GCP_PROJECT_NUMBER;
  const pool = process.env.GCP_WORKLOAD_IDENTITY_POOL_ID;
  const providerId = process.env.GCP_WORKLOAD_IDENTITY_POOL_PROVIDER_ID;
  const email = process.env.GCP_SERVICE_ACCOUNT_EMAIL;
  if (!number || !pool || !providerId || !email) {
    throw new Error("Keyless sign-in needs GCP_PROJECT_NUMBER, GCP_WORKLOAD_IDENTITY_POOL_ID, GCP_WORKLOAD_IDENTITY_POOL_PROVIDER_ID and GCP_SERVICE_ACCOUNT_EMAIL.");
  }
  const client = ExternalAccountClient.fromJSON({
    type: "external_account",
    audience: `//iam.googleapis.com/projects/${number}/locations/global/workloadIdentityPools/${pool}/providers/${providerId}`,
    subject_token_type: "urn:ietf:params:oauth:token-type:jwt",
    token_url: "https://sts.googleapis.com/v1/token",
    service_account_impersonation_url: `https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/${email}:generateAccessToken`,
    subject_token_supplier: { getSubjectToken: () => getVercelOidcToken() },
  });
  if (!client) throw new Error("Could not create the Google external-account client.");
  return client;
}

export function vertex(): Vertex {
  if (provider) return provider;
  const location = process.env.GOOGLE_VERTEX_LOCATION ?? "global";
  const project = process.env.GOOGLE_VERTEX_PROJECT;
  if (process.env.GOOGLE_VERTEX_API_KEY) {
    provider = createGoogleVertex({ apiKey: process.env.GOOGLE_VERTEX_API_KEY });
  } else if (process.env.GCP_WORKLOAD_IDENTITY_POOL_ID) {
    provider = createGoogleVertex({ project, location, googleAuthOptions: { authClient: keylessAuthClient(), projectId: project } });
  } else if (process.env.GOOGLE_SERVICE_ACCOUNT_JSON) {
    const key = JSON.parse(process.env.GOOGLE_SERVICE_ACCOUNT_JSON) as { client_email: string; private_key: string; project_id?: string };
    provider = createGoogleVertex({
      project: project ?? key.project_id,
      location,
      googleAuthOptions: { credentials: { client_email: key.client_email, private_key: key.private_key } },
    });
  } else {
    provider = createGoogleVertex({ project, location });
  }
  return provider;
}
