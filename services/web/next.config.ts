import type { NextConfig } from "next";

// Without database and Google keys (a teammate's computer), set API_BASE to a deployed copy of this app:
// the pages run here and the answers come from there. See QUICKSTART.md.
const apiBase = process.env.API_BASE?.replace(/\/+$/, "");

const nextConfig: NextConfig = {
  ...(apiBase
    ? {
        rewrites: async () => ({
          beforeFiles: [{ source: "/api/:path*", destination: `${apiBase}/api/:path*` }],
          afterFiles: [],
          fallback: [],
        }),
      }
    : {}),
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
