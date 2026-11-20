// Picks where chunks live: Neon Postgres when DATABASE_URL is set, local files otherwise.
import { createLocalStore } from "./store-local";
import type { Store } from "./types";

export async function getStore(): Promise<Store> {
  if (process.env.DATABASE_URL) {
    return (await import("./store-neon")).createNeonStore();
  }
  return createLocalStore();
}
