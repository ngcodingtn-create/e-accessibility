// `npm run team`: start the app on a teammate's computer, with no keys and no database.
// Writes .env.local once (answers come from the deployed app), then starts the dev server.
import { existsSync, writeFileSync } from "node:fs";
import { spawn } from "node:child_process";

if (Number(process.versions.node.split(".")[0]) < 22) {
  console.error(`Node.js ${process.versions.node} is too old. Install version 24 from https://nodejs.org, then open a new terminal.`);
  process.exit(1);
}
if (!existsSync("node_modules/next")) {
  console.error("Run  npm install  first, in this same folder.");
  process.exit(1);
}
if (existsSync(".env.local")) console.log("Using your existing .env.local");
else {
  writeFileSync(".env.local", "API_BASE=https://derja-e-access.vercel.app\n");
  console.log("Created .env.local: answers come from https://derja-e-access.vercel.app");
}
spawn(process.execPath, ["node_modules/next/dist/bin/next", "dev", ...process.argv.slice(2)], { stdio: "inherit" }).on("exit", (code) => process.exit(code ?? 0));
