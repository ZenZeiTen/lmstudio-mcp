// Builds the Claude Desktop extension: stages manifest, icon, license and the bundled server,
// then runs `mcpb pack`. Output: lmstudio-mcp.mcpb in the repo root.
import { cpSync, mkdirSync, rmSync } from "node:fs";
import { execFileSync } from "node:child_process";
const stage = "build/mcpb";
rmSync(stage, { recursive: true, force: true });
mkdirSync(`${stage}/server`, { recursive: true });
cpSync("bundle/lmstudio-mcp.mjs", `${stage}/server/index.mjs`);
for (const f of ["manifest.json", "icon.png", "LICENSE", "README.md"]) cpSync(f, `${stage}/${f}`);
const npx = process.platform === "win32" ? "npx.cmd" : "npx";
execFileSync(npx, ["mcpb", "validate", `${stage}/manifest.json`], { stdio: "inherit", shell: process.platform === "win32" });
execFileSync(npx, ["mcpb", "pack", stage, "lmstudio-mcp.mcpb"], { stdio: "inherit", shell: process.platform === "win32" });
