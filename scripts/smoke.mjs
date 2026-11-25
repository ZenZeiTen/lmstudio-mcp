// Starts the server over stdio, checks it lists 19 tools and that a call fails cleanly
// when LM Studio is absent (CI has no LM Studio). Exits non-zero on any problem.
import { spawn } from "node:child_process";
const entry = process.argv[2] ?? "bundle/lmstudio-mcp.mjs";
const p = spawn(process.execPath, [entry], {
  env: { ...process.env, LMSTUDIO_AUTO_WAKE: "false" },
  stdio: ["pipe", "pipe", "ignore"],
});
let buf = "";
const pending = new Map();
p.stdout.on("data", (d) => {
  buf += d;
  let i;
  while ((i = buf.indexOf("\n")) >= 0) {
    const line = buf.slice(0, i);
    buf = buf.slice(i + 1);
    if (line.trim()) {
      const m = JSON.parse(line);
      pending.get(m.id)?.(m);
    }
  }
});
let id = 0;
const send = (method, params) =>
  new Promise((r) => {
    const n = ++id;
    pending.set(n, r);
    p.stdin.write(JSON.stringify({ jsonrpc: "2.0", id: n, method, params }) + "\n");
  });
const fail = (msg) => { console.error("SMOKE FAIL:", msg); p.kill(); process.exit(1); };
setTimeout(() => fail("timeout"), 60000);
const init = await send("initialize", { protocolVersion: "2025-06-18", capabilities: {}, clientInfo: { name: "smoke", version: "0" } });
if (init.result?.serverInfo?.name !== "lmstudio") fail("bad initialize");
p.stdin.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }) + "\n");
const list = await send("tools/list", {});
const n = list.result?.tools?.length;
if (n !== 19) fail(`expected 19 tools, got ${n}`);
const call = await send("tools/call", { name: "lmstudio_list_models", arguments: {} });
const text = call.result?.content?.[0]?.text ?? "";
if (!call.result) fail("no result");
console.log(`smoke ok: 19 tools; offline call -> ${call.result.isError ? "clean error" : "ok"}: ${text.slice(0, 80)}`);
p.kill();
process.exit(0);
