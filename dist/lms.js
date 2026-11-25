import { LMStudioClient } from "@lmstudio/sdk";
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
/** Settings come from environment variables so one build works on any machine. */
export const settings = {
    /** WebSocket URL of LM Studio. Unset = auto-discover on this machine. Example: ws://192.168.1.20:1234 */
    baseUrl: process.env.LMSTUDIO_BASE_URL || undefined,
    /** API token, only needed if "Require authentication" is on in LM Studio's server settings. */
    apiToken: process.env.LMSTUDIO_API_TOKEN || undefined,
    /** Port of the OpenAI-compatible HTTP server (the one in your screenshot). */
    httpPort: Number(process.env.LMSTUDIO_HTTP_PORT) || 1234,
    /** Path to the lms CLI. Unset = ~/.lmstudio/bin/lms(.exe), then PATH. */
    lmsPath: process.env.LMS_CLI_PATH || undefined,
    /** Start LM Studio's background service automatically if it is not reachable (default on). */
    autoWake: (process.env.LMSTUDIO_AUTO_WAKE ?? "true").toLowerCase() !== "false",
};
let client = null;
function makeClient() {
    // Close the previous client so failed connection attempts do not keep retrying in the background.
    if (client) {
        const old = client;
        client = null;
        Promise.resolve()
            .then(() => old[Symbol.asyncDispose]?.())
            .catch(() => { });
    }
    return new LMStudioClient({
        baseUrl: settings.baseUrl,
        apiToken: settings.apiToken,
        // The SDK's pretty errors use ANSI colours and long text; keep tool output clean.
        verboseErrorMessages: false,
        logger: { info() { }, warn() { }, error() { }, debug() { } },
    });
}
export function findLmsCli() {
    if (settings.lmsPath)
        return settings.lmsPath;
    const exe = process.platform === "win32" ? "lms.exe" : "lms";
    const candidate = join(homedir(), ".lmstudio", "bin", exe);
    if (existsSync(candidate))
        return candidate;
    return "lms"; // fall back to PATH
}
export function runLms(args, timeoutMs = 60_000) {
    const cli = findLmsCli();
    return new Promise((resolve) => {
        if (!cli)
            return resolve({ ok: false, stdout: "", stderr: "lms CLI not found" });
        execFile(cli, args, { timeout: timeoutMs, windowsHide: true }, (err, stdout, stderr) => {
            const errText = String(stderr || "").trim() || (err ? err.message : "");
            resolve({ ok: !err, stdout: String(stdout ?? ""), stderr: errText });
        });
    });
}
/** Quick reachability probe: asks for the LM Studio version with a timeout. */
async function probe(c, ms) {
    try {
        await Promise.race([
            c.system.getLMStudioVersion(),
            new Promise((_, rej) => setTimeout(() => rej(new Error("timeout")), ms)),
        ]);
        return true;
    }
    catch {
        return false;
    }
}
/**
 * Returns a connected client. If LM Studio is not reachable and auto-wake is on, runs
 * `lms daemon up` (starts the headless service) and retries once.
 */
export async function getClient() {
    if (client && (await probe(client, 4000)))
        return client;
    client = makeClient();
    if (await probe(client, 6000))
        return client;
    if (!settings.baseUrl && settings.autoWake) {
        const r = await runLms(["daemon", "up"], 90_000);
        if (r.ok) {
            client = makeClient();
            if (await probe(client, 15_000))
                return client;
        }
        throw new Error("Could not reach LM Studio" +
            (r.ok
                ? ", even after `lms daemon up` succeeded."
                : `. Tried to wake it with \`lms daemon up\`, which failed: ${r.stderr.trim().slice(0, 300)}.`) +
            " Open the LM Studio app, or set LMS_CLI_PATH if lms is installed somewhere unusual.");
    }
    throw new Error(settings.baseUrl
        ? `Could not reach LM Studio at ${settings.baseUrl}. Check the address and that LM Studio is running there.`
        : "Could not reach LM Studio. Open the LM Studio app (auto-wake is off).");
}
/** Checks the OpenAI-compatible HTTP server directly (independent of the SDK connection). */
export async function httpServerReachable(port = settings.httpPort) {
    try {
        const ctrl = new AbortController();
        const t = setTimeout(() => ctrl.abort(), 2500);
        const res = await fetch(`http://127.0.0.1:${port}/v1/models`, {
            signal: ctrl.signal,
            headers: settings.apiToken ? { Authorization: `Bearer ${settings.apiToken}` } : {},
        });
        clearTimeout(t);
        if (res.status === 401)
            return { up: true, detail: "running (requires API token)" };
        return { up: res.ok, detail: res.ok ? "running" : `responded with HTTP ${res.status}` };
    }
    catch {
        return { up: false, detail: "not running (connection refused)" };
    }
}
export const GB = 1024 ** 3;
export const gb = (bytes) => bytes === undefined || bytes === null ? null : Math.round((bytes / GB) * 100) / 100;
