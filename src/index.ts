#!/usr/bin/env node
/**
 * LM Studio MCP server — full control of a local LM Studio install from Claude.
 * Transport: stdio (runs on the same machine as LM Studio).
 */
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import type { LLMLoadModelConfig, ModelInfo } from "@lmstudio/sdk";
import { getClient, httpServerReachable, runLms, settings, gb } from "./lms.js";
import { optimizeLoadConfig, type CandidateConfig, type Goal } from "./optimizer.js";

const VERSION = "1.0.0";

// The LM Studio SDK rejects internal promises when the app is unreachable. Those must never
// kill the MCP server: the failing tool call already reports the error to Claude.
process.on("unhandledRejection", (e) => {
  process.stderr.write(`[lmstudio-mcp] background error: ${e instanceof Error ? e.message.split("\n")[0] : String(e)}\n`);
});
process.on("uncaughtException", (e) => {
  process.stderr.write(`[lmstudio-mcp] uncaught: ${e.message.split("\n")[0]}\n`);
});
const server = new McpServer(
  { name: "lmstudio", version: VERSION },
  {
    instructions:
      "Controls the local LM Studio app: HTTP server, models, load settings, inference, downloads and runtimes. " +
      "Typical flow: lmstudio_status → lmstudio_list_models → lmstudio_optimize_settings (apply=true) → lmstudio_chat. " +
      "Use lmstudio_hardware before hand-tuning load settings. Sizes are reported in GB (GiB).",
  },
);

// ---------- helpers ----------
type ToolResult = { content: Array<{ type: "text"; text: string }>; isError?: boolean };
const ok = (data: unknown): ToolResult => ({
  content: [{ type: "text", text: typeof data === "string" ? data : JSON.stringify(data, null, 2) }],
});
const fail = (e: unknown): ToolResult => ({
  content: [{ type: "text", text: `Error: ${e instanceof Error ? e.message : String(e)}` }],
  isError: true,
});
function tool<S extends z.ZodRawShape>(
  name: string,
  description: string,
  shape: S,
  annotations: { readOnlyHint?: boolean; destructiveHint?: boolean; idempotentHint?: boolean; title?: string },
  fn: (args: z.infer<z.ZodObject<S>>) => Promise<unknown>,
) {
  server.registerTool(
    name,
    { description, inputSchema: shape, annotations: { openWorldHint: false, ...annotations } },
    (async (args: any) => {
      try {
        return ok(await fn(args));
      } catch (e) {
        return fail(e);
      }
    }) as any,
  );
}

const quantEnum = z.enum(["f32", "f16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1", "off"]);

/** Load settings, in plain snake_case. Every field is optional; omitted = LM Studio's saved default for that model. */
const loadConfigShape = {
  context_length: z.number().int().min(256).optional().describe("Context window in tokens (prompt + reply)."),
  gpu_offload: z
    .union([z.number().min(0).max(1), z.enum(["max", "off"])])
    .optional()
    .describe('Share of model layers on the GPU: 0–1, "max" (all) or "off" (CPU only).'),
  main_gpu: z.number().int().min(0).optional().describe("Index of the main GPU when several are present."),
  split_strategy: z.enum(["evenly", "favorMainGpu"]).optional().describe("How layers are spread over multiple GPUs."),
  disabled_gpus: z.array(z.number().int().min(0)).optional().describe("GPU indexes to leave unused."),
  cpu_expert_layers_ratio: z
    .union([z.number().min(0).max(1), z.enum(["max", "off"])])
    .optional()
    .describe("MoE models: share of expert layers kept on the CPU (frees VRAM for big MoE models)."),
  offload_kv_cache_to_gpu: z.boolean().optional().describe("Keep the KV cache in VRAM (faster) instead of RAM."),
  flash_attention: z.boolean().optional().describe("Flash Attention: less memory, usually faster. Needed for V-cache quantization."),
  k_cache_quant: quantEnum.optional().describe('K-cache precision. "q8_0" halves KV memory with little quality loss; "off" = default f16.'),
  v_cache_quant: quantEnum.optional().describe("V-cache precision (requires flash_attention)."),
  eval_batch_size: z.number().int().min(1).optional().describe("Prompt tokens processed per batch. Higher = faster prompt reading, more memory."),
  physical_batch_size: z.number().int().min(1).optional(),
  max_parallel_predictions: z.number().int().min(1).optional().describe("Concurrent requests served. 1 is best for a single user."),
  unified_kv_cache: z.boolean().optional().describe("Parallel requests share one KV cache (saves memory)."),
  keep_model_in_memory: z.boolean().optional().describe("Lock the model in RAM so the OS cannot swap it out."),
  try_mmap: z.boolean().optional().describe("Memory-map model files for faster loading."),
  num_experts: z.number().int().min(1).optional().describe("MoE models: number of active experts."),
  seed: z.number().int().optional(),
  rope_frequency_base: z.number().optional(),
  rope_frequency_scale: z.number().optional(),
  gpu_strict_vram_cap: z.boolean().optional().describe("Never exceed detected VRAM (caps offload automatically)."),
  speculative_draft_model: z.string().optional().describe("Model key of a small draft model for speculative decoding (faster generation)."),
};
type LoadConfigArgs = { [K in keyof typeof loadConfigShape]?: z.infer<(typeof loadConfigShape)[K]> };

function toSdkConfig(a: LoadConfigArgs): LLMLoadModelConfig {
  const q = (v: string | undefined) => (v === undefined ? undefined : v === "off" ? false : (v as any));
  const gpu: any = {};
  if (a.gpu_offload !== undefined) gpu.ratio = a.gpu_offload;
  if (a.main_gpu !== undefined) gpu.mainGpu = a.main_gpu;
  if (a.split_strategy !== undefined) gpu.splitStrategy = a.split_strategy;
  if (a.disabled_gpus !== undefined) gpu.disabledGpus = a.disabled_gpus;
  if (a.cpu_expert_layers_ratio !== undefined) gpu.numCpuExpertLayersRatio = a.cpu_expert_layers_ratio;
  const cfg: Record<string, unknown> = {
    contextLength: a.context_length,
    gpu: Object.keys(gpu).length ? gpu : undefined,
    offloadKVCacheToGpu: a.offload_kv_cache_to_gpu,
    flashAttention: a.flash_attention,
    llamaKCacheQuantizationType: q(a.k_cache_quant),
    llamaVCacheQuantizationType: q(a.v_cache_quant),
    evalBatchSize: a.eval_batch_size,
    physicalBatchSize: a.physical_batch_size,
    maxParallelPredictions: a.max_parallel_predictions,
    useUnifiedKvCache: a.unified_kv_cache,
    keepModelInMemory: a.keep_model_in_memory,
    tryMmap: a.try_mmap,
    numExperts: a.num_experts,
    seed: a.seed,
    ropeFrequencyBase: a.rope_frequency_base,
    ropeFrequencyScale: a.rope_frequency_scale,
    gpuStrictVramCap: a.gpu_strict_vram_cap,
    speculativeDraftModel: a.speculative_draft_model,
  };
  for (const k of Object.keys(cfg)) if (cfg[k] === undefined) delete cfg[k];
  return cfg as LLMLoadModelConfig;
}

function candidateToSdk(c: CandidateConfig): LLMLoadModelConfig {
  return {
    contextLength: c.contextLength,
    gpu: { ratio: c.gpuRatio },
    offloadKVCacheToGpu: c.offloadKVCacheToGpu,
    flashAttention: c.flashAttention,
    llamaKCacheQuantizationType: c.kvQuant,
    llamaVCacheQuantizationType: c.kvQuant,
  };
}

function candidateToArgs(c: CandidateConfig): LoadConfigArgs {
  return {
    context_length: c.contextLength,
    gpu_offload: c.gpuRatio,
    offload_kv_cache_to_gpu: c.offloadKVCacheToGpu,
    flash_attention: c.flashAttention,
    k_cache_quant: c.kvQuant === false ? "off" : c.kvQuant,
    v_cache_quant: c.kvQuant === false ? "off" : c.kvQuant,
  };
}


/** Drop bulky, rarely useful fields (the chat template is often thousands of characters). */
function slimConfig(cfg: unknown): unknown {
  if (!cfg || typeof cfg !== "object") return cfg;
  const { promptTemplate, llamaCppArgumentsOverride, engineConfigFileContents, ...rest } = cfg as Record<string, any>;
  return rest;
}

function summarizeModel(m: ModelInfo) {
  return {
    model_key: m.modelKey,
    type: m.type,
    name: m.displayName,
    publisher: m.publisher,
    architecture: m.architecture ?? null,
    params: m.paramsString ?? null,
    quantization: m.quantization?.name ?? null,
    format: m.format,
    size_gb: gb(m.sizeBytes),
    max_context: (m as any).maxContextLength ?? null,
    vision: (m as any).vision ?? undefined,
    tool_use: (m as any).trainedForToolUse ?? undefined,
    variants: m.variants?.length ? m.variants : undefined,
  };
}

/** Finds a downloaded model by key, path, identifier or (unique) partial name. */
async function resolveDownloaded(query: string): Promise<ModelInfo> {
  const client = await getClient();
  const all = await client.system.listDownloadedModels();
  const q = query.toLowerCase();
  const exact = all.find(
    (m) => [m.modelKey, m.path, m.indexedModelIdentifier].some((x) => x?.toLowerCase() === q),
  );
  if (exact) return exact;
  const partial = all.filter((m) =>
    [m.modelKey, m.displayName, m.path].some((x) => x?.toLowerCase().includes(q)),
  );
  if (partial.length === 1) return partial[0];
  if (partial.length > 1)
    throw new Error(`"${query}" matches ${partial.length} models: ${partial.map((m) => m.modelKey).join(", ")}. Use the exact model_key.`);
  throw new Error(`No downloaded model matches "${query}". Run lmstudio_list_models, or lmstudio_search_models to download one.`);
}

async function surveyMemory(formatHint?: string) {
  const client = await getClient();
  const survey = await client.runtime.surveyHardware({ type: "selected" });
  const want = formatHint?.toLowerCase() === "gguf" ? "GGUF" : formatHint?.toLowerCase().includes("mlx") ? "MLX" : undefined;
  const engines = survey.engines;
  const engine =
    engines.find((e) => e.compatibility.status === "compatible" && (!want || e.supportedModelFormatNames.includes(want as any))) ??
    engines.find((e) => e.compatibility.status === "compatible") ??
    engines[0];
  if (!engine) throw new Error("LM Studio's hardware survey returned no runtime engine.");
  return { engine, survey };
}

// ---------- status & hardware ----------
tool(
  "lmstudio_status",
  "Overview of LM Studio: app version, whether the OpenAI-compatible HTTP server is running, and which models are loaded right now.",
  { http_port: z.number().int().optional().describe(`HTTP port to check (default ${settings.httpPort}).`) },
  { readOnlyHint: true, title: "LM Studio status" },
  async ({ http_port }) => {
    const port = http_port ?? settings.httpPort;
    const http = await httpServerReachable(port);
    const client = await getClient();
    const [version, info, llms, embs] = await Promise.all([
      client.system.getLMStudioVersion(),
      client.system.getInfo().catch(() => null),
      client.llm.listLoaded(),
      client.embedding.listLoaded(),
    ]);
    return {
      lm_studio_version: `${version.version} (build ${version.build})`,
      service: info ? { pid: info.pid, headless_daemon: info.isDaemon } : null,
      http_server: { port, status: http.detail, base_url: http.up ? `http://127.0.0.1:${port}/v1` : null },
      loaded_models: [...llms, ...embs].map((m: any) => ({ identifier: m.identifier, model_key: m.modelKey, size_gb: gb(m.sizeBytes) })),
    };
  },
);

tool(
  "lmstudio_hardware",
  "Hardware LM Studio sees: GPUs with VRAM, system RAM, CPU and instruction sets, plus the runtime engines and whether each is compatible. Use before tuning load settings.",
  { all_engines: z.boolean().optional().describe("Survey every installed engine, not just the selected ones.") },
  { readOnlyHint: true, title: "Hardware survey" },
  async ({ all_engines }) => {
    const client = await getClient();
    const s = await client.runtime.surveyHardware({ type: all_engines ? "all" : "selected" });
    return {
      status: s.status,
      engines: s.engines.map((e) => ({
        name: e.name,
        version: e.version,
        engine: e.engine,
        platform: e.platform,
        compatibility: e.compatibility.status + (e.compatibility.message ? `: ${e.compatibility.message}` : ""),
        formats: e.supportedModelFormatNames,
        memory: { ram_gb: gb(e.memoryInfo.ramCapacity), vram_gb: gb(e.memoryInfo.vramCapacity), total_gb: gb(e.memoryInfo.totalMemory) },
        cpu: e.hardwareSurvey.cpuSurveyResult.cpuInfo ?? null,
        gpus: e.hardwareSurvey.gpuSurveyResult.gpuInfo.map((g) => ({
          index: g.deviceId,
          name: g.name,
          type: g.integrationType,
          dedicated_vram_gb: gb(g.dedicatedMemoryCapacityBytes),
          total_memory_gb: gb(g.totalMemoryCapacityBytes),
          api: `${g.detectionPlatform} ${g.detectionPlatformVersion}`.trim(),
        })),
      })),
    };
  },
);

// ---------- HTTP server ----------
tool(
  "lmstudio_server_start",
  "Start LM Studio's OpenAI-compatible HTTP server (what other apps and curl talk to). Wakes the LM Studio service first if needed.",
  {
    port: z.number().int().min(1).max(65535).optional().describe(`Port (default ${settings.httpPort}).`),
    cors: z.boolean().optional().describe("Allow browser pages on other origins to call the server."),
    network_interface: z.string().optional().describe('Interface to bind, e.g. "0.0.0.0" to serve your local network. Default: localhost only.'),
  },
  { destructiveHint: false, idempotentHint: true, title: "Start HTTP server" },
  async ({ port, cors, network_interface }) => {
    const p = port ?? settings.httpPort;
    const before = await httpServerReachable(p);
    if (before.up) return { started: false, message: `Already running on port ${p}.`, base_url: `http://127.0.0.1:${p}/v1` };
    const client = await getClient();
    try {
      await client.system.startHttpServer({ port: p, cors, networkInterface: network_interface });
    } catch (e) {
      const args = ["server", "start", "--port", String(p)];
      if (cors) args.push("--cors");
      const r = await runLms(args);
      if (!r.ok) throw new Error(`SDK start failed (${(e as Error).message}); lms CLI also failed: ${r.stderr.trim()}`);
    }
    for (let i = 0; i < 20; i++) {
      if ((await httpServerReachable(p)).up) return { started: true, base_url: `http://127.0.0.1:${p}/v1`, port: p };
      await new Promise((r) => setTimeout(r, 500));
    }
    throw new Error(`Start was requested, but nothing answers on port ${p} after 10 s. Another program may hold the port.`);
  },
);

tool(
  "lmstudio_server_stop",
  "Stop LM Studio's HTTP server. Loaded models stay loaded; apps using the API will lose their connection.",
  {},
  { destructiveHint: true, idempotentHint: true, title: "Stop HTTP server" },
  async () => {
    const client = await getClient();
    try {
      await client.system.stopHttpServer();
    } catch (e) {
      const r = await runLms(["server", "stop"]);
      if (!r.ok) throw new Error(`SDK stop failed (${(e as Error).message}); lms CLI also failed: ${r.stderr.trim()}`);
    }
    return { stopped: true };
  },
);

// ---------- models ----------
tool(
  "lmstudio_list_models",
  "List models downloaded on this machine, with size, quantization, architecture and maximum context.",
  {
    type: z.enum(["llm", "embedding", "all"]).optional().describe("Filter by type (default all)."),
    filter: z.string().optional().describe("Only models whose key or name contains this text."),
  },
  { readOnlyHint: true, title: "List downloaded models" },
  async ({ type, filter }) => {
    const client = await getClient();
    let all = await client.system.listDownloadedModels();
    if (type && type !== "all") all = all.filter((m) => m.type === type);
    if (filter) {
      const f = filter.toLowerCase();
      all = all.filter((m) => m.modelKey.toLowerCase().includes(f) || m.displayName.toLowerCase().includes(f));
    }
    return { count: all.length, models: all.map(summarizeModel) };
  },
);

tool(
  "lmstudio_list_loaded",
  "List models currently loaded in memory, with their live load settings (context, GPU offload, KV cache, etc.), idle timeout and whether they are busy.",
  {},
  { readOnlyHint: true, title: "List loaded models" },
  async () => {
    const client = await getClient();
    const llms = await client.llm.listLoaded();
    const embs = await client.embedding.listLoaded();
    const out: unknown[] = [];
    for (const m of llms) {
      const [info, cfg, state] = await Promise.all([
        m.getModelInfo(),
        m.getLoadConfig().then(slimConfig).catch(() => null),
        m.getInstanceProcessingState().catch(() => null),
      ]);
      out.push({
        identifier: m.identifier,
        model_key: m.modelKey,
        type: "llm",
        size_gb: gb(m.sizeBytes),
        context_length: info?.contextLength,
        max_context: info?.maxContextLength,
        idle_ttl_seconds: info?.ttlMs ? info.ttlMs / 1000 : null,
        state: state ? `${state.status}${state.queued ? ` (${state.queued} queued)` : ""}` : null,
        load_config: cfg,
      });
    }
    for (const m of embs) {
      const info = await m.getModelInfo();
      out.push({ identifier: m.identifier, model_key: m.modelKey, type: "embedding", size_gb: gb(m.sizeBytes), context_length: info?.contextLength, load_config: slimConfig(await m.getLoadConfig().catch(() => null)) });
    }
    return { count: out.length, loaded: out };
  },
);

tool(
  "lmstudio_load_model",
  "Load a downloaded model into memory with explicit settings. Omitted settings use LM Studio's saved defaults for that model. For automatic tuning use lmstudio_optimize_settings instead.",
  {
    model: z.string().describe("Model key from lmstudio_list_models (partial names work if unique)."),
    identifier: z.string().optional().describe("Name to address this loaded instance by (API 'model' field). Must be unused."),
    ttl_seconds: z.number().int().min(1).optional().describe("Unload automatically after this many idle seconds."),
    config: z.object(loadConfigShape).optional().describe("Load settings."),
  },
  { destructiveHint: false, title: "Load model" },
  async ({ model, identifier, ttl_seconds, config }) => {
    const info = await resolveDownloaded(model);
    const client = await getClient();
    const t0 = Date.now();
    if (info.type === "embedding") {
      const c = toSdkConfig(config ?? {});
      const emb = await client.embedding.load(info.modelKey, {
        identifier,
        ttl: ttl_seconds,
        config: { gpu: c.gpu, contextLength: c.contextLength, keepModelInMemory: c.keepModelInMemory, tryMmap: c.tryMmap, ropeFrequencyBase: c.ropeFrequencyBase, ropeFrequencyScale: c.ropeFrequencyScale },
      });
      return { loaded: true, identifier: emb.identifier, type: "embedding", seconds: (Date.now() - t0) / 1000, load_config: slimConfig(await emb.getLoadConfig()) };
    }
    if (info.type !== "llm") throw new Error(`Model type "${info.type}" cannot be loaded with this tool.`);
    const llm = await client.llm.load(info.modelKey, { identifier, ttl: ttl_seconds, config: toSdkConfig(config ?? {}) });
    return {
      loaded: true,
      identifier: llm.identifier,
      type: "llm",
      seconds: (Date.now() - t0) / 1000,
      context_length: await llm.getContextLength(),
      load_config: slimConfig(await llm.getLoadConfig()),
    };
  },
);

tool(
  "lmstudio_unload_model",
  "Unload a loaded model (frees its RAM/VRAM), or all loaded models.",
  {
    identifier: z.string().optional().describe("Identifier from lmstudio_list_loaded."),
    all: z.boolean().optional().describe("Unload every loaded model."),
  },
  { destructiveHint: true, idempotentHint: true, title: "Unload model" },
  async ({ identifier, all }) => {
    const client = await getClient();
    const llms = await client.llm.listLoaded();
    const embs = await client.embedding.listLoaded();
    if (all) {
      for (const m of [...llms, ...embs]) await m.unload();
      return { unloaded: [...llms, ...embs].map((m) => m.identifier) };
    }
    if (!identifier) throw new Error("Give an identifier, or set all=true.");
    const target = [...llms, ...embs].find((m) => m.identifier === identifier || m.modelKey === identifier);
    if (!target) throw new Error(`No loaded model "${identifier}". Loaded: ${[...llms, ...embs].map((m) => m.identifier).join(", ") || "none"}.`);
    await target.unload();
    return { unloaded: [target.identifier] };
  },
);

// ---------- settings optimization ----------
tool(
  "lmstudio_estimate_memory",
  "Ask LM Studio how much VRAM and RAM a model would use with given load settings, without loading it. Shows whether it passes LM Studio's safety guardrails.",
  { model: z.string().describe("Model key (partial names work if unique)."), config: z.object(loadConfigShape).optional() },
  { readOnlyHint: true, title: "Estimate memory" },
  async ({ model, config }) => {
    const info = await resolveDownloaded(model);
    const client = await getClient();
    const ns: any = info.type === "embedding" ? client.embedding : client.llm;
    const est = await ns.estimateResourcesUsage(info.modelKey, toSdkConfig(config ?? {}));
    const { engine } = await surveyMemory(info.format);
    const m = est.memory;
    return {
      model_key: info.modelKey,
      passes_guardrails: est.passesGuardrails,
      confidence: m.confidence,
      vram_gb: { model: gb(m.modelVramBytes), context: gb(m.contextVramBytes), total: gb(m.totalVramBytes) },
      total_gb: { model: gb(m.modelBytes), context: gb(m.contextBytes), total: gb(m.totalBytes) },
      available_gb: { vram: gb(engine.memoryInfo.vramCapacity), ram: gb(engine.memoryInfo.ramCapacity) },
    };
  },
);

tool(
  "lmstudio_optimize_settings",
  "Find the best load settings for a model on this hardware, using LM Studio's own memory estimator (no guessing). Searches context length, GPU offload and KV-cache precision so the model fits VRAM/RAM with headroom. " +
    "Goals: balanced (32k context, full GPU if possible), max_context (largest context that fits), max_speed (everything on GPU, 8k context), max_quality (unquantized KV cache). Set apply=true to load it.",
  {
    model: z.string().describe("Model key (partial names work if unique)."),
    goal: z.enum(["balanced", "max_context", "max_speed", "max_quality"]).optional().describe("Default balanced."),
    target_context: z.number().int().min(256).optional().describe("Desired context; overrides the goal's default."),
    min_context: z.number().int().min(256).optional().describe("Never pick less than this (default 4096)."),
    vram_headroom_pct: z.number().min(0).max(50).optional().describe("VRAM to keep free for the OS/other apps (default 10)."),
    ram_headroom_pct: z.number().min(0).max(70).optional().describe("RAM to keep free (default 20)."),
    single_user: z.boolean().optional().describe("Set max_parallel_predictions=1 so one conversation gets the full context and speed (default true)."),
    apply: z.boolean().optional().describe("Load the model with the chosen settings (default false = just recommend)."),
    replace_loaded: z.boolean().optional().describe("When applying, first unload instances of this same model (default true)."),
    identifier: z.string().optional(),
    ttl_seconds: z.number().int().min(1).optional(),
  },
  { destructiveHint: false, title: "Optimize load settings" },
  async (a) => {
    const info = await resolveDownloaded(a.model);
    if (info.type !== "llm") throw new Error("Optimization applies to LLMs. Embedding models are small; load them with defaults.");
    const client = await getClient();
    const { engine } = await surveyMemory(info.format);
    const goal: Goal = (a.goal ?? "balanced") as Goal;
    const singleUser = a.single_user ?? true;

    const result = await optimizeLoadConfig(
      {
        goal,
        maxContextLength: (info as any).maxContextLength ?? 4096,
        vramBytes: engine.memoryInfo.vramCapacity,
        ramBytes: engine.memoryInfo.ramCapacity,
        vramHeadroomPct: a.vram_headroom_pct ?? 10,
        ramHeadroomPct: a.ram_headroom_pct ?? 20,
        minContext: a.min_context ?? 4096,
        targetContext: a.target_context,
      },
      async (c) => {
        const cfg = candidateToSdk(c);
        if (singleUser) cfg.maxParallelPredictions = 1;
        const e = await client.llm.estimateResourcesUsage(info.modelKey, cfg);
        return { vramBytes: e.memory.totalVramBytes, totalBytes: e.memory.totalBytes, passesGuardrails: e.passesGuardrails, confidence: e.memory.confidence };
      },
    );
    if (!result)
      throw new Error(
        `${info.modelKey} (${gb(info.sizeBytes)} GB) does not fit even at ${a.min_context ?? 4096} tokens of context, fully on CPU, within the headroom limits. Try a smaller quantization, lower min_context, or lower the headroom.`,
      );

    const recommended = { ...candidateToArgs(result.config), ...(singleUser ? { max_parallel_predictions: 1 } : {}) };
    const report: Record<string, unknown> = {
      model_key: info.modelKey,
      model_size_gb: gb(info.sizeBytes),
      model_max_context: (info as any).maxContextLength,
      goal,
      placement: result.placement,
      recommended_config: recommended,
      estimated_use_gb: { vram: gb(result.estimate.vramBytes), total: gb(result.estimate.totalBytes) },
      budget_gb: { vram: gb(result.budgets.vramBudgetBytes), ram: gb(result.budgets.ramBudgetBytes) },
      hardware_gb: { vram: gb(engine.memoryInfo.vramCapacity), ram: gb(engine.memoryInfo.ramCapacity) },
      engine: `${engine.name} ${engine.version}`,
      estimator_calls: result.estimatorCalls,
      notes: result.notes,
    };

    if (a.apply) {
      if (a.replace_loaded ?? true) {
        for (const m of await client.llm.listLoaded()) if (m.modelKey === info.modelKey) await m.unload();
      }
      const sdkCfg = candidateToSdk(result.config);
      if (singleUser) sdkCfg.maxParallelPredictions = 1;
      const t0 = Date.now();
      const llm = await client.llm.load(info.modelKey, { identifier: a.identifier, ttl: a.ttl_seconds, config: sdkCfg });
      report.applied = {
        identifier: llm.identifier,
        load_seconds: (Date.now() - t0) / 1000,
        actual_context_length: await llm.getContextLength(),
        actual_load_config: slimConfig(await llm.getLoadConfig()),
      };
    } else {
      report.next_step = "Call again with apply=true to load with these settings, or pass recommended_config to lmstudio_load_model.";
    }
    return report;
  },
);

tool(
  "lmstudio_benchmark",
  "Measure real speed of a loaded model: tokens per second, time to first token, prompt size. Runs fixed prompts at temperature 0. Use to compare settings.",
  {
    identifier: z.string().describe("Loaded model identifier (see lmstudio_list_loaded)."),
    runs: z.number().int().min(1).max(10).optional().describe("Repetitions (default 3)."),
    max_tokens: z.number().int().min(16).max(4096).optional().describe("Tokens to generate per run (default 256)."),
    prompt: z.string().optional().describe("Custom prompt (default: a fixed explanatory task)."),
  },
  { readOnlyHint: true, title: "Benchmark model" },
  async ({ identifier, runs, max_tokens, prompt }) => {
    const client = await getClient();
    const loaded = await client.llm.listLoaded();
    const llm = loaded.find((m) => m.identifier === identifier || m.modelKey === identifier);
    if (!llm) throw new Error(`"${identifier}" is not loaded. Loaded: ${loaded.map((m) => m.identifier).join(", ") || "none"}.`);
    const p = prompt ?? "Explain in detail how a hash table handles collisions, with examples of chaining and open addressing.";
    const n = runs ?? 3;
    const rows: Array<{ tps: number; ttft: number; gen: number; prompt: number; gpuLayers?: number }> = [];
    for (let i = 0; i < n; i++) {
      const r = await llm.respond([{ role: "user", content: p }], { maxTokens: max_tokens ?? 256, temperature: 0 });
      rows.push({
        tps: r.stats.tokensPerSecond ?? 0,
        ttft: r.stats.timeToFirstTokenSec ?? 0,
        gen: r.stats.predictedTokensCount ?? 0,
        prompt: r.stats.promptTokensCount ?? 0,
        gpuLayers: r.stats.numGpuLayers,
      });
    }
    const avg = (f: (x: (typeof rows)[number]) => number) => Math.round((rows.reduce((s, x) => s + f(x), 0) / rows.length) * 100) / 100;
    return {
      identifier: llm.identifier,
      runs: n,
      avg_tokens_per_second: avg((x) => x.tps),
      avg_time_to_first_token_s: avg((x) => x.ttft),
      avg_generated_tokens: avg((x) => x.gen),
      prompt_tokens: rows[0]?.prompt,
      gpu_layers: rows[0]?.gpuLayers ?? null,
      per_run: rows,
      load_config: slimConfig(await llm.getLoadConfig()),
    };
  },
);

// ---------- inference ----------
const messageSchema = z.object({ role: z.enum(["system", "user", "assistant"]), content: z.string() });

tool(
  "lmstudio_chat",
  "Send a chat to a local model and get the reply with speed stats. If the model is not loaded, LM Studio loads it with its saved defaults.",
  {
    model: z.string().optional().describe("Loaded identifier or model key. Default: any loaded LLM."),
    prompt: z.string().optional().describe("Single user message (use this or messages)."),
    system: z.string().optional().describe("System prompt."),
    messages: z.array(messageSchema).optional().describe("Full conversation history."),
    temperature: z.number().min(0).max(2).optional(),
    max_tokens: z.number().int().min(1).optional(),
    top_p: z.number().min(0).max(1).optional(),
    top_k: z.number().int().min(0).optional(),
    min_p: z.number().min(0).max(1).optional(),
    repeat_penalty: z.number().min(0).optional(),
    stop: z.array(z.string()).optional(),
    json_schema: z.record(z.string(), z.any()).optional().describe("Force the reply to match this JSON Schema."),
    cpu_threads: z.number().int().min(1).optional(),
    draft_model: z.string().optional().describe("Draft model key for speculative decoding."),
  },
  { destructiveHint: false, title: "Chat with local model" },
  async (a) => {
    if (!a.prompt && !a.messages?.length) throw new Error("Give prompt or messages.");
    const client = await getClient();
    const llm = a.model ? await client.llm.model(a.model) : await client.llm.model();
    const history: Array<{ role: "system" | "user" | "assistant"; content: string }> = [];
    if (a.system) history.push({ role: "system", content: a.system });
    if (a.messages) history.push(...a.messages);
    if (a.prompt) history.push({ role: "user", content: a.prompt });
    const opts: Record<string, unknown> = {
      temperature: a.temperature,
      maxTokens: a.max_tokens,
      topPSampling: a.top_p,
      topKSampling: a.top_k,
      minPSampling: a.min_p,
      repeatPenalty: a.repeat_penalty,
      stopStrings: a.stop,
      cpuThreads: a.cpu_threads,
      draftModel: a.draft_model,
      structured: a.json_schema ? { type: "json", jsonSchema: a.json_schema } : undefined,
    };
    for (const k of Object.keys(opts)) if (opts[k] === undefined) delete opts[k];
    const r = await llm.respond(history, opts as any);
    return {
      model: llm.identifier,
      reply: r.nonReasoningContent || r.content,
      reasoning: r.reasoningContent || undefined,
      stats: {
        stop_reason: r.stats.stopReason,
        tokens_per_second: r.stats.tokensPerSecond,
        time_to_first_token_s: r.stats.timeToFirstTokenSec,
        prompt_tokens: r.stats.promptTokensCount,
        generated_tokens: r.stats.predictedTokensCount,
      },
    };
  },
);

tool(
  "lmstudio_embed",
  "Turn text into embedding vectors with a local embedding model. Returns vectors, or only their dimensions if vectors are not needed.",
  {
    model: z.string().optional().describe("Embedding model identifier or key. Default: any loaded embedding model."),
    texts: z.array(z.string()).min(1),
    include_vectors: z.boolean().optional().describe("Return the full vectors (default true)."),
  },
  { readOnlyHint: true, title: "Embed text" },
  async ({ model, texts, include_vectors }) => {
    const client = await getClient();
    const emb = model ? await client.embedding.model(model) : await client.embedding.model();
    const res = (await emb.embed(texts as string[])) as unknown as Array<{ embedding: number[] }>;
    return {
      model: emb.identifier,
      count: res.length,
      dimensions: res[0]?.embedding.length,
      vectors: include_vectors === false ? undefined : res.map((r) => r.embedding),
    };
  },
);

tool(
  "lmstudio_count_tokens",
  "Count tokens in a text using a loaded model's own tokenizer, and compare with its context length.",
  { model: z.string().optional().describe("Loaded identifier or key. Default: any loaded LLM."), text: z.string() },
  { readOnlyHint: true, title: "Count tokens" },
  async ({ model, text }) => {
    const client = await getClient();
    const llm = model ? await client.llm.model(model) : await client.llm.model();
    const [tokens, ctx] = await Promise.all([llm.countTokens(text), llm.getContextLength()]);
    return { model: llm.identifier, tokens, context_length: ctx, fits: tokens <= ctx, share_of_context_pct: Math.round((tokens / ctx) * 1000) / 10 };
  },
);

// ---------- discovery & downloads ----------
tool(
  "lmstudio_search_models",
  "Search the LM Studio catalog / Hugging Face for models to download. Shows each file option with size and LM Studio's fit estimate for this machine (full GPU, partial GPU, CPU, or won't fit).",
  {
    query: z.string().describe('Search text, e.g. "qwen3 8b".'),
    limit: z.number().int().min(1).max(20).optional().describe("Max results (default 5)."),
    format: z.enum(["gguf", "mlx"]).optional().describe("File format (default gguf on Windows/Linux)."),
  },
  { readOnlyHint: true, openWorldHint: true, title: "Search models" } as any,
  async ({ query, limit, format }) => {
    const client = await getClient();
    const compat = format === "mlx" ? ["safetensors"] : format === "gguf" ? ["gguf"] : undefined;
    const results = await client.repository.searchModels({ searchTerm: query, limit: limit ?? 5, compatibilityTypes: compat as any });
    const out = [];
    for (const r of results) {
      const options = await r.getDownloadOptions().catch(() => []);
      out.push({
        name: r.name,
        staff_pick: r.isStaffPick(),
        exact_match: r.isExactMatch(),
        files: options.map((o) => ({
          quantization: o.quantization ?? null,
          size_gb: gb(o.sizeBytes),
          fit: o.fitEstimation ?? null,
          recommended: o.isRecommended(),
          id: o.indexedModelIdentifier,
        })),
      });
    }
    return { query, results: out };
  },
);

type Job = {
  id: string;
  model: string;
  quantization: string | null;
  size_gb: number | null;
  status: "downloading" | "finalizing" | "done" | "failed" | "cancelled";
  downloaded_gb: number;
  speed_mb_s: number;
  started: string;
  finished?: string;
  model_key?: string;
  error?: string;
  abort: AbortController;
};
const jobs = new Map<string, Job>();

tool(
  "lmstudio_download_model",
  "Download a model from the catalog in the background. Picks the file LM Studio recommends for this machine unless you name a quantization. Check progress with lmstudio_download_status.",
  {
    query: z.string().describe("Model name as shown by lmstudio_search_models."),
    quantization: z.string().optional().describe('e.g. "Q4_K_M". Default: LM Studio\'s recommended option.'),
  },
  { destructiveHint: false, openWorldHint: true, title: "Download model" } as any,
  async ({ query, quantization }) => {
    const client = await getClient();
    const results = await client.repository.searchModels({ searchTerm: query, limit: 10 });
    const entry = results.find((r) => r.isExactMatch()) ?? results.find((r) => r.name.toLowerCase() === query.toLowerCase()) ?? results[0];
    if (!entry) throw new Error(`Nothing found for "${query}".`);
    const options = await entry.getDownloadOptions();
    const opt = quantization
      ? options.find((o) => o.quantization?.toLowerCase() === quantization.toLowerCase())
      : options.find((o) => o.isRecommended()) ?? options[0];
    if (!opt) throw new Error(`No "${quantization}" file for ${entry.name}. Available: ${options.map((o) => o.quantization).join(", ")}.`);

    const id = `dl-${Date.now().toString(36)}`;
    const job: Job = {
      id,
      model: entry.name,
      quantization: opt.quantization ?? null,
      size_gb: gb(opt.sizeBytes),
      status: "downloading",
      downloaded_gb: 0,
      speed_mb_s: 0,
      started: new Date().toISOString(),
      abort: new AbortController(),
    };
    jobs.set(id, job);
    opt
      .download({
        signal: job.abort.signal,
        onProgress: (u) => {
          job.downloaded_gb = gb(u.downloadedBytes) ?? 0;
          job.speed_mb_s = Math.round((u.speedBytesPerSecond / 1024 ** 2) * 10) / 10;
        },
        onStartFinalizing: () => (job.status = "finalizing"),
      })
      .then((key) => {
        job.status = "done";
        job.model_key = key;
        job.finished = new Date().toISOString();
      })
      .catch((e) => {
        job.status = job.abort.signal.aborted ? "cancelled" : "failed";
        job.error = e instanceof Error ? e.message : String(e);
        job.finished = new Date().toISOString();
      });
    return { job_id: id, model: entry.name, quantization: job.quantization, size_gb: job.size_gb, fit: opt.fitEstimation ?? null, status: "started" };
  },
);

tool(
  "lmstudio_download_status",
  "Progress of downloads started in this session. Can also cancel one.",
  { job_id: z.string().optional().describe("Specific job (default: all)."), cancel: z.boolean().optional() },
  { destructiveHint: false, title: "Download status" },
  async ({ job_id, cancel }) => {
    const list = job_id ? [jobs.get(job_id)].filter(Boolean) as Job[] : [...jobs.values()];
    if (job_id && !list.length) throw new Error(`No job ${job_id}.`);
    if (cancel) for (const j of list) if (j.status === "downloading") j.abort.abort();
    return list.map(({ abort, ...j }) => ({
      ...j,
      percent: j.size_gb ? Math.min(100, Math.round((j.downloaded_gb / j.size_gb) * 1000) / 10) : null,
    }));
  },
);

// ---------- runtimes ----------
tool(
  "lmstudio_runtime_engines",
  "List installed inference engines (llama.cpp CUDA/Vulkan/CPU, MLX…) and which one is selected per model format, or select a different engine.",
  {
    action: z.enum(["list", "select"]).optional().describe("Default list."),
    name: z.string().optional().describe("Engine name to select (from list)."),
    version: z.string().optional().describe("Engine version to select (from list)."),
    model_format: z.enum(["GGUF", "MLX", "GGML", "PT", "PTE", "yuzu", "OpenVINO"]).optional().describe("Format the engine should serve (default GGUF)."),
  },
  { destructiveHint: false, title: "Runtime engines" },
  async ({ action, name, version, model_format }) => {
    const client = await getClient();
    if (action === "select") {
      if (!name || !version) throw new Error("Give name and version (see action=list).");
      await client.runtime.engine.select({ name, version }, (model_format ?? "GGUF") as any);
      return { selected: { name, version, format: model_format ?? "GGUF" }, note: "Reload models for the change to take effect." };
    }
    const [engines, selections] = await Promise.all([client.runtime.engine.list(), client.runtime.engine.getSelections()]);
    return {
      selected: Object.fromEntries([...selections.entries()].map(([fmt, s]) => [fmt, `${s.name}@${s.version}`])),
      installed: engines.map((e) => ({ name: e.name, version: e.version, engine: e.engine, platform: e.platform, gpu: e.gpu ?? null, formats: e.supportedModelFormatNames })),
    };
  },
);

// ---------- escape hatch ----------
tool(
  "lmstudio_cli",
  "Run any `lms` command for anything the other tools do not cover (e.g. runtime update, import, link, daemon). Pass arguments without the leading 'lms'. Avoid streaming commands like 'log stream'.",
  {
    args: z.array(z.string()).min(1).describe('e.g. ["runtime", "update", "--all"] or ["ls", "--json"].'),
    timeout_seconds: z.number().int().min(5).max(600).optional().describe("Default 120."),
  },
  { destructiveHint: true, title: "Run lms CLI" },
  async ({ args, timeout_seconds }) => {
    if (args[0] === "log" && args[1] === "stream") throw new Error("'lms log stream' never ends; it cannot run inside a tool call.");
    const r = await runLms(args, (timeout_seconds ?? 120) * 1000);
    return { ok: r.ok, stdout: r.stdout.slice(-20000), stderr: r.stderr.slice(-5000) };
  },
);

// ---------- start ----------
const transport = new StdioServerTransport();
await server.connect(transport);
process.stderr.write(`lmstudio-mcp ${VERSION} ready (stdio)\n`);
