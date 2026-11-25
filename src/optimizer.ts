/**
 * Load-settings optimizer for LM Studio.
 *
 * Pure search logic: it never guesses memory use. Every candidate configuration is
 * checked against an Estimator (LM Studio's own estimateResourcesUsage in production,
 * a fake in tests), and the search keeps only configurations that fit the VRAM and RAM
 * budgets with the requested headroom and pass LM Studio's load guardrails.
 */

export type KvQuant = "f32" | "f16" | "q8_0" | "q4_0" | "q4_1" | "iq4_nl" | "q5_0" | "q5_1";
export type Goal = "balanced" | "max_context" | "max_speed" | "max_quality";

export interface CandidateConfig {
  contextLength: number;
  gpuRatio: number | "max" | "off";
  offloadKVCacheToGpu: boolean;
  flashAttention: boolean;
  kvQuant: KvQuant | false; // false = LM Studio default (f16)
}

export interface Estimate {
  vramBytes: number;
  totalBytes: number;
  passesGuardrails: boolean;
  confidence: "high" | "low";
}

export type Estimator = (cfg: CandidateConfig) => Promise<Estimate>;

export interface OptimizeInput {
  goal: Goal;
  maxContextLength: number; // the model's trained maximum
  vramBytes: number; // detected VRAM (0 = no usable GPU)
  ramBytes: number; // detected system RAM
  vramHeadroomPct: number; // keep this % of VRAM free
  ramHeadroomPct: number; // keep this % of RAM free
  minContext: number; // never go below this
  targetContext?: number; // optional explicit context goal
}

export interface OptimizeResult {
  config: CandidateConfig;
  estimate: Estimate;
  placement: "full_gpu" | "partial_gpu" | "cpu_only";
  budgets: { vramBudgetBytes: number; ramBudgetBytes: number };
  estimatorCalls: number;
  notes: string[];
}

/** Context lengths are searched in steps of this many tokens. */
export const CONTEXT_STEP = 256;
/** GPU offload ratios are searched in steps of 5 %. */
export const RATIO_STEP = 0.05;

const DEFAULT_TARGET: Record<Goal, number> = {
  max_speed: 8192,
  max_quality: 16384,
  balanced: 32768,
  max_context: Number.POSITIVE_INFINITY,
};

/** KV-cache precision options tried per goal, best quality first. */
const KV_LADDER: Record<Goal, Array<KvQuant | false>> = {
  max_quality: [false, "q8_0"],
  // f16 KV avoids dequantization overhead; q8_0 only if needed to keep the model fully on GPU.
  max_speed: [false, "q8_0"],
  balanced: ["q8_0", "q4_0"],
  max_context: ["q8_0", "q4_0"],
};

function floorStep(n: number, step: number): number {
  return Math.floor(n / step) * step;
}

export async function optimizeLoadConfig(
  input: OptimizeInput,
  estimate: Estimator,
): Promise<OptimizeResult | null> {
  const notes: string[] = [];
  let calls = 0;
  const vramBudget = Math.max(0, input.vramBytes * (1 - input.vramHeadroomPct / 100));
  const ramBudget = Math.max(0, input.ramBytes * (1 - input.ramHeadroomPct / 100));

  const maxCtx = Math.max(CONTEXT_STEP, floorStep(input.maxContextLength, CONTEXT_STEP));
  const minCtx = Math.min(maxCtx, Math.max(CONTEXT_STEP, floorStep(input.minContext, CONTEXT_STEP)));
  const rawTarget = input.targetContext ?? DEFAULT_TARGET[input.goal];
  const goalCtx = Math.max(minCtx, Math.min(maxCtx, floorStep(Math.min(rawTarget, maxCtx), CONTEXT_STEP)));

  const cache = new Map<string, Estimate>();
  async function check(cfg: CandidateConfig): Promise<{ ok: boolean; vramOk: boolean; est: Estimate }> {
    const key = JSON.stringify(cfg);
    let est = cache.get(key);
    if (!est) {
      calls++;
      est = await estimate(cfg);
      cache.set(key, est);
    }
    const ramPart = Math.max(0, est.totalBytes - est.vramBytes);
    const vramOk = est.vramBytes <= vramBudget;
    const ok = est.passesGuardrails && vramOk && ramPart <= ramBudget;
    return { ok, vramOk, est };
  }

  /** Largest context in [lo, hi] (multiples of CONTEXT_STEP) that fits, or null. Assumes memory grows with context. */
  async function maxFittingContext(base: Omit<CandidateConfig, "contextLength">, lo: number, hi: number) {
    if (!(await check({ ...base, contextLength: lo })).ok) return null;
    if ((await check({ ...base, contextLength: hi })).ok) return hi;
    let good = lo;
    let bad = hi;
    while (bad - good > CONTEXT_STEP) {
      const mid = floorStep((good + bad) / 2, CONTEXT_STEP);
      if (mid <= good) break;
      if ((await check({ ...base, contextLength: mid })).ok) good = mid;
      else bad = mid;
    }
    return good;
  }

  /**
   * Largest GPU ratio (multiple of RATIO_STEP, < 1) that fits at the given context, or null.
   * VRAM use rises with the ratio while RAM use falls, so the feasible ratios form a window.
   * Search the VRAM limit alone (monotone), then check RAM there: the highest VRAM-fitting
   * ratio also leaves the least in RAM, so if it fails on RAM, every ratio does.
   */
  async function maxFittingRatio(base: Omit<CandidateConfig, "gpuRatio" | "contextLength">, ctx: number) {
    const steps = Math.round(1 / RATIO_STEP); // 20
    const at = (i: number) => check({ ...base, contextLength: ctx, gpuRatio: round2(i * RATIO_STEP) });
    let lo = 1; // 0.05
    let hi = steps - 1; // 0.95
    if (!(await at(lo)).vramOk) return null;
    let best = lo;
    if ((await at(hi)).vramOk) best = hi;
    else {
      while (hi - lo > 1) {
        const mid = Math.floor((lo + hi) / 2);
        if ((await at(mid)).vramOk) lo = mid;
        else hi = mid;
      }
      best = lo;
    }
    return (await at(best)).ok ? round2(best * RATIO_STEP) : null;
  }

  type Found = { config: CandidateConfig; est: Estimate; placement: OptimizeResult["placement"] };
  let best: Found | null = null;
  const better = (a: Found, b: Found | null): boolean => {
    if (!b) return true;
    const rank = { full_gpu: 2, partial_gpu: 1, cpu_only: 0 } as const;
    if (input.goal === "max_context") {
      if (a.config.contextLength !== b.config.contextLength) return a.config.contextLength > b.config.contextLength;
      return rank[a.placement] > rank[b.placement];
    }
    if (rank[a.placement] !== rank[b.placement]) return rank[a.placement] > rank[b.placement];
    // For quality, an unquantized KV cache beats extra context at the same placement.
    if (input.goal === "max_quality" && (a.config.kvQuant === false) !== (b.config.kvQuant === false))
      return a.config.kvQuant === false;
    if (a.placement === "partial_gpu" && a.config.gpuRatio !== b.config.gpuRatio)
      return (a.config.gpuRatio as number) > (b.config.gpuRatio as number);
    return a.config.contextLength > b.config.contextLength;
  };

  const hasGpu = input.vramBytes > 0;
  if (!hasGpu) notes.push("No usable GPU VRAM was detected, so only CPU placement was considered.");

  for (const kvQuant of KV_LADDER[input.goal]) {
    // V-cache quantization requires Flash Attention; FA is also the faster path, so keep it on.
    const fa = true;

    // 1) Full GPU offload, KV cache in VRAM.
    if (hasGpu) {
      const base = { gpuRatio: "max" as const, offloadKVCacheToGpu: true, flashAttention: fa, kvQuant };
      const ctx = await maxFittingContext(base, minCtx, goalCtx);
      if (ctx !== null) {
        const cfg = { ...base, contextLength: ctx };
        const found: Found = { config: cfg, est: (await check(cfg)).est, placement: "full_gpu" };
        if (better(found, best)) best = found;
        if (ctx === goalCtx) break; // goal fully met at this KV precision; stop before trading quality
        continue;
      }

      // 2) Partial offload: KV cache in RAM, as many layers on GPU as fit at the goal context.
      const pBase = { offloadKVCacheToGpu: false, flashAttention: fa, kvQuant };
      let pctx = goalCtx;
      let ratio = await maxFittingRatio(pBase, pctx);
      if (ratio === null) {
        pctx = minCtx;
        ratio = await maxFittingRatio(pBase, pctx);
      }
      if (ratio !== null) {
        const ctx2 = (await maxFittingContext({ ...pBase, gpuRatio: ratio }, pctx, goalCtx)) ?? pctx;
        const cfg = { ...pBase, gpuRatio: ratio, contextLength: ctx2 };
        const found: Found = { config: cfg, est: (await check(cfg)).est, placement: "partial_gpu" };
        if (better(found, best)) best = found;
        if (ctx2 === goalCtx) break;
        continue;
      }
    }

    // 3) CPU only.
    const cBase = { gpuRatio: "off" as const, offloadKVCacheToGpu: false, flashAttention: fa, kvQuant };
    const cctx = await maxFittingContext(cBase, minCtx, goalCtx);
    if (cctx !== null) {
      const cfg = { ...cBase, contextLength: cctx };
      const found: Found = { config: cfg, est: (await check(cfg)).est, placement: "cpu_only" };
      if (better(found, best)) best = found;
      if (cctx === goalCtx) break;
    }
  }

  if (!best) return null;

  if (best.config.contextLength < goalCtx && Number.isFinite(rawTarget))
    notes.push(
      `Target context ${goalCtx} did not fit; the largest that fits is ${best.config.contextLength}.`,
    );
  if (best.config.kvQuant && best.config.kvQuant !== "f16" && best.config.kvQuant !== "f32")
    notes.push(`KV cache quantized to ${best.config.kvQuant} (K and V) to save memory; this needs Flash Attention, which is on.`);
  if (best.placement === "partial_gpu")
    notes.push(`Only ${Math.round((best.config.gpuRatio as number) * 100)}% of layers fit on the GPU; expect slower generation than full offload. A smaller quantization of this model would run faster.`);
  if (best.placement === "cpu_only") notes.push("Model runs on CPU only; generation will be slow.");
  if (best.est.confidence === "low")
    notes.push("LM Studio rated this memory estimate as low confidence; check actual VRAM after loading.");

  return {
    config: best.config,
    estimate: best.est,
    placement: best.placement,
    budgets: { vramBudgetBytes: Math.floor(vramBudget), ramBudgetBytes: Math.floor(ramBudget) },
    estimatorCalls: calls,
    notes,
  };
}

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}
