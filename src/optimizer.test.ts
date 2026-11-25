import { test } from "node:test";
import assert from "node:assert/strict";
import { optimizeLoadConfig, CONTEXT_STEP, type CandidateConfig, type Estimate, type OptimizeInput } from "./optimizer.js";

const GiB = 1024 ** 3;

/**
 * Fake LM Studio estimator with llama.cpp-like memory maths:
 * weights split by GPU ratio; KV cache = tokens × bytes/token × precision factor,
 * placed in VRAM only when offloadKVCacheToGpu; fixed 0.5 GiB compute buffer on GPU.
 */
function fakeEstimator(modelBytes: number, kvBytesPerTokenF16: number, vram: number, ram: number) {
  const factor = (q: CandidateConfig["kvQuant"]) => (q === "q8_0" ? 0.53 : q === "q4_0" ? 0.28 : 1);
  return async (c: CandidateConfig): Promise<Estimate> => {
    const ratio = c.gpuRatio === "max" ? 1 : c.gpuRatio === "off" ? 0 : c.gpuRatio;
    const kv = c.contextLength * kvBytesPerTokenF16 * factor(c.kvQuant);
    const gpuWeights = modelBytes * ratio;
    const vramBytes = (ratio > 0 ? 0.5 * GiB : 0) + gpuWeights + (c.offloadKVCacheToGpu && ratio > 0 ? kv : 0);
    const totalBytes = modelBytes + kv + (ratio > 0 ? 0.5 * GiB : 0);
    return { vramBytes, totalBytes, passesGuardrails: totalBytes <= vram + ram, confidence: "high" };
  };
}

const base = (o: Partial<OptimizeInput>): OptimizeInput => ({
  goal: "balanced",
  maxContextLength: 131072,
  vramBytes: 12 * GiB,
  ramBytes: 32 * GiB,
  vramHeadroomPct: 10,
  ramHeadroomPct: 20,
  minContext: 4096,
  ...o,
});

// Llama-3-8B-like: 4.9 GiB Q4_K_M, 128 KiB/token f16 KV.
const llama8b = (vram = 12 * GiB, ram = 32 * GiB) => fakeEstimator(4.9 * GiB, 131072, vram, ram);

test("balanced on 12 GB GPU: full offload at 32k with f16-equivalent budget kept", async () => {
  const r = await optimizeLoadConfig(base({}), llama8b());
  assert.ok(r);
  assert.equal(r.placement, "full_gpu");
  assert.equal(r.config.contextLength, 32768);
  assert.equal(r.config.gpuRatio, "max");
  assert.ok(r.estimate.vramBytes <= r.budgets.vramBudgetBytes);
});

test("max_context finds the exact largest context that fits VRAM (to 256 tokens)", async () => {
  const input = base({ goal: "max_context" });
  const est = llama8b();
  const r = await optimizeLoadConfig(input, est);
  assert.ok(r);
  assert.equal(r.placement, "full_gpu");
  assert.equal(r.config.contextLength % CONTEXT_STEP, 0);
  // the next step up must NOT fit, unless we already hit the model maximum
  if (r.config.contextLength < 131072) {
    const next = await est({ ...r.config, contextLength: r.config.contextLength + CONTEXT_STEP });
    assert.ok(next.vramBytes > r.budgets.vramBudgetBytes, "next context step should exceed the budget");
  }
  // budget = 10.8 GiB; q4 KV gives (10.8-0.5-4.9) GiB / (131072*0.28) ≈ 158k > 131k → model max
  assert.equal(r.config.contextLength, 131072);
  assert.equal(r.config.kvQuant, "q4_0");
});

test("max_quality keeps the KV cache unquantized when it fits", async () => {
  const r = await optimizeLoadConfig(base({ goal: "max_quality" }), llama8b());
  assert.ok(r);
  assert.equal(r.config.kvQuant, false);
  assert.equal(r.config.contextLength, 16384);
});

test("max_speed: full GPU at 8k, f16 KV", async () => {
  const r = await optimizeLoadConfig(base({ goal: "max_speed" }), llama8b());
  assert.ok(r);
  assert.equal(r.placement, "full_gpu");
  assert.equal(r.config.contextLength, 8192);
  assert.equal(r.config.kvQuant, false);
});

test("model larger than VRAM falls back to the biggest partial offload", async () => {
  // 30B-ish: 18 GiB weights, 6 GiB GPU
  const est = fakeEstimator(18 * GiB, 98304, 6 * GiB, 32 * GiB);
  const r = await optimizeLoadConfig(base({ vramBytes: 6 * GiB }), est);
  assert.ok(r);
  assert.equal(r.placement, "partial_gpu");
  assert.equal(r.config.offloadKVCacheToGpu, false);
  const ratio = r.config.gpuRatio as number;
  // budget 5.4 GiB - 0.5 compute = 4.9 / 18 = 0.272 → 0.25 is the largest 5% step
  assert.equal(ratio, 0.25);
});

test("regression: model too big for RAM alone and VRAM alone still fits split across both", async () => {
  // 70B Q4: 40 GiB weights, 24 GiB GPU, 32 GiB RAM. At low offload RAM overflows, at high offload VRAM does.
  const est = fakeEstimator(40 * GiB, 131072, 24 * GiB, 32 * GiB);
  const r = await optimizeLoadConfig(base({ vramBytes: 24 * GiB, ramBytes: 32 * GiB }), est);
  assert.ok(r, "should find a partial-offload configuration");
  assert.equal(r.placement, "partial_gpu");
  // VRAM budget 21.6 GiB: 0.5 + 40r <= 21.6 → r <= 0.5275 → 0.50
  assert.equal(r.config.gpuRatio, 0.5);
  assert.equal(r.config.contextLength, 32768);
});

test("no GPU: CPU-only placement", async () => {
  const r = await optimizeLoadConfig(base({ vramBytes: 0 }), llama8b(0));
  assert.ok(r);
  assert.equal(r.placement, "cpu_only");
  assert.equal(r.config.gpuRatio, "off");
});

test("impossible fit returns null", async () => {
  const est = fakeEstimator(80 * GiB, 131072, 8 * GiB, 16 * GiB);
  const r = await optimizeLoadConfig(base({ vramBytes: 8 * GiB, ramBytes: 16 * GiB }), est);
  assert.equal(r, null);
});

test("search stays cheap (estimator calls bounded)", async () => {
  const r = await optimizeLoadConfig(base({ goal: "max_context" }), llama8b());
  assert.ok(r);
  assert.ok(r.estimatorCalls < 40, `too many estimator calls: ${r.estimatorCalls}`);
});
