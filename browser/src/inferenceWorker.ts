/**
 * Web Worker running Chronos-3 ONNX inference via onnxruntime-web (WebGPU primary, WASM fallback).
 * Persists both the Chronos-3 ONNX weights and ORT WASM runtime in browser Cache Storage
 * so repeat visits load from local disk without re-downloading.
 */

import * as ort from "onnxruntime-web/all";
import { CACHE_PREFIX, fetchCachedBinary, pruneOldCaches } from "./assetCache";
import { Chronos3Forecaster, type Chronos3ModelConfig, type OnnxSessionRunner } from "./chronos3";
import { BrowserTimeseriesEngine } from "./engine";

export type WorkerRequest =
  | { id: number; type: "init"; modelBaseUrl: string; ortBaseUrl: string; useGzipOrt?: boolean }
  | { id: number; type: "forecast"; values: number[]; horizon: number }
  | {
      id: number;
      type: "forecastMultivariate";
      targets: number[][];
      horizon: number;
      pastCovariates: number[][];
      futureCovariates: number[][];
    }
  | { id: number; type: "detectAnomalies"; values: number[]; optionsJson: string };

export type WorkerResponse =
  | { id: number; ok: true; result: unknown }
  | { id: number; ok: false; error: string }
  | { type: "progress"; stage: string; loaded?: number; total?: number };

let engine: BrowserTimeseriesEngine | null = null;
let activeBackend: "webgpu" | "wasm" = "wasm";
let modelMeta: Chronos3ModelConfig | null = null;

async function initModel(modelBaseUrl: string, ortBaseUrl: string, useGzipOrt = false) {
  const ortPrefix = ortBaseUrl.endsWith("/") ? ortBaseUrl : ortBaseUrl + "/";
  ort.env.wasm.numThreads =
    typeof SharedArrayBuffer !== "undefined" ? Math.min(navigator.hardwareConcurrency || 4, 4) : 1;

  const base = modelBaseUrl.replace(/\/+$/, "");
  self.postMessage({ type: "progress", stage: "Fetching Chronos-3 config..." } satisfies WorkerResponse);
  const cfgRes = await fetch(`${base}/config.json`);
  if (!cfgRes.ok) throw new Error(`Failed to fetch model config: ${cfgRes.status}`);
  modelMeta = (await cfgRes.json()) as Chronos3ModelConfig;

  const modelCacheName = `${CACHE_PREFIX}model-${modelMeta.model_id.replace(/[^A-Za-z0-9_.-]/g, "_")}-${modelMeta.revision}`;
  const ortVersion = typeof __ORT_VERSION__ !== "undefined" ? __ORT_VERSION__ : "latest";
  const ortCacheName = `${CACHE_PREFIX}ort-${ortVersion}`;
  const chdbVersion = typeof __CHDB_VERSION__ !== "undefined" ? __CHDB_VERSION__ : "latest";
  const chdbCacheName = `${CACHE_PREFIX}chdb-${chdbVersion}`;

  // Clean up caches from older model revisions or package upgrades
  void pruneOldCaches(new Set([modelCacheName, ortCacheName, chdbCacheName]));

  // 1. Load ORT JSEP WASM binary via Cache Storage (gz-compressed in prod builds)
  const ortWasmUrl = `${ortPrefix}ort-wasm-simd-threaded.jsep.wasm${useGzipOrt ? ".gz" : ""}`;
  let ortBlobUrl: string | null = null;
  let ortFromCache = false;
  try {
    const ortLoaded = await fetchCachedBinary(ortWasmUrl, ortCacheName);
    ortFromCache = ortLoaded.fromCache;
    ortBlobUrl = URL.createObjectURL(new Blob([ortLoaded.buffer], { type: "application/wasm" }));
    ort.env.wasm.wasmPaths = {
      mjs: `${ortPrefix}ort-wasm-simd-threaded.jsep.mjs`,
      wasm: ortBlobUrl,
    };
  } catch (err) {
    console.warn("Cached ORT wasm pre-fetch failed, falling back to default wasmPaths:", err);
    ort.env.wasm.wasmPaths = ortPrefix;
  }

  // 2. Load Chronos-3 ONNX weights via Cache Storage
  const modelLoaded = await fetchCachedBinary(`${base}/model.onnx`, modelCacheName, (loaded, total) => {
    self.postMessage({
      type: "progress",
      stage: "Downloading Chronos-3 ONNX weights...",
      loaded,
      total,
    } satisfies WorkerResponse);
  });
  const modelBytes = modelLoaded.buffer;

  let session: ort.InferenceSession | null = null;
  const hasWebGpu = typeof navigator !== "undefined" && "gpu" in navigator;
  if (hasWebGpu) {
    try {
      const adapter = await (
        navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }
      ).gpu?.requestAdapter();
      if (adapter) {
        self.postMessage({
          type: "progress",
          stage: modelLoaded.fromCache ? "Compiling cached Chronos-3 for WebGPU..." : "Compiling Chronos-3 for WebGPU...",
        } satisfies WorkerResponse);
        session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ["webgpu"],
          graphOptimizationLevel: "all",
        });
        activeBackend = "webgpu";
      }
    } catch (err) {
      console.warn("WebGPU session creation failed, falling back to WASM:", err);
    }
  }

  if (!session) {
    self.postMessage({
      type: "progress",
      stage: modelLoaded.fromCache ? "Loading cached Chronos-3 on WASM CPU..." : "Initializing Chronos-3 on WASM CPU...",
    } satisfies WorkerResponse);
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    activeBackend = "wasm";
  }

  const runner: OnnxSessionRunner = {
    async run(feeds) {
      const ortFeeds: Record<string, ort.Tensor> = {};
      for (const [k, v] of Object.entries(feeds)) {
        ortFeeds[k] = new ort.Tensor(v.type, v.data, v.dims);
      }
      const out = await session!.run(ortFeeds);
      const mapped: Record<string, { data: Float32Array | BigInt64Array; dims: readonly number[] }> = {};
      for (const [k, t] of Object.entries(out)) {
        mapped[k] = { data: t.data as Float32Array | BigInt64Array, dims: t.dims };
      }
      return mapped;
    },
  };

  const forecaster = new Chronos3Forecaster(runner, modelMeta);
  engine = new BrowserTimeseriesEngine(forecaster);

  return {
    backend: activeBackend,
    modelId: modelMeta.model_id,
    quantiles: modelMeta.quantiles.length,
    modelBytes: modelBytes.byteLength,
    fromCache: modelLoaded.fromCache && ortFromCache,
  };
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  try {
    let result: unknown;
    if (msg.type === "init") {
      result = await initModel(msg.modelBaseUrl, msg.ortBaseUrl, msg.useGzipOrt);
    } else {
      if (!engine) throw new Error("Chronos-3 model is not initialized yet");
      if (msg.type === "forecast") {
        result = await engine.forecast(msg.values, msg.horizon);
      } else if (msg.type === "forecastMultivariate") {
        result = await engine.forecastMultivariate(
          msg.targets,
          msg.horizon,
          msg.pastCovariates,
          msg.futureCovariates,
        );
      } else if (msg.type === "detectAnomalies") {
        result = await engine.detectAnomalies(msg.values, msg.optionsJson);
      }
    }
    self.postMessage({ id: msg.id, ok: true, result } satisfies WorkerResponse);
  } catch (err) {
    self.postMessage({
      id: msg.id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    } satisfies WorkerResponse);
  }
};
