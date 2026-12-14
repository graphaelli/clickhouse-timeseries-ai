/**
 * Web Worker running Chronos-3 ONNX inference via onnxruntime-web (WebGPU primary, WASM fallback).
 */

import * as ort from "onnxruntime-web/all";
import { Chronos3Forecaster, type Chronos3ModelConfig, type OnnxSessionRunner } from "./chronos3";
import { BrowserTimeseriesEngine } from "./engine";

export type WorkerRequest =
  | { id: number; type: "init"; modelBaseUrl: string; ortBaseUrl: string }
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

async function fetchWithProgress(url: string, stage: string): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${url}: ${res.status} ${res.statusText}`);
  const total = Number(res.headers.get("content-length") || 0);
  if (!res.body || !total) {
    const buf = await res.arrayBuffer();
    self.postMessage({ type: "progress", stage, loaded: buf.byteLength, total: buf.byteLength } satisfies WorkerResponse);
    return buf;
  }
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    self.postMessage({ type: "progress", stage, loaded, total } satisfies WorkerResponse);
  }
  const combined = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    combined.set(c, offset);
    offset += c.byteLength;
  }
  return combined.buffer;
}

async function initModel(modelBaseUrl: string, ortBaseUrl: string) {
  ort.env.wasm.wasmPaths = ortBaseUrl.endsWith("/") ? ortBaseUrl : ortBaseUrl + "/";
  ort.env.wasm.numThreads = typeof SharedArrayBuffer !== "undefined" ? Math.min(navigator.hardwareConcurrency || 4, 4) : 1;

  const base = modelBaseUrl.replace(/\/+$/, "");
  self.postMessage({ type: "progress", stage: "Fetching Chronos-3 config..." } satisfies WorkerResponse);
  const cfgRes = await fetch(`${base}/config.json`);
  if (!cfgRes.ok) throw new Error(`Failed to fetch model config: ${cfgRes.status}`);
  modelMeta = (await cfgRes.json()) as Chronos3ModelConfig;

  const modelBytes = await fetchWithProgress(`${base}/model.onnx`, "Downloading Chronos-3 ONNX weights...");

  let session: ort.InferenceSession | null = null;
  const hasWebGpu = typeof navigator !== "undefined" && "gpu" in navigator;
  if (hasWebGpu) {
    try {
      const adapter = await (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu?.requestAdapter();
      if (adapter) {
        self.postMessage({ type: "progress", stage: "Compiling Chronos-3 for WebGPU..." } satisfies WorkerResponse);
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
    self.postMessage({ type: "progress", stage: "Initializing Chronos-3 on WASM CPU..." } satisfies WorkerResponse);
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
  };
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  try {
    let result: unknown;
    if (msg.type === "init") {
      result = await initModel(msg.modelBaseUrl, msg.ortBaseUrl);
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
