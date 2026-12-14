/**
 * Browser/Node Chronos-3 ONNX inference runtime.
 *
 * Ports Chronos3Model preprocessing (InstanceNorm, frame scale features, patching,
 * group-anchored positions), context upsampling (4x for short histories), and
 * monotone quantile postprocessing so the exported ONNX graph runs identically to
 * PyTorch Chronos3Pipeline on both WebGPU and WASM backends.
 */

export interface Chronos3ModelConfig {
  model_id: string;
  revision: string;
  context_length: number;
  input_patch_size: number;
  output_patch_size: number;
  max_output_patches: number;
  time_encoding_scale: number;
  use_arcsinh: boolean;
  use_reg_token: boolean;
  has_text_prefix: boolean;
  quantiles: number[];
  median_index: number;
  quantile_increment_scale: number[];
  upsampling_factor: number;
  upsampling_max_history: number;
}

export interface ForecastItem {
  targets: number[][];
  past_covariates?: number[][];
  future_covariates?: number[][];
}

export interface ModelPrediction {
  expected: number[][];
  lower_bound: number[][];
  upper_bound: number[][];
  quantile_levels: number[];
  quantiles: number[][][];
}

export interface OnnxTensorLike {
  data: Float32Array | BigInt64Array;
  dims: readonly number[];
}

export interface OnnxSessionRunner {
  run(feeds: Record<string, { type: "float32" | "int64"; data: Float32Array | BigInt64Array; dims: number[] }>): Promise<
    Record<string, OnnxTensorLike>
  >;
}

export interface PreparedInputs {
  patched_context: { type: "float32"; data: Float32Array; dims: number[] };
  patched_context_mask: { type: "float32"; data: Float32Array; dims: number[] };
  patched_future: { type: "float32"; data: Float32Array; dims: number[] };
  frame_features: { type: "float32"; data: Float32Array; dims: number[] };
  group_ids: { type: "int64"; data: BigInt64Array; dims: number[] };
  position_ids: { type: "int64"; data: BigInt64Array; dims: number[] };
  locs: Float32Array;
  scales: Float32Array;
  horizonPadded: number;
}

const SCALE_FRACTIONS = [1.0, 0.5, 0.25, 0.125] as const;

function linQuantileSorted(sorted: Float64Array, count: number, p: number): number {
  const last = count - 1;
  const pos = p * last;
  const lo = Math.floor(pos);
  const hi = Math.min(lo + 1, last);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/**
 * Prepare ONNX tensor inputs matching Chronos3Model._embed + _prepend_text_tokens (text=None).
 */
export function prepareOnnxInputs(
  context: Float32Array[], // B rows, each length L (NaN for missing)
  futureCovariates: Float32Array[], // B rows, each length L_fut (NaN for unknown)
  groupIds: number[],
  cfg: Chronos3ModelConfig,
): PreparedInputs {
  const B = context.length;
  const patchSize = cfg.input_patch_size;
  const timeScale = cfg.time_encoding_scale;
  const maxCtx = cfg.context_length;
  const rawL = context[0].length;
  const L = Math.min(rawL, maxCtx);
  const ctxStart = rawL - L;

  const L_fut = futureCovariates[0].length;
  const N_out = Math.max(1, Math.ceil(L_fut / patchSize));
  const horizonPadded = N_out * patchSize;

  const locs = new Float32Array(B);
  const scales = new Float32Array(B);
  const eps = 1e-5;

  // 1. InstanceNorm (loc, scale) matching layers.InstanceNorm in float32
  for (let b = 0; b < B; b++) {
    const row = context[b];
    let count = 0;
    let sum = 0;
    let hi = -Infinity;
    let lo = Infinity;
    for (let t = 0; t < L; t++) {
      const v = row[ctxStart + t];
      if (!Number.isNaN(v)) {
        count++;
        sum += v;
        if (v > hi) hi = v;
        if (v < lo) lo = v;
      }
    }
    if (count === 0) {
      locs[b] = 0;
      scales[b] = 1;
    } else if (hi === lo) {
      locs[b] = hi;
      scales[b] = eps;
    } else {
      const mean = Math.fround(sum / count);
      let sqSum = 0;
      for (let t = 0; t < L; t++) {
        const v = row[ctxStart + t];
        if (!Number.isNaN(v)) {
          const d = v - mean;
          sqSum += d * d;
        }
      }
      const std = Math.fround(Math.sqrt(sqSum / count));
      locs[b] = mean;
      scales[b] = std === 0 ? eps : std;
    }
  }

  // 2. Frame features (B, 11) matching text_layers.FrameToken + context_scale_features
  const frameFeatures = new Float32Array(B * 11);
  if (cfg.has_text_prefix) {
    const scratch = new Float64Array(L);
    for (let b = 0; b < B; b++) {
      const row = context[b];
      const locB = locs[b];
      const rawScale = scales[b];
      const degen = rawScale < 1e-3 ? 1.0 : 0.0;
      const sc = Math.max(rawScale, 1e-3);
      const base = b * 11;
      frameFeatures[base + 0] = Math.asinh(locB / sc);
      frameFeatures[base + 1] = Math.sign(locB) * Math.log1p(Math.abs(locB));
      frameFeatures[base + 2] = Math.log(sc);
      frameFeatures[base + 3] = degen;

      let first = L;
      for (let t = 0; t < L; t++) {
        if (Number.isFinite(row[ctxStart + t])) {
          first = t;
          break;
        }
      }
      const nSpan = L - first;
      let col = 4;
      for (const frac of SCALE_FRACTIONS) {
        const k = Math.floor(nSpan * frac);
        const startT = L - k;
        let wCount = 0;
        let wSum = 0;
        for (let t = startT; t < L; t++) {
          const v = row[ctxStart + t];
          if (Number.isFinite(v)) {
            scratch[wCount++] = v;
            wSum += v;
          }
        }
        let stdVal = 0;
        let iqrVal = 0;
        if (wCount >= 2) {
          const wm = wSum / wCount;
          let wSq = 0;
          for (let i = 0; i < wCount; i++) {
            const d = scratch[i] - wm;
            wSq += d * d;
          }
          stdVal = Math.sqrt(wSq / wCount);
          const view = scratch.subarray(0, wCount);
          view.sort();
          iqrVal = linQuantileSorted(view, wCount, 0.75) - linQuantileSorted(view, wCount, 0.25);
        }
        if (frac < 1.0) {
          frameFeatures[base + col++] = Math.log(Math.max(stdVal / sc, 1e-3));
        }
        frameFeatures[base + col++] = Math.log(Math.max(iqrVal / sc, 1e-3));
      }
    }
  }

  // 3. Left-pad and patch context -> (B, N_ctx, 3 * patchSize)
  const rem = L % patchSize;
  const padLeft = rem === 0 ? 0 : patchSize - rem;
  const L_pad = L + padLeft;
  const N_ctx = L_pad / patchSize;
  const patchDim = 3 * patchSize;

  const patchedContext = new Float32Array(B * N_ctx * patchDim);
  const patchedContextMask = new Float32Array(B * N_ctx);

  for (let b = 0; b < B; b++) {
    const row = context[b];
    const locB = locs[b];
    const scB = scales[b];
    for (let n = 0; n < N_ctx; n++) {
      const dstBase = (b * N_ctx + n) * patchDim;
      let patchObserved = 0;
      for (let p = 0; p < patchSize; p++) {
        const paddedIdx = n * patchSize + p;
        // Time encoding: (-L_pad .. -1) / time_encoding_scale
        patchedContext[dstBase + p] = (-L_pad + paddedIdx) / timeScale;
        const origIdx = paddedIdx - padLeft;
        if (origIdx >= 0) {
          const v = row[ctxStart + origIdx];
          if (!Number.isNaN(v)) {
            let scaled = (v - locB) / scB;
            if (cfg.use_arcsinh) scaled = Math.asinh(scaled);
            patchedContext[dstBase + patchSize + p] = scaled;
            patchedContext[dstBase + 2 * patchSize + p] = 1.0;
            patchObserved++;
          }
        }
      }
      patchedContextMask[b * N_ctx + n] = patchObserved > 0 ? 1.0 : 0.0;
    }
  }

  // 4. Patch future covariates -> (B, N_out, 3 * patchSize)
  const patchedFuture = new Float32Array(B * N_out * patchDim);
  for (let b = 0; b < B; b++) {
    const fRow = futureCovariates[b];
    const locB = locs[b];
    const scB = scales[b];
    for (let n = 0; n < N_out; n++) {
      const dstBase = (b * N_out + n) * patchDim;
      for (let p = 0; p < patchSize; p++) {
        const idx = n * patchSize + p;
        patchedFuture[dstBase + p] = idx / timeScale;
        if (idx < L_fut) {
          const v = fRow[idx];
          if (!Number.isNaN(v)) {
            let scaled = (v - locB) / scB;
            if (cfg.use_arcsinh) scaled = Math.asinh(scaled);
            patchedFuture[dstBase + patchSize + p] = scaled;
            patchedFuture[dstBase + 2 * patchSize + p] = 1.0;
          }
        }
      }
    }
  }

  // 5. Group IDs & group-anchored position IDs
  const groupIds64 = new BigInt64Array(B);
  for (let b = 0; b < B; b++) groupIds64[b] = BigInt(groupIds[b]);

  const T_series = N_ctx + (cfg.use_reg_token ? 1 : 0) + N_out;
  const prefixLen = cfg.has_text_prefix ? 3 : 0;
  const T_total = prefixLen + T_series;
  const positionIds = new BigInt64Array(B * T_total);

  if (cfg.has_text_prefix) {
    const sentinel = T_series + 1000;
    const rowFirst = new Int32Array(B);
    for (let b = 0; b < B; b++) {
      let firstPatch = sentinel;
      for (let n = 0; n < N_ctx; n++) {
        if (patchedContextMask[b * N_ctx + n] > 0) {
          firstPatch = n;
          break;
        }
      }
      rowFirst[b] = firstPatch;
    }
    for (let b = 0; b < B; b++) {
      let minFirst = sentinel;
      for (let j = 0; j < B; j++) {
        if (groupIds[j] === groupIds[b] && rowFirst[j] < minFirst) {
          minFirst = rowFirst[j];
        }
      }
      const anchor = BigInt((minFirst >= sentinel ? N_ctx - 1 : minFirst) - 1);
      const rowOff = b * T_total;
      positionIds[rowOff + 0] = anchor;
      positionIds[rowOff + 1] = anchor;
      positionIds[rowOff + 2] = anchor;
      for (let t = 0; t < T_series; t++) {
        positionIds[rowOff + 3 + t] = BigInt(t);
      }
    }
  } else {
    for (let b = 0; b < B; b++) {
      const rowOff = b * T_total;
      for (let t = 0; t < T_series; t++) {
        positionIds[rowOff + t] = BigInt(t);
      }
    }
  }

  return {
    patched_context: { type: "float32", data: patchedContext, dims: [B, N_ctx, patchDim] },
    patched_context_mask: { type: "float32", data: patchedContextMask, dims: [B, N_ctx] },
    patched_future: { type: "float32", data: patchedFuture, dims: [B, N_out, patchDim] },
    frame_features: { type: "float32", data: frameFeatures, dims: [B, 11] },
    group_ids: { type: "int64", data: groupIds64, dims: [B] },
    position_ids: { type: "int64", data: positionIds, dims: [B, T_total] },
    locs,
    scales,
    horizonPadded,
  };
}

/**
 * Monotone quantile head + inverse InstanceNorm + exact cummax monotonicity.
 * Returns flat Float32Array shaped (B, Q, H_pad).
 */
export function postprocessQuantiles(
  rawData: Float32Array,
  B: number,
  Q: number,
  H: number,
  locs: Float32Array,
  scales: Float32Array,
  cfg: Chronos3ModelConfig,
): Float32Array {
  const m = cfg.median_index;
  const incScale = cfg.quantile_increment_scale;
  const out = new Float32Array(B * Q * H);
  const inc = new Float64Array(Q);
  const normQ = new Float64Array(Q);

  for (let b = 0; b < B; b++) {
    const locB = locs[b];
    const scB = scales[b];
    const bOff = b * Q * H;
    for (let t = 0; t < H; t++) {
      const median = rawData[bOff + m * H + t];
      for (let q = 0; q < Q; q++) {
        const x = rawData[bOff + q * H + t];
        const sp = Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x)));
        inc[q] = sp * incScale[q];
      }
      normQ[m] = median;
      let acc = 0;
      for (let q = m + 1; q < Q; q++) {
        acc += inc[q];
        normQ[q] = median + acc;
      }
      acc = 0;
      for (let q = m - 1; q >= 0; q--) {
        acc += inc[q];
        normQ[q] = median - acc;
      }

      let runningMax = -Infinity;
      for (let q = 0; q < Q; q++) {
        const nq = cfg.use_arcsinh ? Math.sinh(normQ[q]) : normQ[q];
        const unscaled = nq * scB + locB;
        if (unscaled > runningMax) runningMax = unscaled;
        out[bOff + q * H + t] = Math.fround(runningMax);
      }
    }
  }
  return out;
}

function repeatInterleave(arr: Float32Array, factor: number): Float32Array {
  if (factor === 1) return arr;
  const out = new Float32Array(arr.length * factor);
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    const base = i * factor;
    for (let k = 0; k < factor; k++) out[base + k] = v;
  }
  return out;
}

/**
 * Chronos3Model adapter matching server/model_registry.py::ChronosModel.predict.
 */
export class Chronos3Forecaster {
  readonly config: Chronos3ModelConfig;
  private readonly session: OnnxSessionRunner;
  private readonly idx10: number;
  private readonly idx50: number;
  private readonly idx90: number;

  constructor(session: OnnxSessionRunner, config: Chronos3ModelConfig) {
    this.session = session;
    this.config = config;
    this.idx10 = config.quantiles.indexOf(0.1);
    this.idx50 = config.quantiles.indexOf(0.5);
    this.idx90 = config.quantiles.indexOf(0.9);
    if (this.idx10 < 0 || this.idx50 < 0 || this.idx90 < 0) {
      throw new Error("Chronos-3 config must include quantiles 0.1, 0.5, and 0.9");
    }
  }

  async predict(item: ForecastItem, horizon: number): Promise<ModelPrediction> {
    const numTargets = item.targets.length;
    const historyLen = item.targets[0].length;
    const pastCovs = item.past_covariates ?? [];
    const futureCovs = item.future_covariates ?? [];

    // Stack rows: [targets..., past_only_covariates..., known_future_covariates...]
    // Matches ChronosModel.predict + Chronos2Dataset grouping.
    const contextRows: Float32Array[] = [];
    const futureRows: Float32Array[] = [];

    for (const row of item.targets) {
      contextRows.push(Float32Array.from(row));
      const fut = new Float32Array(horizon);
      fut.fill(NaN);
      futureRows.push(fut);
    }
    for (const row of pastCovs) {
      contextRows.push(Float32Array.from(row));
      const fut = new Float32Array(horizon);
      fut.fill(NaN);
      futureRows.push(fut);
    }
    for (const row of futureCovs) {
      contextRows.push(Float32Array.from(row.slice(0, historyLen)));
      futureRows.push(Float32Array.from(row.slice(historyLen, historyLen + horizon)));
    }

    const B = contextRows.length;
    const groupIds = new Array<number>(B).fill(0);

    // Match Chronos3Pipeline._upsampled_rows (4x upsampling for short histories)
    const r = this.config.upsampling_factor;
    const maxPred = this.config.max_output_patches * this.config.output_patch_size;
    const maxUpHist = Math.min(this.config.upsampling_max_history, Math.floor(this.config.context_length / r));
    const useUpsampling = historyLen <= maxUpHist && r * horizon <= maxPred;
    const factor = useUpsampling ? r : 1;

    const effContext = contextRows.map((row) => repeatInterleave(row, factor));
    const effFuture = futureRows.map((row) => repeatInterleave(row, factor));
    const effHorizon = horizon * factor;

    const prepared = prepareOnnxInputs(effContext, effFuture, groupIds, this.config);
    const outputs = await this.session.run({
      patched_context: prepared.patched_context,
      patched_context_mask: prepared.patched_context_mask,
      patched_future: prepared.patched_future,
      frame_features: prepared.frame_features,
      group_ids: prepared.group_ids,
      position_ids: prepared.position_ids,
    });

    const rawTensor = outputs.raw_quantiles;
    const rawData = rawTensor.data as Float32Array;
    const Q = this.config.quantiles.length;
    const H_pad = prepared.horizonPadded;
    const unscaled = postprocessQuantiles(rawData, B, Q, H_pad, prepared.locs, prepared.scales, this.config);

    // Extract target channels, downsample by averaging over `factor`, and transpose [c, q, t] -> [c, t, q]
    const expected: number[][] = [];
    const lower_bound: number[][] = [];
    const upper_bound: number[][] = [];
    const quantiles: number[][][] = [];

    for (let c = 0; c < numTargets; c++) {
      const cOff = c * Q * H_pad;
      const cExp = new Array<number>(horizon);
      const cLow = new Array<number>(horizon);
      const cHigh = new Array<number>(horizon);
      const cQ = new Array<number[]>(horizon);

      for (let t = 0; t < horizon; t++) {
        const stepQ = new Array<number>(Q);
        for (let q = 0; q < Q; q++) {
          let sum = 0;
          const qOff = cOff + q * H_pad + t * factor;
          for (let k = 0; k < factor; k++) {
            sum += unscaled[qOff + k];
          }
          stepQ[q] = sum / factor;
        }
        // Preserve monotonicity after float averaging
        for (let q = 1; q < Q; q++) {
          if (stepQ[q] < stepQ[q - 1]) stepQ[q] = stepQ[q - 1];
        }
        cQ[t] = stepQ;
        cLow[t] = stepQ[this.idx10];
        cExp[t] = stepQ[this.idx50];
        cHigh[t] = stepQ[this.idx90];
      }

      expected.push(cExp);
      lower_bound.push(cLow);
      upper_bound.push(cHigh);
      quantiles.push(cQ);
    }

    // Sanity check effHorizon was covered
    if (effHorizon > H_pad) {
      throw new Error(`Horizon ${effHorizon} exceeded output patches ${H_pad}`);
    }

    return {
      expected,
      lower_bound,
      upper_bound,
      quantile_levels: this.config.quantiles,
      quantiles,
    };
  }
}
