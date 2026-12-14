/**
 * TypeScript port of server/engine.py + clickhouse/udf.py response formatting.
 *
 * Implements bounded validation, univariate/multivariate forecasting, and causal
 * rolling-window anomaly scoring matching the ClickHouse UDF schemas verbatim.
 */

import type { Chronos3Forecaster, ForecastItem, ModelPrediction } from "./chronos3";

export const MODEL_NAME = "chronos-3";
export const MAX_POINTS = 8192;
export const MAX_HORIZON = 256;
export const MAX_CHANNELS = 8;
export const MAX_VALUES = 131072;
export const MAX_WINDOWS = 128;
export const MAX_WORK = 2097152;

export interface ForecastPoint {
  expected: number;
  lower_bound: number;
  upper_bound: number;
  quantiles: Array<{ level: number; value: number }>;
}

export interface AnomalyPoint {
  expected: number | null;
  lower_bound: number | null;
  upper_bound: number | null;
  anomaly_score: number | null;
  is_anomaly: 0 | 1;
}

export interface AnomalyOptions {
  horizon?: number;
  warmup?: number;
  score_last_n?: number;
  threshold?: number;
  past_covariates?: number[][];
  future_covariates?: number[][];
}

function checkInt(value: unknown, name: string, low: number, high: number): number {
  if (typeof value !== "number" || !Number.isInteger(value) || value < low || value > high) {
    throw new Error(`${name} must be an integer between ${low} and ${high}`);
  }
  return value;
}

function checkMatrix(value: unknown, name: string, expectedLen: number | null, required = false): number[][] {
  if (!Array.isArray(value) || value.length > MAX_CHANNELS) {
    throw new Error(`${name} must be an array of at most ${MAX_CHANNELS} channels`);
  }
  if (required && value.length === 0) {
    throw new Error(`${name} must contain at least one channel`);
  }
  let len = expectedLen;
  for (const ch of value) {
    if (!Array.isArray(ch) || ch.length === 0 || ch.length > MAX_POINTS + MAX_HORIZON) {
      throw new Error(`${name} channels must be nonempty bounded arrays`);
    }
    if (len === null) len = ch.length;
    if (ch.length !== len) {
      throw new Error(`${name} channels have an incorrect length (expected ${len}, got ${ch.length})`);
    }
    for (const x of ch) {
      if (typeof x !== "number" || !Number.isFinite(x) || Math.abs(x) > 1e20) {
        throw new Error(`${name} values must be finite numbers with magnitude at most 1e20`);
      }
    }
  }
  return value as number[][];
}

function checkPrediction(pred: ModelPrediction, channels: number, horizon: number): void {
  for (const key of ["expected", "lower_bound", "upper_bound"] as const) {
    const vals = pred[key];
    if (vals.length !== channels || vals.some((c) => c.length !== horizon)) {
      throw new Error("model returned an incorrect prediction shape");
    }
    if (vals.some((c) => c.some((x) => !Number.isFinite(x)))) {
      throw new Error("model returned a nonfinite prediction");
    }
  }
  for (let c = 0; c < channels; c++) {
    for (let t = 0; t < horizon; t++) {
      if (!(pred.lower_bound[c][t] <= pred.expected[c][t] && pred.expected[c][t] <= pred.upper_bound[c][t])) {
        throw new Error("model returned unordered quantiles");
      }
    }
  }
}

function formatForecastRows(pred: ModelPrediction): ForecastPoint[][] {
  const levels = pred.quantile_levels;
  return pred.expected.map((_, c) =>
    pred.expected[c].map((__, t) => ({
      expected: pred.expected[c][t],
      lower_bound: pred.lower_bound[c][t],
      upper_bound: pred.upper_bound[c][t],
      quantiles: levels.map((level, q) => ({ level, value: pred.quantiles[c][t][q] })),
    })),
  );
}

export class BrowserTimeseriesEngine {
  constructor(private readonly forecaster: Chronos3Forecaster) {}

  async forecast(values: number[], horizon: number): Promise<ForecastPoint[]> {
    const rows = await this.forecastMultivariate([values], horizon, [], []);
    return rows[0];
  }

  async forecastMultivariate(
    targetsRaw: number[][],
    horizonRaw: number,
    pastRaw: number[][],
    futureRaw: number[][],
  ): Promise<ForecastPoint[][]> {
    const horizon = checkInt(horizonRaw, "horizon", 1, MAX_HORIZON);
    const targets = checkMatrix(targetsRaw, "targets", null, true);
    const size = checkInt(targets[0].length, "history length", 8, MAX_POINTS);
    const past = checkMatrix(pastRaw, "past_covariates", size);
    const future = checkMatrix(futureRaw, "future_covariates", size + horizon);
    const channels = targets.length + past.length + future.length;
    if (channels > MAX_CHANNELS) {
      throw new Error(`at most ${MAX_CHANNELS} total channels per input`);
    }
    const totalValues = [...targets, ...past, ...future].reduce((a, c) => a + c.length, 0);
    if (totalValues > MAX_VALUES || totalValues > MAX_WORK) {
      throw new Error("request exceeds the total values or work limit");
    }

    const item: ForecastItem = {
      targets,
      past_covariates: past,
      future_covariates: future,
    };
    const pred = await this.forecaster.predict(item, horizon);
    checkPrediction(pred, targets.length, horizon);
    return formatForecastRows(pred);
  }

  async detectAnomalies(valuesRaw: number[], optionsJson: string): Promise<AnomalyPoint[]> {
    const parsed = JSON.parse(optionsJson) as Record<string, unknown>;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new Error("anomaly options must be a JSON object");
    }
    const allowed = new Set([
      "horizon",
      "warmup",
      "score_last_n",
      "threshold",
      "past_covariates",
      "future_covariates",
    ]);
    for (const k of Object.keys(parsed)) {
      if (!allowed.has(k)) throw new Error(`unsupported anomaly option: ${k}`);
    }

    const targets = checkMatrix([valuesRaw], "targets", null, true);
    const size = checkInt(targets[0].length, "history length", 8, MAX_POINTS);
    const horizon = checkInt(parsed.horizon ?? 16, "horizon", 1, MAX_HORIZON);
    const warmup = checkInt(parsed.warmup ?? 32, "warmup", 8, MAX_POINTS - 1);
    const last = checkInt(parsed.score_last_n ?? 0, "score_last_n", 0, MAX_POINTS);
    const threshold = parsed.threshold ?? 1.0;
    if (typeof threshold !== "number" || !Number.isFinite(threshold) || threshold <= 0) {
      throw new Error("threshold must be a finite positive number");
    }
    const past = checkMatrix(parsed.past_covariates ?? [], "past_covariates", size);
    const future = checkMatrix(parsed.future_covariates ?? [], "future_covariates", size);
    const channels = 1 + past.length + future.length;
    if (channels > MAX_CHANNELS) {
      throw new Error(`at most ${MAX_CHANNELS} total channels per input`);
    }
    if (size <= warmup) {
      throw new Error("history must be longer than warmup");
    }
    if (last > 0 && last > size - warmup) {
      throw new Error("score_last_n must leave at least warmup observations");
    }

    const start = last > 0 ? size - last : warmup;
    let windows = 0;
    let work = 0;
    for (let offset = start; offset < size; offset += horizon) {
      work += offset * channels;
      windows++;
    }
    if (windows > MAX_WINDOWS || work > MAX_WORK) {
      throw new Error("request exceeds forecast-window work limit");
    }

    const out: AnomalyPoint[] = Array.from({ length: size }, () => ({
      expected: null,
      lower_bound: null,
      upper_bound: null,
      anomaly_score: null,
      is_anomaly: 0,
    }));

    const series = targets[0];
    for (let offset = start; offset < size; offset += horizon) {
      const steps = Math.min(horizon, size - offset);
      const windowItem: ForecastItem = {
        targets: [series.slice(0, offset)],
        past_covariates: past.map((c) => c.slice(0, offset)),
        future_covariates: future.map((c) => c.slice(0, offset + steps)),
      };
      const pred = await this.forecaster.predict(windowItem, steps);
      checkPrediction(pred, 1, steps);

      for (let t = 0; t < steps; t++) {
        const index = offset + t;
        const expected = pred.expected[0][t];
        const lower = pred.lower_bound[0][t];
        const upper = pred.upper_bound[0][t];
        const observed = series[index];
        const side = observed >= expected ? upper - expected : expected - lower;
        const scale = Math.max(side, Math.max(Math.abs(expected), 1.0) * 1e-6);
        const score = Math.abs(observed - expected) / scale;
        out[index] = {
          expected,
          lower_bound: lower,
          upper_bound: upper,
          anomaly_score: score,
          is_anomaly: score > threshold ? 1 : 0,
        };
      }
    }

    return out;
  }
}
