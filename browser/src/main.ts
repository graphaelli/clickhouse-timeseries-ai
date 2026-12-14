import "./style.css";
import { AsyncChdb, selectBundle } from "chdb-wasm";
import { renderChartSvg } from "./chart";
import type { AnomalyPoint, ForecastPoint } from "./engine";
import type { WorkerRequest, WorkerResponse } from "./inferenceWorker";
import { ChdbTimeseriesRunner, type InferenceBridge } from "./sqlOrchestrator";

const PRESETS: Record<string, string> = {
  forecast: `-- Zero-shot Chronos-3 forecast (16 future steps from 64 observations)
WITH aiForecast(
    arrayMap(x -> 10.0 + 3.0 * sin(x / 5.0) + 0.04 * x, range(64)),
    toUInt32(16)
) AS forecast
SELECT
    step,
    round(p.expected, 3) AS expected,
    round(p.lower_bound, 3) AS q10,
    round(p.upper_bound, 3) AS q90,
    length(p.quantiles) AS native_quantiles
FROM (SELECT forecast)
ARRAY JOIN forecast AS p, arrayEnumerate(forecast) AS step
FORMAT PrettyCompact;`,

  quantiles: `-- Pure-SQL native quantile & interval helpers (aiForecastQuantile / aiForecastInterval)
WITH aiForecast(
    arrayMap(x -> 10.0 + sin(x / 5.0), range(64)),
    toUInt32(8)
) AS forecast
SELECT
    step,
    round(p.expected, 3) AS median,
    round(aiForecastInterval(p, 0.5).lower_bound, 3) AS q25,
    round(aiForecastInterval(p, 0.5).upper_bound, 3) AS q75,
    round(aiForecastInterval(p, 0.9).lower_bound, 3) AS q05,
    round(aiForecastInterval(p, 0.9).upper_bound, 3) AS q95,
    round(aiForecastQuantile(p, 0.99), 3) AS q99
FROM (SELECT forecast)
ARRAY JOIN forecast AS p, arrayEnumerate(forecast) AS step
FORMAT PrettyCompact;`,

  multivariate: `-- Two related targets + 1 past-only covariate + 1 known-future covariate
WITH aiForecastMultivariate(
    [arrayMap(x -> 10.0 + sin(x / 5.0), range(64)),
     arrayMap(x -> 20.0 + 2 * sin(x / 5.0), range(64))],
    toUInt32(8),
    [arrayMap(x -> toFloat64(x % 7), range(64))],
    [arrayMap(x -> toFloat64(x % 7 < 2), range(72))]
) AS fc
SELECT
    step,
    round(fc[1][step].expected, 3) AS target_1,
    round(fc[2][step].expected, 3) AS target_2
FROM numbers(1, 8) AS n
ARRAY JOIN [toUInt64(n.number)] AS step
FORMAT PrettyCompact;`,

  anomalies: `-- Causal rolling-window anomaly detection (injected spike at step 96)
WITH aiDetectAnomalies(
    arrayMap(x -> if(x = 96, 100.0, 10.0 + sin(x / 5.0)), range(100)),
    '{"warmup":32,"horizon":16,"threshold":1.0}'
) AS results
SELECT
    step - 1 AS observation,
    round(prediction.expected, 2) AS expected,
    round(prediction.lower_bound, 2) AS lower_bound,
    round(prediction.upper_bound, 2) AS upper_bound,
    round(prediction.anomaly_score, 2) AS anomaly_score,
    prediction.is_anomaly AS is_anomaly
FROM (SELECT results)
ARRAY JOIN results AS prediction, arrayEnumerate(results) AS step
WHERE step > length(results) - 8
ORDER BY observation
FORMAT PrettyCompact;`,

  table: `-- Create an in-memory ClickHouse table, aggregate per series, and forecast!
DROP TABLE IF EXISTS metrics;
CREATE TABLE metrics (series String, ts UInt32, value Float64) ENGINE = Memory;
INSERT INTO metrics
SELECT 'cpu_load', number, 40.0 + 12.0 * sin(number / 6.0) + 0.1 * number FROM numbers(64)
UNION ALL
SELECT 'mem_gb', number, 16.0 + 2.0 * cos(number / 8.0) + 0.05 * number FROM numbers(64);

WITH ordered AS (
    SELECT series, groupArray(value) AS values
    FROM (SELECT * FROM metrics ORDER BY series, ts)
    GROUP BY series
)
SELECT
    series,
    arrayMap(p -> round(p.expected, 2), aiForecast(values, toUInt32(6))) AS forecast_6
FROM ordered
ORDER BY series
FORMAT PrettyCompact;`,

  smoke: `-- Official tests/smoke.sql (all 6 assertions should print 0!)
WITH aiForecast(arrayMap(x -> 10.0 + sin(x / 5.0), range(64)), toUInt32(4)) AS prediction
SELECT throwIf(length(prediction) != 4 OR arrayExists(p -> NOT isFinite(p.expected)
    OR isNull(p.lower_bound) OR isNull(p.upper_bound) OR p.lower_bound > p.expected OR p.expected > p.upper_bound, prediction), 'invalid forecast') AS test_1_forecast;

WITH aiForecast(arrayMap(x -> 10.0 + sin(x / 5.0), range(64)), toUInt32(4)) AS prediction
SELECT throwIf(arrayExists(p -> length(p.quantiles) NOT IN (9, 21, 103)
    OR aiForecastQuantile(p, 0.5) != p.expected
    OR aiForecastQuantile(p, 0.8) < p.expected
    OR aiForecastInterval(p, 0.8).lower_bound != p.lower_bound
    OR aiForecastInterval(p, 0.8).upper_bound != p.upper_bound
    OR aiForecastInterval(p, 0.6).lower_bound != aiForecastQuantile(p, 0.2), prediction), 'invalid quantile selection') AS test_2_quantiles;

WITH aiForecastMultivariate(
    [arrayMap(x -> 10.0 + sin(x / 5.0), range(64)), arrayMap(x -> 20.0 + 2 * sin(x / 5.0), range(64))],
    toUInt32(4),
    [arrayMap(x -> toFloat64(x % 7), range(64))],
    [arrayMap(x -> toFloat64(x % 7 < 2), range(68))]
) AS prediction
SELECT throwIf(length(prediction) != 2 OR arrayExists(c -> length(c) != 4, prediction), 'invalid multivariate forecast') AS test_3_multivariate;

WITH aiDetectAnomalies(
    arrayMap(x -> if(x = 60, 100.0, 10.0 + sin(x / 5.0)), range(64)),
    '{"score_last_n":4,"horizon":4}'
) AS prediction
SELECT throwIf(length(prediction) != 64 OR arrayCount(p -> isNotNull(p.expected), prediction) != 4 OR prediction[61].is_anomaly != 1, 'invalid trailing anomaly result') AS test_4_trailing_anomaly;

WITH aiDetectAnomalies(arrayMap(x -> 10.0 + sin(x / 5.0), range(64)), '{"horizon":16}') AS prediction
SELECT throwIf(length(prediction) != 64 OR arrayCount(p -> isNotNull(p.expected), prediction) != 32, 'invalid historical anomaly result') AS test_5_historical_anomaly;

WITH aiDetectAnomalies(
    arrayMap(x -> if(x = 60, 100.0, 10.0 + sin(x / 5.0)), range(64)),
    toJSONString(CAST(
        (4, 4, 3,
         [arrayMap(x -> toFloat64(x % 7), range(64))],
         [arrayMap(x -> toFloat64(x % 7 < 2), range(64))]),
        'Tuple(score_last_n UInt32, horizon UInt32, threshold Float64, past_covariates Array(Array(Float64)), future_covariates Array(Array(Float64)))'
    ))
) AS prediction
SELECT throwIf(length(prediction) != 64
    OR arrayCount(p -> isNotNull(p.expected), prediction) != 4
    OR prediction[61].is_anomaly != 1, 'invalid anomaly result with covariates') AS test_6_covariate_anomaly;`,
};

type WorkerPayload = WorkerRequest extends infer U ? (U extends WorkerRequest ? Omit<U, "id"> : never) : never;

class WorkerInferenceClient implements InferenceBridge {
  private worker: Worker;
  private nextId = 1;
  private pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void }>();

  constructor(onProgress: (stage: string, loaded?: number, total?: number) => void) {
    this.worker = new Worker(new URL("./inferenceWorker.ts", import.meta.url), { type: "module" });
    this.worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const msg = event.data;
      if ("type" in msg && msg.type === "progress") {
        onProgress(msg.stage, msg.loaded, msg.total);
        return;
      }
      if ("id" in msg) {
        const entry = this.pending.get(msg.id);
        if (!entry) return;
        this.pending.delete(msg.id);
        if (msg.ok) entry.resolve(msg.result);
        else entry.reject(new Error(msg.error));
      }
    };
    this.worker.onerror = (err) => {
      for (const [, p] of this.pending) p.reject(new Error(err.message || "Worker error"));
      this.pending.clear();
    };
  }

  private call<T>(payload: WorkerPayload): Promise<T> {
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as (v: unknown) => void, reject });
      this.worker.postMessage({ id, ...payload });
    });
  }

  init(modelBaseUrl: string, ortBaseUrl: string) {
    return this.call<{ backend: string; modelId: string; quantiles: number; modelBytes: number }>({
      type: "init",
      modelBaseUrl,
      ortBaseUrl,
    });
  }

  forecast(values: number[], horizon: number) {
    return this.call<ForecastPoint[]>({ type: "forecast", values, horizon });
  }

  forecastMultivariate(
    targets: number[][],
    horizon: number,
    pastCovariates: number[][],
    futureCovariates: number[][],
  ) {
    return this.call<ForecastPoint[][]>({
      type: "forecastMultivariate",
      targets,
      horizon,
      pastCovariates,
      futureCovariates,
    });
  }

  detectAnomalies(values: number[], optionsJson: string) {
    return this.call<AnomalyPoint[]>({ type: "detectAnomalies", values, optionsJson });
  }
}

const badgeChdb = document.getElementById("badge-chdb")!;
const badgeModel = document.getElementById("badge-model")!;
const sqlInput = document.getElementById("sql-input") as HTMLTextAreaElement;
const runBtn = document.getElementById("run-btn") as HTMLButtonElement;
const outputEl = document.getElementById("output")!;
const statsEl = document.getElementById("stats")!;
const chartCard = document.getElementById("chart-card")!;
const chartContainer = document.getElementById("chart-container")!;
const chartTitle = document.getElementById("chart-title")!;
const chartLegend = document.getElementById("chart-legend")!;

sqlInput.value = PRESETS.forecast;

let runner: ChdbTimeseriesRunner | null = null;

async function boot() {
  const origin = window.location.origin;

  const chdbPromise = (async () => {
    const bundle = selectBundle({ baseUrl: `${origin}/chdb` });
    if (!bundle.supported) {
      throw new Error(`Browser unsupported for chdb-wasm: ${bundle.reasons.join("; ")}`);
    }
    const db = await AsyncChdb.create({
      moduleUrl: bundle.moduleUrl,
      wasmUrl: bundle.wasmUrl,
      workerUrl: `${origin}/chdb/worker.js`,
      onProgress(loaded, total) {
        const mb = (loaded / (1 << 20)).toFixed(1);
        const tot = total ? ` / ${(total / (1 << 20)).toFixed(1)} MB` : "";
        badgeChdb.textContent = `chDB-WASM: ${mb}${tot}`;
      },
    });
    const conn = await db.connect();
    const version = (await conn.query("SELECT version()", "TabSeparated")).text().trim();
    badgeChdb.textContent = `chDB-WASM v${version} (${bundle.variant})`;
    badgeChdb.className = "badge ready";
    return { db, conn };
  })().catch((err) => {
    badgeChdb.textContent = `chDB-WASM error`;
    badgeChdb.className = "badge error";
    throw err;
  });

  const modelClient = new WorkerInferenceClient((stage, loaded, total) => {
    if (loaded && total) {
      const pct = Math.round((loaded / total) * 100);
      badgeModel.textContent = `Chronos-3: ${pct}% (${(loaded / (1 << 20)).toFixed(1)} MB)`;
    } else {
      badgeModel.textContent = `Chronos-3: ${stage}`;
    }
  });

  const modelPromise = modelClient
    .init(`${origin}/models/chronos-3-tiny`, `${origin}/ort/`)
    .then((info) => {
      const mb = (info.modelBytes / (1 << 20)).toFixed(1);
      badgeModel.textContent = `Chronos-3-tiny (${mb} MB · ${info.backend.toUpperCase()})`;
      badgeModel.className = "badge ready";
      return info;
    })
    .catch((err) => {
      badgeModel.textContent = `Chronos-3 error`;
      badgeModel.className = "badge error";
      throw err;
    });

  try {
    const [{ db, conn }] = await Promise.all([chdbPromise, modelPromise]);
    runner = new ChdbTimeseriesRunner(db, conn, modelClient);
    await runner.ensureHelpers();
    runBtn.disabled = false;
    statsEl.textContent = "Ready — click Run SQL or press ⌘/Ctrl+Enter";
    outputEl.textContent = "Engines ready! Running initial forecast…";
    await runCurrentSql();
  } catch (err) {
    outputEl.className = "output error";
    outputEl.textContent = `Startup failed:\n${err instanceof Error ? err.stack || err.message : String(err)}`;
    statsEl.textContent = "Failed";
  }
}

async function runCurrentSql() {
  if (!runner) return;
  const sql = sqlInput.value.trim();
  if (!sql) return;

  runBtn.disabled = true;
  outputEl.className = "output";
  statsEl.textContent = "Running SQL + Chronos-3 inference…";
  const t0 = performance.now();

  try {
    const results = await runner.executeScript(sql, "PrettyCompact");
    const totalMs = performance.now() - t0;
    const totalInfMs = results.reduce((a, r) => a + r.inferenceMs, 0);
    const totalCalls = results.reduce((a, r) => a + r.modelCalls, 0);
    const nonEmpty = results.filter((r) => r.text.trim().length > 0);

    const stripAnsi = (s: string) => s.replace(/\x1b\[[0-9;]*m/g, "");
    outputEl.textContent =
      nonEmpty.length > 0
        ? nonEmpty.map((r) => stripAnsi(r.text).trimEnd()).join("\n\n")
        : "(Query completed with no output rows)";
    statsEl.textContent = `${results.length} stmt(s) · ${totalCalls} model call(s) · inference ${totalInfMs.toFixed(0)} ms · total ${totalMs.toFixed(0)} ms`;

    const lastChart = [...results].reverse().find((r) => r.chart)?.chart;
    if (lastChart) {
      chartCard.classList.remove("hidden");
      chartContainer.innerHTML = renderChartSvg(lastChart);
      if (lastChart.kind === "anomalies") {
        const flagged = lastChart.anomalies?.filter((a) => a.is_anomaly === 1).length ?? 0;
        chartTitle.textContent = `Anomaly Detection (${flagged} spike${flagged === 1 ? "" : "s"} flagged)`;
        chartLegend.textContent = "White = observed · Blue dashed = expected · Band = q10–q90 · Red = anomaly";
      } else {
        const h = lastChart.forecast?.[0]?.length ?? 0;
        chartTitle.textContent =
          lastChart.kind === "multivariate"
            ? `Multivariate Forecast (${lastChart.history.length} targets, horizon ${h})`
            : `Zero-Shot Forecast (horizon ${h})`;
        chartLegend.textContent = "Blue/Purple = history · Gold/Green = median · Shaded = q10–q90";
      }
    } else {
      chartCard.classList.add("hidden");
    }
  } catch (err) {
    outputEl.className = "output error";
    outputEl.textContent = err instanceof Error ? err.message : String(err);
    statsEl.textContent = "Error";
  } finally {
    runBtn.disabled = false;
  }
}

runBtn.addEventListener("click", () => void runCurrentSql());
sqlInput.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
    e.preventDefault();
    void runCurrentSql();
  }
});

document.querySelectorAll<HTMLButtonElement>(".presets button").forEach((btn) => {
  btn.addEventListener("click", () => {
    const key = btn.dataset.preset!;
    if (PRESETS[key]) {
      sqlInput.value = PRESETS[key];
      if (runner) void runCurrentSql();
    }
  });
});

void boot();
