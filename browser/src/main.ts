import "./style.css";
import { AsyncChdb, type AsyncChdbConnection, selectBundle } from "chdb-wasm";
import { CACHE_PREFIX, clearAllAssetCaches, getAssetCacheStats, isCacheApiAvailable } from "./assetCache";
import { renderChartSvg } from "./chart";
import type { AnomalyPoint, ForecastPoint } from "./engine";
import type { WorkerRequest, WorkerResponse } from "./inferenceWorker";
import { mountSpreadsheet, tryParseJsonCompact } from "./spreadsheet";
import { ChdbTimeseriesRunner, type InferenceBridge } from "./sqlOrchestrator";
import { GuidedStudio } from "./studio";

const SEED_METRICS_SQL = `
CREATE TABLE IF NOT EXISTS metrics (
    series String,
    ts UInt32,
    value Float64
) ENGINE = Memory;
`;

const SEED_INSERT_SQL = `
INSERT INTO metrics
SELECT 'cpu_load', number, round(40.0 + 12.0 * sin(number / 6.0) + 0.1 * number, 4) FROM numbers(64)
UNION ALL
SELECT 'mem_gb', number, round(16.0 + 2.0 * cos(number / 8.0) + 0.05 * number, 4) FROM numbers(64);
`;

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
SELECT 'cpu_load', number, round(40.0 + 12.0 * sin(number / 6.0) + 0.1 * number, 4) FROM numbers(64)
UNION ALL
SELECT 'mem_gb', number, round(16.0 + 2.0 * cos(number / 8.0) + 0.05 * number, 4) FROM numbers(64);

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

  data: `-- Query stored ClickHouse tables directly (results render as a spreadsheet below)
SELECT
    series,
    ts,
    value,
    round(avg(value) OVER (PARTITION BY series ORDER BY ts ROWS BETWEEN 4 PRECEDING AND CURRENT ROW), 3) AS moving_avg_5
FROM metrics
ORDER BY series, ts
LIMIT 200;`,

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

  init(modelBaseUrl: string, ortBaseUrl: string, useGzipOrt: boolean) {
    return this.call<{ backend: string; modelId: string; quantiles: number; modelBytes: number; fromCache: boolean }>({
      type: "init",
      modelBaseUrl,
      ortBaseUrl,
      useGzipOrt,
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
const clearCacheBtn = document.getElementById("clear-cache-btn") as HTMLButtonElement;
const sqlInput = document.getElementById("sql-input") as HTMLTextAreaElement;
const runBtn = document.getElementById("run-btn") as HTMLButtonElement;
const outputEl = document.getElementById("output")!;
const outputTitle = document.getElementById("output-title")!;
const spreadsheetContainer = document.getElementById("spreadsheet-container")!;
const statsEl = document.getElementById("stats")!;
const chartCard = document.getElementById("chart-card")!;
const chartContainer = document.getElementById("chart-container")!;
const chartTitle = document.getElementById("chart-title")!;
const chartLegend = document.getElementById("chart-legend")!;
const dataBar = document.getElementById("data-bar")!;
const tableChips = document.getElementById("table-chips")!;
const showTablesBtn = document.getElementById("show-tables-btn") as HTMLButtonElement;
const fileUpload = document.getElementById("file-upload") as HTMLInputElement;
const viewSql = document.getElementById("view-sql")!;
const viewStudio = document.getElementById("view-studio")!;
const navSql = document.getElementById("nav-sql") as HTMLAnchorElement;
const navStudio = document.getElementById("nav-studio") as HTMLAnchorElement;

const BASE_URL = import.meta.env.BASE_URL.endsWith("/")
  ? import.meta.env.BASE_URL
  : `${import.meta.env.BASE_URL}/`;
const STUDIO_PATH = `${BASE_URL}studio`;

navSql.href = BASE_URL;
navStudio.href = STUDIO_PATH;

function isStudioPathname(pathname: string): boolean {
  return pathname === STUDIO_PATH || pathname.startsWith(`${STUDIO_PATH}/`);
}

let activeTab = "forecast";
let activeRoute: "sql" | "studio" = isStudioPathname(window.location.pathname) ? "studio" : "sql";
sqlInput.value = PRESETS.forecast;

let chdbInstance: AsyncChdb | null = null;
let chdbConn: AsyncChdbConnection | null = null;
let inferenceClient: InferenceBridge | null = null;
let runner: ChdbTimeseriesRunner | null = null;
let sqlBootedRun = false;

function syncRoute(pushPath?: string) {
  if (pushPath && window.location.pathname !== pushPath) {
    window.history.pushState({}, "", pushPath);
  }
  activeRoute = isStudioPathname(window.location.pathname) ? "studio" : "sql";
  const isStudio = activeRoute === "studio";
  viewSql.classList.toggle("hidden", isStudio);
  viewStudio.classList.toggle("hidden", !isStudio);
  navSql.classList.toggle("active", !isStudio);
  navStudio.classList.toggle("active", isStudio);
  if (!isStudio && runner && !sqlBootedRun) {
    sqlBootedRun = true;
    void runCurrentSql();
  }
}

navSql.addEventListener("click", (e) => {
  e.preventDefault();
  syncRoute(BASE_URL);
});
navStudio.addEventListener("click", (e) => {
  e.preventDefault();
  syncRoute(STUDIO_PATH);
});
window.addEventListener("popstate", () => syncRoute());

const studio = new GuidedStudio(viewStudio, {
  getRuntime: () =>
    chdbInstance && chdbConn && inferenceClient
      ? { db: chdbInstance, conn: chdbConn, inference: inferenceClient }
      : null,
  onOpenInSql: (sql: string) => {
    setActiveTab("forecast");
    sqlInput.value = sql;
    sqlBootedRun = true;
    syncRoute(BASE_URL);
    if (runner) void runCurrentSql();
  },
  onTablesChanged: () => {
    void refreshStoredTables();
  },
});

syncRoute();

async function ensureSampleData() {
  if (!chdbConn) return;
  await chdbConn.query(SEED_METRICS_SQL, "TabSeparated");
  const countText = (await chdbConn.query("SELECT count() FROM metrics", "TabSeparated")).text().trim();
  if (Number(countText) === 0) {
    await chdbConn.query(SEED_INSERT_SQL, "TabSeparated");
  }
}

async function refreshStoredTables() {
  if (!chdbConn) return;
  try {
    const res = await chdbConn.query(
      "SELECT name, engine, total_rows FROM system.tables WHERE database = currentDatabase() ORDER BY name",
      "JSONCompact",
    );
    const parsed = tryParseJsonCompact(res.text());
    tableChips.innerHTML = "";
    if (!parsed || parsed.data.length === 0) {
      const empty = document.createElement("span");
      empty.className = "muted";
      empty.textContent = "(no tables yet — run CREATE TABLE or load a CSV/Parquet file)";
      tableChips.append(empty);
      return;
    }
    for (const row of parsed.data) {
      const name = String(row[0]);
      const rowsCount = row[2];
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "table-chip";
      chip.innerHTML = `${name}${rowsCount !== null && rowsCount !== undefined ? `<span class="chip-count">(${rowsCount})</span>` : ""}`;
      chip.title = `Query table ${name} (${row[1]})`;
      chip.addEventListener("click", () => {
        sqlInput.value = `SELECT * FROM \`${name.replace(/`/g, "``")}\` LIMIT 200;`;
        void runCurrentSql();
      });
      tableChips.append(chip);
    }
  } catch {
    // Ignore metadata refresh errors
  }
}

function setActiveTab(key: string) {
  activeTab = key;
  document.querySelectorAll<HTMLButtonElement>(".presets button").forEach((b) => {
    b.classList.toggle("active", b.dataset.preset === key);
  });
  const isDataTab = key === "data";
  dataBar.classList.toggle("hidden", !isDataTab);
  outputTitle.textContent = isDataTab ? "Spreadsheet Output" : "Query Output";
  if (isDataTab) {
    void refreshStoredTables();
  }
}

async function refreshCacheButton() {
  const stats = await getAssetCacheStats();
  if (stats.entries > 0 && stats.bytes > 0) {
    const mb = (stats.bytes / (1 << 20)).toFixed(1);
    clearCacheBtn.textContent = `Cached ${mb} MB · Clear`;
    clearCacheBtn.classList.remove("hidden");
  } else {
    clearCacheBtn.classList.add("hidden");
  }
}

clearCacheBtn.addEventListener("click", async () => {
  clearCacheBtn.disabled = true;
  clearCacheBtn.textContent = "Clearing…";
  await clearAllAssetCaches();
  clearCacheBtn.disabled = false;
  clearCacheBtn.textContent = "Cache cleared";
  setTimeout(() => void refreshCacheButton(), 1200);
});

async function boot() {
  const origin = window.location.origin;
  const rootUrl = `${origin}${BASE_URL}`.replace(/\/+$/, "");
  const chdbBaseUrl = (import.meta.env.VITE_CHDB_BASE_URL || `${rootUrl}/chdb`).replace(/\/+$/, "");
  const modelBaseUrl = (import.meta.env.VITE_MODEL_BASE_URL || `${rootUrl}/models/chronos-3-tiny`).replace(/\/+$/, "");
  const ortBaseUrl = (import.meta.env.VITE_ORT_BASE_URL || `${rootUrl}/ort`).replace(/\/+$/, "") + "/";
  const threadsPref = import.meta.env.VITE_CHDB_THREADS || "auto";
  const useGzipWasm = import.meta.env.PROD && import.meta.env.VITE_CHDB_GZIP !== "false";

  const chdbPromise = (async () => {
    const bundle = selectBundle({ baseUrl: chdbBaseUrl, threads: threadsPref });
    if (!bundle.supported) {
      throw new Error(`Browser unsupported for chdb-wasm: ${bundle.reasons.join("; ")}`);
    }
    const wasmUrl = bundle.wasmUrl && useGzipWasm ? `${bundle.wasmUrl}.gz` : bundle.wasmUrl;
    let chdbWasCached = false;
    if (wasmUrl && isCacheApiAvailable()) {
      try {
        const cache = await caches.open(`${CACHE_PREFIX}chdb-${__CHDB_VERSION__}`);
        chdbWasCached = !!(await cache.match(wasmUrl));
      } catch {
        // ignore
      }
    }
    const db = await AsyncChdb.create({
      moduleUrl: bundle.moduleUrl,
      wasmUrl,
      workerUrl: `${chdbBaseUrl}/worker.js`,
      onProgress(loaded, total) {
        const mb = (loaded / (1 << 20)).toFixed(1);
        const tot = total ? ` / ${(total / (1 << 20)).toFixed(1)} MB` : "";
        badgeChdb.textContent = chdbWasCached ? `chDB-WASM: cached (${mb} MB)…` : `chDB-WASM: ${mb}${tot}`;
      },
    });
    const conn = await db.connect();
    const version = (await conn.query("SELECT version()", "TabSeparated")).text().trim();
    badgeChdb.textContent = `chDB-WASM v${version} (${bundle.variant}${chdbWasCached ? " · cached" : ""})`;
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
    .init(modelBaseUrl, ortBaseUrl, useGzipWasm)
    .then((info) => {
      const mb = (info.modelBytes / (1 << 20)).toFixed(1);
      badgeModel.textContent = `Chronos-3-tiny (${mb} MB · ${info.backend.toUpperCase()}${info.fromCache ? " · cached" : ""})`;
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
    void refreshCacheButton();
    chdbInstance = db;
    chdbConn = conn;
    inferenceClient = modelClient;
    runner = new ChdbTimeseriesRunner(db, conn, modelClient);
    await runner.ensureHelpers();
    await ensureSampleData();
    await refreshStoredTables();
    runBtn.disabled = false;
    statsEl.textContent = "Ready — click Run SQL or press ⌘/Ctrl+Enter";
    studio.onRuntimeReady();
    if (activeRoute === "sql") {
      sqlBootedRun = true;
      outputEl.textContent = "Engines ready! Running initial forecast…";
      await runCurrentSql();
    } else {
      outputEl.textContent = "Engines ready! Click Run SQL to execute.";
    }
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

  const useSpreadsheet = activeTab === "data";
  const defaultFormat = useSpreadsheet ? "JSONCompact" : "PrettyCompact";

  runBtn.disabled = true;
  outputEl.className = "output";
  statsEl.textContent = useSpreadsheet ? "Running SQL…" : "Running SQL + Chronos-3 inference…";
  const t0 = performance.now();

  try {
    const results = await runner.executeScript(sql, defaultFormat);
    const totalMs = performance.now() - t0;
    const totalInfMs = results.reduce((a, r) => a + r.inferenceMs, 0);
    const totalCalls = results.reduce((a, r) => a + r.modelCalls, 0);
    const nonEmpty = results.filter((r) => r.text.trim().length > 0);

    // Check if the last non-empty statement returned JSONCompact for spreadsheet view
    const lastNonEmpty = nonEmpty[nonEmpty.length - 1];
    const sheetData = useSpreadsheet && lastNonEmpty ? tryParseJsonCompact(lastNonEmpty.text) : null;

    if (sheetData) {
      spreadsheetContainer.classList.remove("hidden");
      outputEl.classList.add("hidden");
      mountSpreadsheet(spreadsheetContainer, sheetData);
    } else {
      spreadsheetContainer.classList.add("hidden");
      outputEl.classList.remove("hidden");
      const stripAnsi = (s: string) => s.replace(/\x1b\[[0-9;]*m/g, "");
      outputEl.textContent =
        nonEmpty.length > 0
          ? nonEmpty.map((r) => stripAnsi(r.text).trimEnd()).join("\n\n")
          : "(Query completed with no output rows)";
    }

    const parts = [`${results.length} stmt(s)`];
    if (totalCalls > 0) parts.push(`${totalCalls} model call(s)`, `inference ${totalInfMs.toFixed(0)} ms`);
    parts.push(`total ${totalMs.toFixed(0)} ms`);
    statsEl.textContent = parts.join(" · ");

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

    if (activeTab === "data" || /\b(CREATE|DROP|INSERT|ALTER|TRUNCATE)\b/i.test(sql)) {
      await refreshStoredTables();
    }
  } catch (err) {
    spreadsheetContainer.classList.add("hidden");
    outputEl.classList.remove("hidden");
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
      setActiveTab(key);
      sqlInput.value = PRESETS[key];
      if (runner) void runCurrentSql();
    }
  });
});

showTablesBtn.addEventListener("click", () => {
  sqlInput.value =
    "SELECT name, engine, total_rows, total_bytes FROM system.tables WHERE database = currentDatabase() ORDER BY name;";
  if (runner) void runCurrentSql();
});

fileUpload.addEventListener("change", async () => {
  const file = fileUpload.files?.[0];
  if (!file || !chdbInstance) return;
  try {
    await chdbInstance.registerFile(file.name, file);
    const ext = file.name.split(".").pop()?.toLowerCase() ?? "";
    const fmt =
      ext === "parquet"
        ? "Parquet"
        : ext === "tsv"
          ? "TabSeparatedWithNames"
          : ext === "json" || ext === "jsonl" || ext === "ndjson"
            ? "JSONEachRow"
            : "CSVWithNames";
    const safeFile = file.name.replace(/'/g, "''");
    const tableName = file.name
      .replace(/\.[^.]+$/, "")
      .replace(/[^A-Za-z0-9_]/g, "_")
      .replace(/^(\d)/, "_$1") || "imported_data";
    sqlInput.value = `-- Loaded ${file.name} (${(file.size / 1024).toFixed(1)} KiB) into ClickHouse
CREATE OR REPLACE TABLE \`${tableName}\` ENGINE = Memory AS
SELECT * FROM file('${safeFile}', '${fmt}');

SELECT * FROM \`${tableName}\` LIMIT 200;`;
    if (runner) await runCurrentSql();
  } catch (err) {
    spreadsheetContainer.classList.add("hidden");
    outputEl.classList.remove("hidden");
    outputEl.className = "output error";
    outputEl.textContent = err instanceof Error ? err.message : String(err);
  } finally {
    fileUpload.value = "";
  }
});

void boot();
