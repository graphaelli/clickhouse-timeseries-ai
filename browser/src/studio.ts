/**
 * Guided No-SQL Time-Series Studio (/studio).
 *
 * Walks users step-by-step from CSV upload (or sample datasets) -> column mapping &
 * operation selection -> parameter tuning with data-driven defaults & tooltips ->
 * interactive chart, KPIs, and exportable spreadsheet results.
 * Powered 100% client-side by chdb-wasm + Chronos-3 ONNX (WebGPU/WASM).
 */

import type { AsyncChdb, AsyncChdbConnection } from "chdb-wasm";
import { renderChartSvg } from "./chart";
import type { AnomalyPoint, ForecastPoint } from "./engine";
import { SAMPLE_DATASETS, type SampleDataset } from "./sampleDatasets";
import { mountSpreadsheet, tryParseJsonCompact, type JsonCompactResult } from "./spreadsheet";
import type { InferenceBridge } from "./sqlOrchestrator";

export interface StudioDeps {
  getRuntime: () => { db: AsyncChdb; conn: AsyncChdbConnection; inference: InferenceBridge } | null;
  onOpenInSql: (sql: string) => void;
  onTablesChanged: () => void;
}

type Operation = "forecast" | "anomalies";
type MissingStrategy = "ffill" | "zero" | "drop";

interface ColumnInfo {
  name: string;
  type: string;
  isNumeric: boolean;
  isTimeLike: boolean;
  isStringLike: boolean;
}

interface DatasetState {
  sourceLabel: string;
  tableName: string;
  totalRows: number;
  columns: ColumnInfo[];
  preview: JsonCompactResult;
}

interface SeriesAnalysis {
  historyLabels: string[];
  futureLabels: string[];
  historyTargets: number[][];
  pastCovariates: number[][];
  futureCovariates: number[][]; // length = historyLen + availableFutureRows (forecast) or historyLen (anomalies)
  availableFutureRows: number;
  droppedRows: number;
  filledCells: number;
}

interface StudioState {
  dataset: DatasetState | null;
  operation: Operation;
  timeCol: string; // "" means row order
  groupCol: string; // "" means single series
  groupValues: string[];
  selectedGroup: string;
  targetCols: string[];
  pastCovCols: string[];
  futureCovCols: string[];
  missingStrategy: MissingStrategy;

  // Forecast params
  horizon: number;
  coverage: number; // 0.5, 0.8, 0.9, 0.98, 0.99

  // Anomaly params
  threshold: number;
  warmup: number;
  windowHorizon: number;
  scoreLastN: number; // 0 = all after warmup

  // Analysis metadata (for live validation & defaults)
  historyLen: number;
  availableFutureRows: number;
  detectedFutureCovCandidates: string[];
  busy: boolean;
  error: string | null;
  lastGeneratedSql: string | null;
}

const encoder = new TextEncoder();

function isNumericChType(t: string): boolean {
  const base = t.replace(/^Nullable\((.*)\)$/, "$1").replace(/^LowCardinality\((.*)\)$/, "$1");
  return /^(U?Int(8|16|32|64|128|256)|Float(32|64)|Decimal|Bool)/.test(base);
}

function isTimeChType(name: string, t: string): boolean {
  const base = t.replace(/^Nullable\((.*)\)$/, "$1").replace(/^LowCardinality\((.*)\)$/, "$1");
  if (/^(Date|Date32|DateTime|DateTime64)/.test(base)) return true;
  return /^(date|time|timestamp|ts|dt|day|hour|month|week|period|step)$/i.test(name);
}

function isStringChType(t: string): boolean {
  const base = t.replace(/^Nullable\((.*)\)$/, "$1").replace(/^LowCardinality\((.*)\)$/, "$1");
  return base === "String" || base.startsWith("FixedString");
}

function escIdent(name: string): string {
  return "`" + name.replace(/`/g, "``") + "`";
}

function escStr(val: string): string {
  return "'" + val.replace(/\\/g, "\\\\").replace(/'/g, "''") + "'";
}

function escapeHtml(s: string): string {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function tooltipHtml(text: string): string {
  return `<span class="tip" tabindex="0" aria-label="${escapeHtml(text)}">?<span class="tip-pop" role="tooltip">${escapeHtml(text)}</span></span>`;
}

function inferFutureLabels(historyLabels: string[], count: number): string[] {
  if (count <= 0) return [];
  if (historyLabels.length >= 2) {
    const a = Date.parse(historyLabels[historyLabels.length - 2].replace(" ", "T") + (historyLabels[historyLabels.length - 2].includes("Z") ? "" : "Z"));
    const b = Date.parse(historyLabels[historyLabels.length - 1].replace(" ", "T") + (historyLabels[historyLabels.length - 1].includes("Z") ? "" : "Z"));
    if (Number.isFinite(a) && Number.isFinite(b) && b > a) {
      const stepMs = b - a;
      const hasTime = historyLabels[historyLabels.length - 1].includes(":");
      const out: string[] = [];
      for (let i = 1; i <= count; i++) {
        const d = new Date(b + stepMs * i);
        const yyyy = d.getUTCFullYear();
        const mm = String(d.getUTCMonth() + 1).padStart(2, "0");
        const dd = String(d.getUTCDate()).padStart(2, "0");
        if (hasTime) {
          const hh = String(d.getUTCHours()).padStart(2, "0");
          const min = String(d.getUTCMinutes()).padStart(2, "0");
          out.push(`${yyyy}-${mm}-${dd} ${hh}:${min}`);
        } else {
          out.push(`${yyyy}-${mm}-${dd}`);
        }
      }
      return out;
    }
  }
  return Array.from({ length: count }, (_, i) => `+${i + 1}`);
}

function selectQuantile(point: ForecastPoint, level: number): number {
  const found = point.quantiles.find((q) => Math.abs(q.level - level) < 1e-6);
  return found ? found.value : point.expected;
}

function computeRecommendedForecastParams(historyLen: number, availableFutureRows: number, hasFutureCovs: boolean) {
  let horizon: number;
  if (hasFutureCovs && availableFutureRows > 0) {
    horizon = Math.max(1, Math.min(256, availableFutureRows));
  } else {
    horizon = Math.max(4, Math.min(24, Math.round(historyLen * 0.2)));
    if (historyLen < 20) horizon = Math.max(2, Math.min(8, Math.floor(historyLen / 2)));
  }
  return { horizon, coverage: 0.8 };
}

function computeRecommendedAnomalyParams(historyLen: number) {
  const maxWarmup = Math.max(8, historyLen - 1);
  const warmup = Math.max(8, Math.min(maxWarmup, Math.min(48, Math.round(historyLen * 0.25))));
  const scoreLastN = historyLen > 240 ? Math.min(96, historyLen - warmup) : 0;
  const scoredLen = scoreLastN > 0 ? scoreLastN : Math.max(1, historyLen - warmup);
  const windowHorizon = Math.max(4, Math.min(24, Math.round(scoredLen / 6)));
  return {
    threshold: 1.0,
    warmup,
    windowHorizon,
    scoreLastN,
  };
}

export class GuidedStudio {
  private container: HTMLElement;
  private deps: StudioDeps;
  private fileCounter = 0;
  private state: StudioState = {
    dataset: null,
    operation: "forecast",
    timeCol: "",
    groupCol: "",
    groupValues: [],
    selectedGroup: "",
    targetCols: [],
    pastCovCols: [],
    futureCovCols: [],
    missingStrategy: "ffill",
    horizon: 14,
    coverage: 0.8,
    threshold: 1.0,
    warmup: 32,
    windowHorizon: 16,
    scoreLastN: 0,
    historyLen: 0,
    availableFutureRows: 0,
    detectedFutureCovCandidates: [],
    busy: false,
    error: null,
    lastGeneratedSql: null,
  };

  private lastResult: {
    operation: Operation;
    inferenceMs: number;
    modelCalls: number;
    analysis: SeriesAnalysis;
    forecast?: ForecastPoint[][];
    anomalies?: AnomalyPoint[];
    targetNames: string[];
    coverage: number;
    threshold: number;
  } | null = null;

  constructor(container: HTMLElement, deps: StudioDeps) {
    this.container = container;
    this.deps = deps;
    this.render();
  }

  onRuntimeReady(): void {
    this.render();
  }

  private async ingestCsv(name: string, csvText: string, recommendedOp?: Operation) {
    const rt = this.deps.getRuntime();
    if (!rt) {
      this.state.error = "Still loading chDB-WASM and Chronos-3… please wait a moment.";
      this.render();
      return;
    }

    this.state.busy = true;
    this.state.error = null;
    this.lastResult = null;
    this.render();

    try {
      const cleanBase =
        name
          .replace(/\.[^.]+$/, "")
          .replace(/[^A-Za-z0-9_]/g, "_")
          .replace(/^(\d)/, "_$1")
          .toLowerCase() || "uploaded_data";
      const tableName = `studio_${cleanBase}`;
      const vfsPath = `/__studio_${this.fileCounter++}_${cleanBase}.csv`;
      const isTsv = name.toLowerCase().endsWith(".tsv");
      const chFmt = isTsv ? "TabSeparatedWithNames" : "CSVWithNames";

      await rt.db.putFile(vfsPath, encoder.encode(csvText));
      await rt.conn.query(
        `CREATE OR REPLACE TABLE ${escIdent(tableName)} ENGINE = Memory AS SELECT * FROM file(${escStr(vfsPath)}, ${escStr(chFmt)})`,
        "TabSeparated",
      );

      // Inspect schema, row count, and preview rows via chdb-wasm
      const descRes = await rt.conn.query(`DESCRIBE TABLE ${escIdent(tableName)}`, "JSONCompact");
      const descJson = tryParseJsonCompact(descRes.text());
      if (!descJson || descJson.data.length === 0) {
        throw new Error("Could not read columns from the CSV file. Ensure the first row contains column headers.");
      }

      const columns: ColumnInfo[] = descJson.data.map((row) => {
        const colName = String(row[0]);
        const colType = String(row[1]);
        return {
          name: colName,
          type: colType,
          isNumeric: isNumericChType(colType),
          isTimeLike: isTimeChType(colName, colType),
          isStringLike: isStringChType(colType),
        };
      });

      const countRes = await rt.conn.query(`SELECT count() FROM ${escIdent(tableName)}`, "TabSeparated");
      const totalRows = Number(countRes.text().trim()) || 0;

      const prevRes = await rt.conn.query(`SELECT * FROM ${escIdent(tableName)} LIMIT 8`, "JSONCompact");
      const preview = tryParseJsonCompact(prevRes.text()) ?? { meta: [], data: [] };

      this.state.dataset = {
        sourceLabel: name,
        tableName,
        totalRows,
        columns,
        preview,
      };
      this.deps.onTablesChanged();

      // Auto-detect column roles
      const timeCandidate = columns.find((c) => c.isTimeLike);
      this.state.timeCol = timeCandidate ? timeCandidate.name : "";

      // Detect low-cardinality group/series column (2..50 distinct values)
      this.state.groupCol = "";
      this.state.groupValues = [];
      this.state.selectedGroup = "";
      for (const col of columns) {
        if (col.name === this.state.timeCol || !col.isStringLike) continue;
        const distRes = await rt.conn.query(
          `SELECT DISTINCT toString(${escIdent(col.name)}) AS v FROM ${escIdent(tableName)} WHERE ${escIdent(col.name)} IS NOT NULL ORDER BY v LIMIT 51`,
          "JSONCompact",
        );
        const dist = tryParseJsonCompact(distRes.text());
        const vals = (dist?.data ?? []).map((r) => String(r[0]));
        if (vals.length >= 2 && vals.length <= 50) {
          this.state.groupCol = col.name;
          this.state.groupValues = vals;
          this.state.selectedGroup = vals[0];
          break;
        }
      }

      // Auto-select first numeric column as primary target
      const numericCols = columns.filter((c) => c.isNumeric && c.name !== this.state.timeCol);
      if (numericCols.length === 0) {
        throw new Error("No numeric columns detected in this CSV. Chronos-3 needs at least one numeric target column.");
      }

      this.state.operation = recommendedOp ?? "forecast";
      this.state.targetCols = [numericCols[0].name];
      this.state.pastCovCols = [];
      this.state.futureCovCols = [];

      // Probe trailing future rows & auto-assign covariates + recommended defaults
      await this.analyzeSelectionAndApplyDefaults(true);
    } catch (err) {
      this.state.error = err instanceof Error ? err.message : String(err);
    } finally {
      this.state.busy = false;
      this.render();
    }
  }

  private async fetchGroupValues(): Promise<void> {
    const rt = this.deps.getRuntime();
    const ds = this.state.dataset;
    if (!rt || !ds || !this.state.groupCol) {
      this.state.groupValues = [];
      this.state.selectedGroup = "";
      return;
    }
    const res = await rt.conn.query(
      `SELECT DISTINCT toString(${escIdent(this.state.groupCol)}) AS v FROM ${escIdent(ds.tableName)} WHERE ${escIdent(this.state.groupCol)} IS NOT NULL ORDER BY v LIMIT 100`,
      "JSONCompact",
    );
    const parsed = tryParseJsonCompact(res.text());
    this.state.groupValues = (parsed?.data ?? []).map((r) => String(r[0]));
    if (!this.state.groupValues.includes(this.state.selectedGroup)) {
      this.state.selectedGroup = this.state.groupValues[0] ?? "";
    }
  }

  /**
   * Inspect the current table/series selection via chdb-wasm to measure history length,
   * detect trailing known-future covariate rows, and optionally reset parameters to
   * sensible data-driven defaults.
   */
  private async analyzeSelectionAndApplyDefaults(autoAssignCovs: boolean): Promise<void> {
    const rt = this.deps.getRuntime();
    const ds = this.state.dataset;
    if (!rt || !ds || this.state.targetCols.length === 0) {
      this.state.historyLen = 0;
      this.state.availableFutureRows = 0;
      return;
    }

    const numericCols = ds.columns.filter((c) => c.isNumeric && c.name !== this.state.timeCol).map((c) => c.name);
    const whereClause =
      this.state.groupCol && this.state.selectedGroup
        ? `WHERE toString(${escIdent(this.state.groupCol)}) = ${escStr(this.state.selectedGroup)}`
        : "";
    const orderClause = this.state.timeCol ? `ORDER BY ${escIdent(this.state.timeCol)} ASC` : "";

    const selectCols = numericCols.map((c) => `toFloat64OrNull(toString(${escIdent(c)})) AS ${escIdent(c)}`).join(", ");
    const res = await rt.conn.query(
      `SELECT ${selectCols} FROM ${escIdent(ds.tableName)} ${whereClause} ${orderClause}`,
      "JSONCompact",
    );
    const parsed = tryParseJsonCompact(res.text());
    const rows = parsed?.data ?? [];

    const colIdx = new Map<string, number>();
    numericCols.forEach((c, i) => colIdx.set(c, i));

    // Find last row where all selected targets are finite
    let lastTargetRow = -1;
    for (let r = 0; r < rows.length; r++) {
      const ok = this.state.targetCols.every((tc) => {
        const v = rows[r][colIdx.get(tc)!];
        return v !== null && v !== undefined && Number.isFinite(Number(v));
      });
      if (ok) lastTargetRow = r;
    }

    const historyLen = lastTargetRow + 1;
    const futureRowCount = Math.max(0, rows.length - historyLen);

    // Which non-target numeric columns are populated in the trailing future rows?
    const futureCandidates: string[] = [];
    const pastCandidates: string[] = [];
    if (futureRowCount > 0) {
      for (const col of numericCols) {
        if (this.state.targetCols.includes(col)) continue;
        const idx = colIdx.get(col)!;
        let allPresent = true;
        for (let r = historyLen; r < rows.length; r++) {
          const v = rows[r][idx];
          if (v === null || v === undefined || !Number.isFinite(Number(v))) {
            allPresent = false;
            break;
          }
        }
        if (allPresent) futureCandidates.push(col);
        else pastCandidates.push(col);
      }
    } else {
      for (const col of numericCols) {
        if (!this.state.targetCols.includes(col)) pastCandidates.push(col);
      }
    }

    this.state.historyLen = historyLen;
    this.state.availableFutureRows = futureRowCount;
    this.state.detectedFutureCovCandidates = futureCandidates;

    if (autoAssignCovs) {
      // Respect MAX_CHANNELS = 8
      const budget = Math.max(0, 8 - this.state.targetCols.length);
      this.state.futureCovCols = futureCandidates.slice(0, budget);
      const remBudget = Math.max(0, budget - this.state.futureCovCols.length);
      // Include at most 2 past-only covariates automatically if helpful
      this.state.pastCovCols = pastCandidates.slice(0, Math.min(2, remBudget));
    }

    this.applyRecommendedDefaults();
  }

  private applyRecommendedDefaults(): void {
    const fc = computeRecommendedForecastParams(
      this.state.historyLen,
      this.state.availableFutureRows,
      this.state.futureCovCols.length > 0,
    );
    this.state.horizon = fc.horizon;
    this.state.coverage = fc.coverage;

    const an = computeRecommendedAnomalyParams(this.state.historyLen);
    this.state.threshold = an.threshold;
    this.state.warmup = an.warmup;
    this.state.windowHorizon = an.windowHorizon;
    this.state.scoreLastN = an.scoreLastN;
  }

  private async extractSeriesData(): Promise<SeriesAnalysis> {
    const rt = this.deps.getRuntime();
    const ds = this.state.dataset;
    if (!rt || !ds) throw new Error("No dataset loaded.");

    const whereClause =
      this.state.groupCol && this.state.selectedGroup
        ? `WHERE toString(${escIdent(this.state.groupCol)}) = ${escStr(this.state.selectedGroup)}`
        : "";
    const orderClause = this.state.timeCol ? `ORDER BY ${escIdent(this.state.timeCol)} ASC` : "";

    const neededNumeric = Array.from(
      new Set([...this.state.targetCols, ...this.state.pastCovCols, ...this.state.futureCovCols]),
    );
    const labelExpr = this.state.timeCol
      ? `toString(${escIdent(this.state.timeCol)}) AS _label`
      : `toString(rowNumberInAllBlocks()) AS _label`;
    const numExprs = neededNumeric.map((c) => `toFloat64OrNull(toString(${escIdent(c)})) AS ${escIdent(c)}`);

    const res = await rt.conn.query(
      `SELECT ${[labelExpr, ...numExprs].join(", ")} FROM ${escIdent(ds.tableName)} ${whereClause} ${orderClause}`,
      "JSONCompact",
    );
    const parsed = tryParseJsonCompact(res.text());
    const rows = parsed?.data ?? [];

    const colIdx = new Map<string, number>();
    neededNumeric.forEach((c, i) => colIdx.set(c, i + 1)); // +1 for _label

    // Locate end of historical target observations
    let lastTargetRow = -1;
    for (let r = 0; r < rows.length; r++) {
      const ok = this.state.targetCols.every((tc) => {
        const v = rows[r][colIdx.get(tc)!];
        return v !== null && v !== undefined && Number.isFinite(Number(v));
      });
      if (ok) lastTargetRow = r;
    }
    if (lastTargetRow < 7) {
      throw new Error(
        `Chronos-3 requires at least 8 historical target points (found ${Math.max(0, lastTargetRow + 1)}).`,
      );
    }

    const histRows = rows.slice(0, lastTargetRow + 1);
    const futRows = rows.slice(lastTargetRow + 1);

    let droppedRows = 0;
    let filledCells = 0;

    // Handle missing values in historical slice
    const keptHistIndices: number[] = [];
    if (this.state.missingStrategy === "drop") {
      for (let r = 0; r < histRows.length; r++) {
        const allOk = neededNumeric.every((c) => {
          const v = histRows[r][colIdx.get(c)!];
          return v !== null && v !== undefined && Number.isFinite(Number(v));
        });
        if (allOk) keptHistIndices.push(r);
        else droppedRows++;
      }
    } else {
      for (let r = 0; r < histRows.length; r++) keptHistIndices.push(r);
    }

    if (keptHistIndices.length < 8) {
      throw new Error(`Only ${keptHistIndices.length} complete rows remain after dropping missing values (minimum 8).`);
    }

    const extractColumn = (colName: string, rowList: unknown[][], indices: number[]): number[] => {
      const idx = colIdx.get(colName)!;
      const out = new Array<number>(indices.length);
      let lastSeen: number | null = null;
      // First pass forward-fill / zero
      for (let i = 0; i < indices.length; i++) {
        const raw = rowList[indices[i]][idx];
        const num = raw === null || raw === undefined ? NaN : Number(raw);
        if (Number.isFinite(num)) {
          out[i] = num;
          lastSeen = num;
        } else {
          filledCells++;
          out[i] = this.state.missingStrategy === "ffill" && lastSeen !== null ? lastSeen : 0;
        }
      }
      // Back-fill leading nulls when using ffill
      if (this.state.missingStrategy === "ffill") {
        let firstValid = 0;
        while (firstValid < indices.length) {
          const raw = rowList[indices[firstValid]][idx];
          if (raw !== null && raw !== undefined && Number.isFinite(Number(raw))) break;
          firstValid++;
        }
        if (firstValid > 0 && firstValid < indices.length) {
          for (let i = 0; i < firstValid; i++) out[i] = out[firstValid];
        }
      }
      return out;
    };

    const historyLabels = keptHistIndices.map((r) => String(histRows[r][0]));
    const historyTargets = this.state.targetCols.map((c) => extractColumn(c, histRows, keptHistIndices));
    const pastCovariates = this.state.pastCovCols.map((c) => extractColumn(c, histRows, keptHistIndices));

    const futureLabels = futRows.map((r) => String(r[0]));
    const futureCovariates: number[][] = [];
    for (const c of this.state.futureCovCols) {
      const histPart = extractColumn(c, histRows, keptHistIndices);
      if (this.state.operation === "anomalies") {
        futureCovariates.push(histPart);
      } else {
        if (futRows.length < this.state.horizon) {
          throw new Error(
            `Known-future covariate "${c}" needs ${this.state.horizon} future rows after the last target value, but the CSV only has ${futRows.length}. Reduce Forecast Horizon to ${futRows.length} or move "${c}" to Past-Only Covariates.`,
          );
        }
        const futIndices = Array.from({ length: this.state.horizon }, (_, i) => i);
        const futPart = extractColumn(c, futRows, futIndices);
        futureCovariates.push([...histPart, ...futPart]);
      }
    }

    return {
      historyLabels,
      futureLabels,
      historyTargets,
      pastCovariates,
      futureCovariates,
      availableFutureRows: futRows.length,
      droppedRows,
      filledCells,
    };
  }

  private buildEquivalentSql(): string {
    const ds = this.state.dataset;
    if (!ds) return "";
    const tbl = escIdent(ds.tableName);
    const groupPred =
      this.state.groupCol && this.state.selectedGroup
        ? `toString(${escIdent(this.state.groupCol)}) = ${escStr(this.state.selectedGroup)}`
        : "";
    const order = this.state.timeCol ? ` ORDER BY ${escIdent(this.state.timeCol)} ASC` : "";
    const t0 = escIdent(this.state.targetCols[0]);
    const histWhere = groupPred ? `WHERE ${groupPred} AND ${t0} IS NOT NULL` : `WHERE ${t0} IS NOT NULL`;
    const allWhere = groupPred ? `WHERE ${groupPred}` : "";

    if (
      this.state.operation === "forecast" &&
      this.state.targetCols.length === 1 &&
      this.state.pastCovCols.length === 0 &&
      this.state.futureCovCols.length === 0
    ) {
      return `-- Generated from Guided Studio (${ds.sourceLabel})
WITH
    (
        SELECT groupArray(toFloat64(${t0}))
        FROM (SELECT ${t0} FROM ${tbl} ${histWhere}${order})
    ) AS history,
    aiForecast(history, toUInt32(${this.state.horizon})) AS fc
SELECT
    step,
    round(p.expected, 3) AS expected,
    round(aiForecastInterval(p, ${this.state.coverage}).lower_bound, 3) AS lower_bound,
    round(aiForecastInterval(p, ${this.state.coverage}).upper_bound, 3) AS upper_bound
FROM (SELECT fc)
ARRAY JOIN fc AS p, arrayEnumerate(fc) AS step
FORMAT PrettyCompact;`;
    }

    if (this.state.operation === "forecast") {
      const targetExprs = this.state.targetCols.map((c) => `groupArray(toFloat64(${escIdent(c)}))`).join(", ");
      const pastCte =
        this.state.pastCovCols.length > 0
          ? `(
        SELECT [${this.state.pastCovCols.map((c) => `groupArray(toFloat64(${escIdent(c)}))`).join(", ")}]
        FROM (SELECT * FROM ${tbl} ${histWhere}${order})
    )`
          : `CAST([], 'Array(Array(Float64))')`;
      const futCte =
        this.state.futureCovCols.length > 0
          ? `(
        SELECT [${this.state.futureCovCols.map((c) => `groupArray(toFloat64(${escIdent(c)}))`).join(", ")}]
        FROM (SELECT * FROM ${tbl} ${allWhere}${order} LIMIT ${this.state.historyLen + this.state.horizon})
    )`
          : `CAST([], 'Array(Array(Float64))')`;
      return `-- Generated from Guided Studio (${ds.sourceLabel})
WITH
    (
        SELECT [${targetExprs}]
        FROM (SELECT * FROM ${tbl} ${histWhere}${order})
    ) AS targets,
    ${pastCte} AS past_covs,
    ${futCte} AS future_covs,
    aiForecastMultivariate(targets, toUInt32(${this.state.horizon}), past_covs, future_covs) AS fc
SELECT
    step,
    round(fc[1][step].expected, 3) AS expected,
    round(aiForecastInterval(fc[1][step], ${this.state.coverage}).lower_bound, 3) AS lower_bound,
    round(aiForecastInterval(fc[1][step], ${this.state.coverage}).upper_bound, 3) AS upper_bound
FROM numbers(1, ${this.state.horizon}) AS n
ARRAY JOIN [toUInt64(n.number)] AS step
FORMAT PrettyCompact;`;
    }

    const optsObj: Record<string, unknown> = {
      warmup: this.state.warmup,
      horizon: this.state.windowHorizon,
      score_last_n: this.state.scoreLastN,
      threshold: this.state.threshold,
    };
    return `-- Generated from Guided Studio (${ds.sourceLabel})
WITH
    (
        SELECT groupArray(toFloat64(${t0}))
        FROM (SELECT ${t0} FROM ${tbl} ${histWhere}${order})
    ) AS history,
    aiDetectAnomalies(history, '${JSON.stringify(optsObj)}') AS results
SELECT
    step - 1 AS observation,
    round(p.expected, 2) AS expected,
    round(p.lower_bound, 2) AS lower_bound,
    round(p.upper_bound, 2) AS upper_bound,
    round(p.anomaly_score, 2) AS anomaly_score,
    p.is_anomaly
FROM (SELECT results)
ARRAY JOIN results AS p, arrayEnumerate(results) AS step
WHERE p.is_anomaly = 1 OR step > length(results) - 12
ORDER BY observation
FORMAT PrettyCompact;`;
  }

  private async runOperation(): Promise<void> {
    const rt = this.deps.getRuntime();
    if (!rt || !this.state.dataset) return;

    this.state.busy = true;
    this.state.error = null;
    this.render();

    try {
      const analysis = await this.extractSeriesData();
      const t0 = performance.now();

      if (this.state.operation === "forecast") {
        let forecast: ForecastPoint[][];
        if (
          analysis.historyTargets.length === 1 &&
          analysis.pastCovariates.length === 0 &&
          analysis.futureCovariates.length === 0
        ) {
          forecast = [await rt.inference.forecast(analysis.historyTargets[0], this.state.horizon)];
        } else {
          forecast = await rt.inference.forecastMultivariate(
            analysis.historyTargets,
            this.state.horizon,
            analysis.pastCovariates,
            analysis.futureCovariates,
          );
        }
        const inferenceMs = performance.now() - t0;
        this.lastResult = {
          operation: "forecast",
          inferenceMs,
          modelCalls: 1,
          analysis,
          forecast,
          targetNames: [...this.state.targetCols],
          coverage: this.state.coverage,
          threshold: this.state.threshold,
        };
      } else {
        const opts: Record<string, unknown> = {
          warmup: this.state.warmup,
          horizon: this.state.windowHorizon,
          score_last_n: this.state.scoreLastN,
          threshold: this.state.threshold,
        };
        if (analysis.pastCovariates.length > 0) opts.past_covariates = analysis.pastCovariates;
        if (analysis.futureCovariates.length > 0) opts.future_covariates = analysis.futureCovariates;

        const anomalies = await rt.inference.detectAnomalies(analysis.historyTargets[0], JSON.stringify(opts));
        const inferenceMs = performance.now() - t0;
        const start = this.state.scoreLastN > 0 ? analysis.historyTargets[0].length - this.state.scoreLastN : this.state.warmup;
        const modelCalls = Math.ceil((analysis.historyTargets[0].length - start) / this.state.windowHorizon);

        this.lastResult = {
          operation: "anomalies",
          inferenceMs,
          modelCalls,
          analysis,
          anomalies,
          targetNames: [this.state.targetCols[0]],
          coverage: 0.8,
          threshold: this.state.threshold,
        };
      }

      this.state.lastGeneratedSql = this.buildEquivalentSql();
    } catch (err) {
      this.state.error = err instanceof Error ? err.message : String(err);
    } finally {
      this.state.busy = false;
      this.render();
    }
  }

  private render(): void {
    const rtReady = this.deps.getRuntime() !== null;
    const ds = this.state.dataset;
    const totalChannels = this.state.targetCols.length + this.state.pastCovCols.length + this.state.futureCovCols.length;
    const numericCols = ds ? ds.columns.filter((c) => c.isNumeric && c.name !== this.state.timeCol) : [];
    const stringCols = ds ? ds.columns.filter((c) => c.isStringLike && c.name !== this.state.timeCol) : [];

    // Estimate rolling windows for anomaly mode
    const scoredCount =
      this.state.scoreLastN > 0
        ? Math.min(this.state.scoreLastN, Math.max(0, this.state.historyLen - this.state.warmup))
        : Math.max(0, this.state.historyLen - this.state.warmup);
    const estWindows = Math.max(1, Math.ceil(scoredCount / Math.max(1, this.state.windowHorizon)));

    // Validation banner for Step 3
    let validationMsg: string | null = null;
    if (ds) {
      if (this.state.targetCols.length === 0) {
        validationMsg = "Select at least one target metric to continue.";
      } else if (totalChannels > 8) {
        validationMsg = `Selected ${totalChannels} total channels (targets + covariates), but Chronos-3 accepts at most 8.`;
      } else if (this.state.historyLen < 8) {
        validationMsg = `Need at least 8 historical rows (found ${this.state.historyLen}).`;
      } else if (this.state.operation === "forecast" && this.state.futureCovCols.length > 0 && this.state.availableFutureRows < this.state.horizon) {
        validationMsg =
          this.state.availableFutureRows === 0
            ? `Known-future covariates require trailing rows in your CSV where target values are blank. Either move them to Past-Only Covariates or add future rows to your CSV.`
            : `Your CSV has ${this.state.availableFutureRows} trailing future rows for known-future covariates, which is fewer than the chosen horizon (${this.state.horizon}). Lower horizon to ${this.state.availableFutureRows} or move those columns to Past-Only.`;
      } else if (this.state.operation === "anomalies" && this.state.warmup >= this.state.historyLen) {
        validationMsg = `Warmup (${this.state.warmup}) must be smaller than history length (${this.state.historyLen}).`;
      }
    }

    const canRun = rtReady && !this.state.busy && !!ds && !validationMsg;

    this.container.innerHTML = `
      <div class="studio-wrap">
        <div class="studio-stepper">
          <div class="step-pill ${ds ? "done" : "current"}"><span class="step-num">1</span> Load Data</div>
          <div class="step-sep">→</div>
          <div class="step-pill ${ds ? (this.lastResult ? "done" : "current") : ""}"><span class="step-num">2</span> Columns &amp; Goal</div>
          <div class="step-sep">→</div>
          <div class="step-pill ${ds ? (this.lastResult ? "done" : "current") : ""}"><span class="step-num">3</span> Tune Parameters</div>
          <div class="step-sep">→</div>
          <div class="step-pill ${this.lastResult ? "done current" : ""}"><span class="step-num">4</span> Results</div>
        </div>

        ${!rtReady ? `<div class="studio-banner info">Warming up chDB-WASM and Chronos-3 ONNX in the background… you can preview the sample datasets while they finish loading.</div>` : ""}
        ${this.state.error ? `<div class="studio-banner error">${escapeHtml(this.state.error)}</div>` : ""}

        <!-- STEP 1: DATA -->
        <section class="studio-card">
          <div class="studio-card-head">
            <div>
              <h2><span class="step-badge">Step 1</span> Choose a Sample Dataset or Upload Your CSV</h2>
              <p class="studio-sub">All data stays 100% local in your browser — nothing is sent to any server.</p>
            </div>
            ${ds ? `<span class="loaded-pill">Loaded: <strong>${escapeHtml(ds.sourceLabel)}</strong> (${ds.totalRows} rows × ${ds.columns.length} cols)</span>` : ""}
          </div>

          <div class="studio-step1-grid">
            <label id="studio-dropzone" class="dropzone">
              <div class="dropzone-icon">⬆</div>
              <div class="dropzone-title">Drop a CSV / TSV file here or click to browse</div>
              <div class="dropzone-hint">Include a date/timestamp column, one or more numeric metrics, and optional covariate columns. Leave target blank on trailing rows to supply known-future covariates.</div>
              <input id="studio-file-input" type="file" accept=".csv,.tsv" hidden />
            </label>

            <div class="sample-cards">
              ${SAMPLE_DATASETS.map(
                (s: SampleDataset) => `
                <button type="button" class="sample-card ${ds?.sourceLabel === s.filename ? "selected" : ""}" data-sample="${s.id}" ${!rtReady || this.state.busy ? "disabled" : ""}>
                  <div class="sample-card-top">
                    <span class="sample-name">${escapeHtml(s.name)}</span>
                    <span class="sample-badge">${escapeHtml(s.badge)}</span>
                  </div>
                  <p class="sample-desc">${escapeHtml(s.description)}</p>
                </button>
              `,
              ).join("")}
            </div>
          </div>

          ${
            ds
              ? `
            <details class="preview-details" ${!this.lastResult ? "open" : ""}>
              <summary>Data preview (first ${ds.preview.data.length} of ${ds.totalRows} rows)</summary>
              <div id="studio-preview-sheet" class="preview-sheet-wrap"></div>
            </details>
          `
              : ""
          }
        </section>

        ${
          ds
            ? `
        <!-- STEP 2: GOAL & COLUMNS -->
        <section class="studio-card">
          <div class="studio-card-head">
            <div>
              <h2><span class="step-badge">Step 2</span> Pick an Operation &amp; Map Columns</h2>
              <p class="studio-sub">We auto-detected your columns below. Adjust what you want Chronos-3 to predict or monitor.</p>
            </div>
            <span class="muted">${this.state.historyLen} historical pts${this.state.availableFutureRows > 0 ? ` · ${this.state.availableFutureRows} future covariate rows detected` : ""}</span>
          </div>

          <div class="op-grid">
            <button type="button" class="op-card ${this.state.operation === "forecast" ? "active" : ""}" data-op="forecast">
              <div class="op-title">📈 Forecast Future Values</div>
              <div class="op-desc">Predict upcoming steps with probabilistic confidence bands. Supports multiple targets, past-only covariates, and known-future covariates.</div>
            </button>
            <button type="button" class="op-card ${this.state.operation === "anomalies" ? "active" : ""}" data-op="anomalies">
              <div class="op-title">🚨 Detect Anomalies</div>
              <div class="op-desc">Causally replay history to flag unexpected spikes, drops, or regime shifts without peeking ahead. Supports optional covariates.</div>
            </button>
          </div>

          <div class="mapping-grid">
            <div class="field">
              <label>
                Time / Order Column
                ${tooltipHtml("Column used to sort observations chronologically. Chronos-3 assumes evenly spaced intervals (e.g. hourly, daily). Choose '(Row order)' if your CSV is already ordered.")}
              </label>
              <select id="sel-time-col">
                <option value="">(Row order)</option>
                ${ds.columns.map((c) => `<option value="${escapeHtml(c.name)}" ${this.state.timeCol === c.name ? "selected" : ""}>${escapeHtml(c.name)} (${escapeHtml(c.type)})</option>`).join("")}
              </select>
            </div>

            <div class="field">
              <label>
                Series / Group Column (optional)
                ${tooltipHtml("If your CSV contains multiple independent entities (like regions, stores, or servers), pick the identifier column here and choose which series to analyze.")}
              </label>
              <select id="sel-group-col">
                <option value="">(Single series — use all rows)</option>
                ${stringCols.map((c) => `<option value="${escapeHtml(c.name)}" ${this.state.groupCol === c.name ? "selected" : ""}>${escapeHtml(c.name)}</option>`).join("")}
              </select>
            </div>

            ${
              this.state.groupCol && this.state.groupValues.length > 0
                ? `
            <div class="field">
              <label>
                Selected Series
                ${tooltipHtml("Which series from the group column to forecast or score for anomalies.")}
              </label>
              <select id="sel-group-val">
                ${this.state.groupValues.map((v) => `<option value="${escapeHtml(v)}" ${this.state.selectedGroup === v ? "selected" : ""}>${escapeHtml(v)}</option>`).join("")}
              </select>
            </div>
            `
                : ""
            }

            <div class="field">
              <label>
                Missing Values
                ${tooltipHtml("Chronos-3 expects finite numbers in every step. 'Forward-fill' carries the last known value across gaps (best for continuous sensors/prices); 'Fill with 0' fits count/event series; 'Drop rows' removes incomplete rows.")}
              </label>
              <select id="sel-missing">
                <option value="ffill" ${this.state.missingStrategy === "ffill" ? "selected" : ""}>Forward-fill gaps (Recommended)</option>
                <option value="zero" ${this.state.missingStrategy === "zero" ? "selected" : ""}>Fill missing with 0</option>
                <option value="drop" ${this.state.missingStrategy === "drop" ? "selected" : ""}>Drop rows with blanks</option>
              </select>
            </div>
          </div>

          <div class="roles-section">
            <div class="roles-head">
              <span>Numeric Column Roles ${tooltipHtml("Assign each numeric column: Target = metric to predict/monitor; Past-Only Covariate = signal known only up to today (e.g. ad spend, traffic); Known-Future Covariate = signal known ahead of time (e.g. promos, holidays, weather forecast). Max 8 active channels total.")}</span>
              <span class="muted">${totalChannels} / 8 active channels</span>
            </div>
            <div class="roles-table">
              ${numericCols
                .map((col) => {
                  const role = this.state.targetCols.includes(col.name)
                    ? "target"
                    : this.state.pastCovCols.includes(col.name)
                      ? "past"
                      : this.state.futureCovCols.includes(col.name)
                        ? "future"
                        : "ignore";
                  const hasFutHint = this.state.detectedFutureCovCandidates.includes(col.name);
                  return `
                  <div class="role-row">
                    <div class="role-col-info">
                      <span class="role-col-name">${escapeHtml(col.name)}</span>
                      <span class="role-col-type">${escapeHtml(col.type)}</span>
                      ${hasFutHint ? `<span class="fut-hint">has future values</span>` : ""}
                    </div>
                    <div class="role-pills" data-col="${escapeHtml(col.name)}">
                      <button type="button" class="role-pill ${role === "target" ? "active-target" : ""}" data-role="target">Target</button>
                      <button type="button" class="role-pill ${role === "past" ? "active-past" : ""}" data-role="past">Past Covariate</button>
                      <button type="button" class="role-pill ${role === "future" ? "active-future" : ""}" data-role="future">Known Future</button>
                      <button type="button" class="role-pill ${role === "ignore" ? "active-ignore" : ""}" data-role="ignore">Ignore</button>
                    </div>
                  </div>`;
                })
                .join("")}
            </div>
          </div>
        </section>

        <!-- STEP 3: PARAMETERS -->
        <section class="studio-card">
          <div class="studio-card-head">
            <div>
              <h2><span class="step-badge">Step 3</span> Tune ${this.state.operation === "forecast" ? "Forecast" : "Anomaly Detection"} Parameters</h2>
              <p class="studio-sub">Defaults are tuned automatically for your ${this.state.historyLen}-point series. Hover any <strong>?</strong> for guidance.</p>
            </div>
            <button type="button" id="btn-reset-defaults" class="chip-action">Reset Recommended Defaults</button>
          </div>

          ${
            this.state.operation === "forecast"
              ? `
            <div class="params-grid">
              <div class="param-box">
                <div class="param-head">
                  <label for="param-horizon">
                    Forecast Horizon (steps)
                    ${tooltipHtml(`How many future steps to predict after the last observed row. Recommended default for this dataset: ${computeRecommendedForecastParams(this.state.historyLen, this.state.availableFutureRows, this.state.futureCovCols.length > 0).horizon} steps. Shorter horizons are sharper; longer horizons have wider uncertainty bands (max 256).`)}
                  </label>
                  <input id="param-horizon-num" type="number" min="1" max="${this.state.futureCovCols.length > 0 && this.state.availableFutureRows > 0 ? Math.min(256, this.state.availableFutureRows) : 256}" value="${this.state.horizon}" class="num-input" />
                </div>
                <input id="param-horizon" type="range" min="1" max="${this.state.futureCovCols.length > 0 && this.state.availableFutureRows > 0 ? Math.min(256, this.state.availableFutureRows) : Math.min(96, Math.max(32, this.state.historyLen))}" value="${this.state.horizon}" />
                <div class="param-foot">
                  <span>1 step</span>
                  <span>${this.state.futureCovCols.length > 0 && this.state.availableFutureRows > 0 ? `capped at ${this.state.availableFutureRows} future covariate rows` : `~${Math.round((this.state.horizon / Math.max(1, this.state.historyLen)) * 100)}% of history length`}</span>
                </div>
              </div>

              <div class="param-box">
                <div class="param-head">
                  <label>
                    Prediction Interval Coverage
                    ${tooltipHtml("Width of the shaded uncertainty band using Chronos-3's native 103 quantiles (zero extra compute). 80% (q10–q90) is great for typical planning; 90% or 98% is better for capacity/risk buffers; 50% shows the tight central core.")}
                  </label>
                  <span class="param-val">${Math.round(this.state.coverage * 100)}%</span>
                </div>
                <div class="cov-pills">
                  ${[
                    { v: 0.5, lbl: "50% (q25–q75)" },
                    { v: 0.8, lbl: "80% (q10–q90)" },
                    { v: 0.9, lbl: "90% (q05–q95)" },
                    { v: 0.98, lbl: "98% (q01–q99)" },
                    { v: 0.99, lbl: "99% (q0.5–q99.5)" },
                  ]
                    .map(
                      (c) =>
                        `<button type="button" class="cov-pill ${Math.abs(this.state.coverage - c.v) < 1e-6 ? "active" : ""}" data-cov="${c.v}">${c.lbl}</button>`,
                    )
                    .join("")}
                </div>
              </div>
            </div>
          `
              : `
            <div class="params-grid">
              <div class="param-box">
                <div class="param-head">
                  <label for="param-threshold">
                    Sensitivity Threshold
                    ${tooltipHtml("Points with anomaly score > threshold are flagged. Score = distance from expected divided by half the 80% interval width. 1.0 flags anything outside q10–q90; raise to 1.5–2.5 to suppress mild noise and catch only sharp incidents; lower to 0.7–0.9 for stricter alerting.")}
                  </label>
                  <input id="param-threshold-num" type="number" min="0.2" max="5.0" step="0.1" value="${this.state.threshold.toFixed(1)}" class="num-input" />
                </div>
                <input id="param-threshold" type="range" min="0.4" max="3.5" step="0.1" value="${this.state.threshold}" />
                <div class="param-foot"><span>0.4 (very sensitive)</span><span>1.0 = nominal 80% band</span><span>3.5 (extreme only)</span></div>
              </div>

              <div class="param-box">
                <div class="param-head">
                  <label for="param-warmup">
                    Warmup Context (points)
                    ${tooltipHtml("Initial observations used purely as context so Chronos-3 learns the baseline level and seasonality before judging anomalies. Recommended: ~25% of your series (at least 1–2 seasonal cycles, minimum 8).")}
                  </label>
                  <input id="param-warmup-num" type="number" min="8" max="${Math.max(8, this.state.historyLen - 1)}" value="${this.state.warmup}" class="num-input" />
                </div>
                <input id="param-warmup" type="range" min="8" max="${Math.max(8, this.state.historyLen - 1)}" value="${this.state.warmup}" />
                <div class="param-foot"><span>8 min</span><span>${this.state.warmup} context-only pts</span><span>${Math.max(8, this.state.historyLen - 1)} max</span></div>
              </div>

              <div class="param-box">
                <div class="param-head">
                  <label for="param-win">
                    Rolling Window Size (steps)
                    ${tooltipHtml("How many steps Chronos-3 forecasts in each causal backtest block. Smaller windows (4–8) re-anchor frequently and catch sharp single-point spikes; larger windows (16–32) run faster and catch multi-step drifts.")}
                  </label>
                  <input id="param-win-num" type="number" min="1" max="64" value="${this.state.windowHorizon}" class="num-input" />
                </div>
                <input id="param-win" type="range" min="1" max="48" value="${this.state.windowHorizon}" />
                <div class="param-foot"><span>1 (step-by-step)</span><span>~${estWindows} model pass${estWindows === 1 ? "" : "es"}</span><span>48 (fast)</span></div>
              </div>

              <div class="param-box">
                <div class="param-head">
                  <label for="param-lastn">
                    Scoring Scope (Last N Points)
                    ${tooltipHtml("0 = score every point after warmup (great for historical review). Set N > 0 to score only the most recent N points — much faster for long series while still feeding full earlier history as context.")}
                  </label>
                  <input id="param-lastn-num" type="number" min="0" max="${Math.max(0, this.state.historyLen - this.state.warmup)}" value="${this.state.scoreLastN}" class="num-input" />
                </div>
                <input id="param-lastn" type="range" min="0" max="${Math.max(0, this.state.historyLen - this.state.warmup)}" value="${this.state.scoreLastN}" />
                <div class="param-foot"><span>0 = all (${Math.max(0, this.state.historyLen - this.state.warmup)} pts)</span><span>${this.state.scoreLastN === 0 ? "Full history after warmup" : `Recent ${this.state.scoreLastN} pts only`}</span></div>
              </div>
            </div>
          `
          }

          ${validationMsg ? `<div class="studio-banner warn">${escapeHtml(validationMsg)}</div>` : ""}

          <div class="run-bar">
            <div class="run-summary">
              ${
                this.state.operation === "forecast"
                  ? `Will run <strong>1 Chronos-3 call</strong> on <strong>${this.state.targetCols.join(", ")}</strong> (${this.state.historyLen} history → ${this.state.horizon} future steps${this.state.pastCovCols.length + this.state.futureCovCols.length > 0 ? `, ${this.state.pastCovCols.length} past + ${this.state.futureCovCols.length} future covariates` : ""})`
                  : `Will run <strong>${estWindows} causal window${estWindows === 1 ? "" : "s"}</strong> on <strong>${this.state.targetCols[0] ?? ""}</strong> (scoring ${scoredCount} of ${this.state.historyLen} pts at threshold ${this.state.threshold.toFixed(1)})`
              }
            </div>
            <button type="button" id="studio-run-btn" class="primary studio-run-btn" ${canRun ? "" : "disabled"}>
              ${this.state.busy ? "Running Chronos-3…" : this.state.operation === "forecast" ? "Run Forecast" : "Run Anomaly Detection"}
            </button>
          </div>
        </section>
        `
            : ""
        }

        ${this.lastResult ? this.renderResultsShell() : ""}
      </div>
    `;

    this.bindEvents();
    this.mountDynamicSubviews();
  }

  private renderResultsShell(): string {
    const r = this.lastResult!;
    let kpisHtml = "";
    let chartLegend = "";

    if (r.operation === "forecast" && r.forecast) {
      const h0 = r.analysis.historyTargets[0];
      const f0 = r.forecast[0];
      const lastActual = h0[h0.length - 1];
      const finalPred = f0[f0.length - 1].expected;
      const pct = lastActual !== 0 ? ((finalPred - lastActual) / Math.abs(lastActual)) * 100 : 0;
      const loLvl = (1 - r.coverage) / 2;
      const hiLvl = (1 + r.coverage) / 2;
      const avgWidth =
        f0.reduce((sum, p) => sum + (selectQuantile(p, hiLvl) - selectQuantile(p, loLvl)), 0) / Math.max(1, f0.length);

      kpisHtml = `
        <div class="kpi"><div class="kpi-lbl">Target${r.targetNames.length > 1 ? "s" : ""}</div><div class="kpi-val">${escapeHtml(r.targetNames.join(", "))}</div></div>
        <div class="kpi"><div class="kpi-lbl">End of Horizon (${f0.length} steps)</div><div class="kpi-val">${finalPred.toFixed(2)} <span class="kpi-sub">${pct >= 0 ? "+" : ""}${pct.toFixed(1)}% vs last</span></div></div>
        <div class="kpi"><div class="kpi-lbl">Avg ${Math.round(r.coverage * 100)}% Band Width</div><div class="kpi-val">±${(avgWidth / 2).toFixed(2)}</div></div>
        <div class="kpi"><div class="kpi-lbl">Browser Inference</div><div class="kpi-val">${r.inferenceMs.toFixed(0)} ms</div></div>
      `;
      chartLegend = `Solid blue/purple = history · Gold/green = median forecast · Shaded = ${Math.round(r.coverage * 100)}% native interval`;
    } else if (r.anomalies) {
      const scored = r.anomalies.filter((a) => a.anomaly_score !== null);
      const flagged = r.anomalies
        .map((a, idx) => ({ a, idx }))
        .filter((x) => x.a.is_anomaly === 1);
      let peakScore = 0;
      let peakLabel = "—";
      r.anomalies.forEach((a, idx) => {
        if (a.anomaly_score !== null && a.anomaly_score > peakScore) {
          peakScore = a.anomaly_score;
          peakLabel = r.analysis.historyLabels[idx] ?? `#${idx}`;
        }
      });
      kpisHtml = `
        <div class="kpi ${flagged.length > 0 ? "kpi-alert" : ""}"><div class="kpi-lbl">Flagged Anomalies</div><div class="kpi-val">${flagged.length} <span class="kpi-sub">of ${scored.length} scored</span></div></div>
        <div class="kpi"><div class="kpi-lbl">Peak Anomaly Score</div><div class="kpi-val">${peakScore.toFixed(2)} <span class="kpi-sub">at ${escapeHtml(peakLabel)}</span></div></div>
        <div class="kpi"><div class="kpi-lbl">Threshold</div><div class="kpi-val">&gt; ${r.threshold.toFixed(1)}</div></div>
        <div class="kpi"><div class="kpi-lbl">Browser Inference</div><div class="kpi-val">${r.inferenceMs.toFixed(0)} ms <span class="kpi-sub">(${r.modelCalls} windows)</span></div></div>
      `;
      chartLegend = "White = observed · Blue dashed = expected · Shaded = q10–q90 · Red dots = flagged anomalies";
    }

    return `
      <section class="studio-card results-card">
        <div class="studio-card-head">
          <div>
            <h2><span class="step-badge">Step 4</span> ${r.operation === "forecast" ? "Forecast Results" : "Anomaly Detection Results"}</h2>
            <p class="studio-sub">${escapeHtml(chartLegend)}</p>
          </div>
          <div class="results-actions">
            <button type="button" id="btn-download-csv" class="chip-action">⬇ Download CSV</button>
            <button type="button" id="btn-open-sql" class="chip-action">Inspect in SQL Workbench →</button>
          </div>
        </div>

        <div class="kpi-grid">${kpisHtml}</div>
        <div id="studio-result-chart" class="result-chart-wrap"></div>
        <div id="studio-result-sheet" class="result-sheet-wrap"></div>
      </section>
    `;
  }

  private buildResultSheet(): JsonCompactResult {
    const r = this.lastResult!;
    if (r.operation === "forecast" && r.forecast) {
      const h = r.forecast[0].length;
      const futLabels =
        r.analysis.futureLabels.length >= h
          ? r.analysis.futureLabels.slice(0, h)
          : inferFutureLabels(r.analysis.historyLabels, h);
      const loLvl = (1 - r.coverage) / 2;
      const hiLvl = (1 + r.coverage) / 2;
      const pctLbl = `${Math.round(r.coverage * 100)}%`;

      const meta: Array<{ name: string; type: string }> = [
        { name: "step", type: "UInt32" },
        { name: this.state.timeCol || "period", type: "String" },
      ];
      for (const name of r.targetNames) {
        const pfx = r.targetNames.length > 1 ? `${name}_` : "";
        meta.push(
          { name: `${pfx}expected`, type: "Float64" },
          { name: `${pfx}lower_${pctLbl}`, type: "Float64" },
          { name: `${pfx}upper_${pctLbl}`, type: "Float64" },
          { name: `${pfx}q10`, type: "Float64" },
          { name: `${pfx}q90`, type: "Float64" },
        );
      }

      const data: unknown[][] = [];
      for (let t = 0; t < h; t++) {
        const row: unknown[] = [t + 1, futLabels[t]];
        for (let c = 0; c < r.targetNames.length; c++) {
          const pt = r.forecast[c][t];
          row.push(
            Number(pt.expected.toFixed(4)),
            Number(selectQuantile(pt, loLvl).toFixed(4)),
            Number(selectQuantile(pt, hiLvl).toFixed(4)),
            Number(pt.lower_bound.toFixed(4)),
            Number(pt.upper_bound.toFixed(4)),
          );
        }
        data.push(row);
      }
      return { meta, data };
    }

    const anoms = r.anomalies!;
    const obs = r.analysis.historyTargets[0];
    const meta = [
      { name: "index", type: "UInt32" },
      { name: this.state.timeCol || "step", type: "String" },
      { name: "observed", type: "Float64" },
      { name: "expected", type: "Nullable(Float64)" },
      { name: "lower_q10", type: "Nullable(Float64)" },
      { name: "upper_q90", type: "Nullable(Float64)" },
      { name: "anomaly_score", type: "Nullable(Float64)" },
      { name: "status", type: "String" },
    ];
    const data = anoms.map((a, idx) => [
      idx,
      r.analysis.historyLabels[idx] ?? String(idx),
      Number(obs[idx].toFixed(4)),
      a.expected !== null ? Number(a.expected.toFixed(4)) : null,
      a.lower_bound !== null ? Number(a.lower_bound.toFixed(4)) : null,
      a.upper_bound !== null ? Number(a.upper_bound.toFixed(4)) : null,
      a.anomaly_score !== null ? Number(a.anomaly_score.toFixed(3)) : null,
      a.expected === null ? "context" : a.is_anomaly === 1 ? "ANOMALY" : "normal",
    ]);
    return { meta, data };
  }

  private mountDynamicSubviews(): void {
    // 1. Step 1 preview table
    const previewEl = this.container.querySelector<HTMLElement>("#studio-preview-sheet");
    if (previewEl && this.state.dataset) {
      mountSpreadsheet(previewEl, this.state.dataset.preview);
    }

    // 2. Step 4 chart & spreadsheet
    if (this.lastResult) {
      const r = this.lastResult;
      const chartEl = this.container.querySelector<HTMLElement>("#studio-result-chart");
      if (chartEl) {
        if (r.operation === "forecast" && r.forecast) {
          const h = r.forecast[0].length;
          const futLabels =
            r.analysis.futureLabels.length >= h
              ? r.analysis.futureLabels.slice(0, h)
              : inferFutureLabels(r.analysis.historyLabels, h);
          chartEl.innerHTML = renderChartSvg(
            {
              kind: r.forecast.length > 1 ? "multivariate" : "forecast",
              history: r.analysis.historyTargets,
              forecast: r.forecast,
            },
            {
              labels: [...r.analysis.historyLabels, ...futLabels],
              coverage: r.coverage,
              seriesNames: r.targetNames,
            },
          );
        } else if (r.anomalies) {
          chartEl.innerHTML = renderChartSvg(
            {
              kind: "anomalies",
              history: [r.analysis.historyTargets[0]],
              anomalies: r.anomalies,
            },
            {
              labels: r.analysis.historyLabels,
              seriesNames: r.targetNames,
            },
          );
        }
      }

      const sheetEl = this.container.querySelector<HTMLElement>("#studio-result-sheet");
      if (sheetEl) {
        mountSpreadsheet(sheetEl, this.buildResultSheet());
      }
    }
  }

  private bindEvents(): void {
    // Sample dataset buttons
    this.container.querySelectorAll<HTMLButtonElement>("[data-sample]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sample = SAMPLE_DATASETS.find((s) => s.id === btn.dataset.sample);
        if (sample) void this.ingestCsv(sample.filename, sample.csv, sample.recommendedOp);
      });
    });

    // CSV upload + drag & drop
    const fileInput = this.container.querySelector<HTMLInputElement>("#studio-file-input");
    const dropzone = this.container.querySelector<HTMLElement>("#studio-dropzone");
    const handleFile = async (file: File | undefined) => {
      if (!file) return;
      const text = await file.text();
      await this.ingestCsv(file.name, text);
    };
    fileInput?.addEventListener("change", () => {
      void handleFile(fileInput.files?.[0]);
      fileInput.value = "";
    });
    dropzone?.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone?.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone?.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      void handleFile(e.dataTransfer?.files?.[0]);
    });

    // Operation switcher
    this.container.querySelectorAll<HTMLButtonElement>("[data-op]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const op = btn.dataset.op as Operation;
        if (op === this.state.operation) return;
        this.state.operation = op;
        // Anomaly detection supports a single target channel
        if (op === "anomalies" && this.state.targetCols.length > 1) {
          this.state.targetCols = [this.state.targetCols[0]];
        }
        this.lastResult = null;
        this.applyRecommendedDefaults();
        this.render();
      });
    });

    // Column selectors
    this.container.querySelector<HTMLSelectElement>("#sel-time-col")?.addEventListener("change", (e) => {
      this.state.timeCol = (e.target as HTMLSelectElement).value;
      this.state.targetCols = this.state.targetCols.filter((c) => c !== this.state.timeCol);
      this.state.pastCovCols = this.state.pastCovCols.filter((c) => c !== this.state.timeCol);
      this.state.futureCovCols = this.state.futureCovCols.filter((c) => c !== this.state.timeCol);
      void this.analyzeSelectionAndApplyDefaults(false).then(() => this.render());
    });

    this.container.querySelector<HTMLSelectElement>("#sel-group-col")?.addEventListener("change", async (e) => {
      this.state.groupCol = (e.target as HTMLSelectElement).value;
      await this.fetchGroupValues();
      await this.analyzeSelectionAndApplyDefaults(false);
      this.render();
    });

    this.container.querySelector<HTMLSelectElement>("#sel-group-val")?.addEventListener("change", async (e) => {
      this.state.selectedGroup = (e.target as HTMLSelectElement).value;
      await this.analyzeSelectionAndApplyDefaults(false);
      this.render();
    });

    this.container.querySelector<HTMLSelectElement>("#sel-missing")?.addEventListener("change", (e) => {
      this.state.missingStrategy = (e.target as HTMLSelectElement).value as MissingStrategy;
    });

    // Numeric column role pills
    this.container.querySelectorAll<HTMLElement>(".role-pills").forEach((group) => {
      const col = group.dataset.col!;
      group.querySelectorAll<HTMLButtonElement>(".role-pill").forEach((pill) => {
        pill.addEventListener("click", async () => {
          const role = pill.dataset.role as "target" | "past" | "future" | "ignore";
          this.state.targetCols = this.state.targetCols.filter((c) => c !== col);
          this.state.pastCovCols = this.state.pastCovCols.filter((c) => c !== col);
          this.state.futureCovCols = this.state.futureCovCols.filter((c) => c !== col);

          if (role === "target") {
            if (this.state.operation === "anomalies") {
              this.state.targetCols = [col];
            } else {
              this.state.targetCols.push(col);
            }
          } else if (role === "past") {
            this.state.pastCovCols.push(col);
          } else if (role === "future") {
            this.state.futureCovCols.push(col);
          }
          await this.analyzeSelectionAndApplyDefaults(false);
          this.render();
        });
      });
    });

    // Reset recommended defaults
    this.container.querySelector<HTMLButtonElement>("#btn-reset-defaults")?.addEventListener("click", () => {
      this.applyRecommendedDefaults();
      this.render();
    });

    // Forecast & Anomaly sliders (smooth live drag on input, full state sync on change)
    const syncSlider = (rangeSel: string, numSel: string, apply: (v: number) => void, isFloat = false) => {
      const range = this.container.querySelector<HTMLInputElement>(rangeSel);
      const num = this.container.querySelector<HTMLInputElement>(numSel);
      range?.addEventListener("input", () => {
        const v = isFloat ? parseFloat(range.value) : parseInt(range.value, 10);
        if (!Number.isNaN(v)) {
          apply(v);
          if (num) num.value = isFloat ? v.toFixed(1) : String(v);
        }
      });
      range?.addEventListener("change", () => {
        const v = isFloat ? parseFloat(range.value) : parseInt(range.value, 10);
        if (!Number.isNaN(v)) {
          apply(v);
          this.render();
        }
      });
      num?.addEventListener("change", () => {
        const v = isFloat ? parseFloat(num.value) : parseInt(num.value, 10);
        if (!Number.isNaN(v)) {
          apply(v);
          this.render();
        }
      });
    };

    syncSlider("#param-horizon", "#param-horizon-num", (v) => {
      this.state.horizon = Math.max(1, Math.min(256, v));
    });
    this.container.querySelectorAll<HTMLButtonElement>("[data-cov]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.state.coverage = parseFloat(btn.dataset.cov!);
        if (this.lastResult && this.lastResult.operation === "forecast") {
          // Re-render interval immediately with zero extra model calls!
          this.lastResult.coverage = this.state.coverage;
          this.state.lastGeneratedSql = this.buildEquivalentSql();
        }
        this.render();
      });
    });

    // Anomaly params
    syncSlider(
      "#param-threshold",
      "#param-threshold-num",
      (v) => {
        this.state.threshold = Math.max(0.1, Math.min(10, Math.round(v * 10) / 10));
      },
      true,
    );
    syncSlider("#param-warmup", "#param-warmup-num", (v) => {
      this.state.warmup = Math.max(8, Math.min(Math.max(8, this.state.historyLen - 1), v));
      const maxLast = Math.max(0, this.state.historyLen - this.state.warmup);
      if (this.state.scoreLastN > maxLast) this.state.scoreLastN = maxLast;
    });
    syncSlider("#param-win", "#param-win-num", (v) => {
      this.state.windowHorizon = Math.max(1, Math.min(256, v));
    });
    syncSlider("#param-lastn", "#param-lastn-num", (v) => {
      this.state.scoreLastN = Math.max(0, Math.min(Math.max(0, this.state.historyLen - this.state.warmup), v));
    });

    // Run button
    this.container.querySelector<HTMLButtonElement>("#studio-run-btn")?.addEventListener("click", () => {
      void this.runOperation();
    });

    // Result actions
    this.container.querySelector<HTMLButtonElement>("#btn-open-sql")?.addEventListener("click", () => {
      if (this.state.lastGeneratedSql) {
        this.deps.onOpenInSql(this.state.lastGeneratedSql);
      }
    });

    this.container.querySelector<HTMLButtonElement>("#btn-download-csv")?.addEventListener("click", () => {
      if (!this.lastResult) return;
      const sheet = this.buildResultSheet();
      const esc = (v: string) => (/[",\n\r]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
      const csv = [
        sheet.meta.map((m) => esc(m.name)).join(","),
        ...sheet.data.map((r) => r.map((c) => (c === null || c === undefined ? "" : esc(String(c)))).join(",")),
      ].join("\n");
      const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `chronos3_${this.lastResult.operation}_results.csv`;
      a.click();
      URL.revokeObjectURL(url);
    });
  }
}
