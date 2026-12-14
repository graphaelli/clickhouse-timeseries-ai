/**
 * SQL orchestrator bridging chdb-wasm (ClickHouse in WASM) with in-browser Chronos-3 inference.
 *
 * Registers clickhouse/helpers.sql (aiForecastQuantile, aiForecastInterval) natively in chdb-wasm,
 * intercepts aiForecast / aiForecastMultivariate / aiDetectAnomalies calls, evaluates their SQL
 * arguments in chdb-wasm, executes Chronos-3 via the inference backend, and injects the exact
 * ClickHouse-typed tuple arrays back through chdb-wasm's in-memory virtual filesystem (`file(...)`).
 */

import type { AsyncChdb, AsyncChdbConnection } from "chdb-wasm";
import type { AnomalyPoint, ForecastPoint } from "./engine";

export const HELPERS_SQL = [
  `CREATE OR REPLACE FUNCTION aiForecastQuantile AS (prediction, level) ->
    arrayFirst(q -> abs(q.level - level) < 1e-12, prediction.quantiles).value
    + throwIf(NOT arrayExists(q -> abs(q.level - level) < 1e-12, prediction.quantiles),
        'Requested quantile is not available; inspect prediction.quantiles')`,
  `CREATE OR REPLACE FUNCTION aiForecastInterval AS (prediction, coverage) ->
    CAST(tuple(
        aiForecastQuantile(prediction, (1 - coverage) / 2)
            + throwIf(NOT isFinite(coverage) OR coverage <= 0 OR coverage >= 1,
                'Coverage must be finite and between zero and one'),
        aiForecastQuantile(prediction, (1 + coverage) / 2)
    ), 'Tuple(lower_bound Float64, upper_bound Float64)')`,
];

const UDF_TYPES = {
  aiForecast:
    "Array(Tuple(expected Float64, lower_bound Nullable(Float64), upper_bound Nullable(Float64), quantiles Array(Tuple(level Float64, value Float64))))",
  aiForecastMultivariate:
    "Array(Array(Tuple(expected Float64, lower_bound Float64, upper_bound Float64, quantiles Array(Tuple(level Float64, value Float64)))))",
  aiDetectAnomalies:
    "Array(Tuple(expected Nullable(Float64), lower_bound Nullable(Float64), upper_bound Nullable(Float64), anomaly_score Nullable(Float64), is_anomaly UInt8))",
} as const;

type UdfName = keyof typeof UDF_TYPES;
const UDF_NAMES: UdfName[] = ["aiForecastMultivariate", "aiForecast", "aiDetectAnomalies"];

export interface InferenceBridge {
  forecast(values: number[], horizon: number): Promise<ForecastPoint[]>;
  forecastMultivariate(
    targets: number[][],
    horizon: number,
    pastCovariates: number[][],
    futureCovariates: number[][],
  ): Promise<ForecastPoint[][]>;
  detectAnomalies(values: number[], optionsJson: string): Promise<AnomalyPoint[]>;
}

export interface ChartData {
  kind: "forecast" | "multivariate" | "anomalies";
  history: number[][];
  forecast?: ForecastPoint[][];
  anomalies?: AnomalyPoint[];
}

export interface StatementResult {
  sql: string;
  format: string;
  text: string;
  rowsRead: number;
  elapsedSeconds: number;
  inferenceMs: number;
  modelCalls: number;
  chart?: ChartData;
}

const encoder = new TextEncoder();

/** Split multi-statement SQL respecting strings and comments. */
export function splitSqlStatements(sql: string): string[] {
  const stmts: string[] = [];
  let start = 0;
  let i = 0;
  const n = sql.length;

  while (i < n) {
    const ch = sql[i];
    const next = sql[i + 1];
    if (ch === "-" && next === "-") {
      i += 2;
      while (i < n && sql[i] !== "\n") i++;
    } else if (ch === "/" && next === "*") {
      i += 2;
      while (i < n && !(sql[i] === "*" && sql[i + 1] === "/")) i++;
      i += 2;
    } else if (ch === "'" || ch === '"' || ch === "`") {
      const q = ch;
      i++;
      while (i < n) {
        if (sql[i] === "\\" && i + 1 < n) {
          i += 2;
        } else if (sql[i] === q) {
          if (sql[i + 1] === q) {
            i += 2;
          } else {
            i++;
            break;
          }
        } else {
          i++;
        }
      }
    } else if (ch === ";") {
      const piece = sql.slice(start, i).trim();
      if (stripComments(piece).length > 0) stmts.push(piece);
      i++;
      start = i;
    } else {
      i++;
    }
  }
  const tail = sql.slice(start).trim();
  if (stripComments(tail).length > 0) stmts.push(tail);
  return stmts;
}

function stripComments(sql: string): string {
  let out = "";
  let i = 0;
  const n = sql.length;
  while (i < n) {
    const ch = sql[i];
    const next = sql[i + 1];
    if (ch === "-" && next === "-") {
      i += 2;
      while (i < n && sql[i] !== "\n") i++;
    } else if (ch === "/" && next === "*") {
      i += 2;
      while (i < n && !(sql[i] === "*" && sql[i + 1] === "/")) i++;
      i += 2;
    } else if (ch === "'" || ch === '"' || ch === "`") {
      const q = ch;
      out += ch;
      i++;
      while (i < n) {
        out += sql[i];
        if (sql[i] === "\\" && i + 1 < n) {
          out += sql[i + 1];
          i += 2;
        } else if (sql[i] === q) {
          if (sql[i + 1] === q) {
            out += sql[i + 1];
            i += 2;
          } else {
            i++;
            break;
          }
        } else {
          i++;
        }
      }
    } else {
      out += ch;
      i++;
    }
  }
  return out.trim();
}

interface UdfCall {
  name: UdfName;
  start: number;
  end: number; // exclusive
  args: string[];
}

function isIdentChar(ch: string | undefined): boolean {
  return !!ch && /[A-Za-z0-9_]/.test(ch);
}

/** Find the first aiForecast / aiForecastMultivariate / aiDetectAnomalies call in SQL. */
function findFirstUdfCall(sql: string): UdfCall | null {
  let i = 0;
  const n = sql.length;

  while (i < n) {
    const ch = sql[i];
    const next = sql[i + 1];
    if (ch === "-" && next === "-") {
      i += 2;
      while (i < n && sql[i] !== "\n") i++;
      continue;
    }
    if (ch === "/" && next === "*") {
      i += 2;
      while (i < n && !(sql[i] === "*" && sql[i + 1] === "/")) i++;
      i += 2;
      continue;
    }
    if (ch === "'" || ch === '"' || ch === "`") {
      const q = ch;
      i++;
      while (i < n) {
        if (sql[i] === "\\" && i + 1 < n) i += 2;
        else if (sql[i] === q) {
          if (sql[i + 1] === q) i += 2;
          else {
            i++;
            break;
          }
        } else i++;
      }
      continue;
    }

    for (const name of UDF_NAMES) {
      if (
        sql.startsWith(name, i) &&
        !isIdentChar(sql[i - 1]) &&
        !isIdentChar(sql[i + name.length])
      ) {
        let j = i + name.length;
        while (j < n && /\s/.test(sql[j])) j++;
        if (sql[j] !== "(") continue;

        // Parse balanced argument list
        const args: string[] = [];
        let argStart = j + 1;
        let depth = 0;
        let k = j + 1;
        while (k < n) {
          const c = sql[k];
          const cNext = sql[k + 1];
          if (c === "-" && cNext === "-") {
            k += 2;
            while (k < n && sql[k] !== "\n") k++;
            continue;
          }
          if (c === "/" && cNext === "*") {
            k += 2;
            while (k < n && !(sql[k] === "*" && sql[k + 1] === "/")) k++;
            k += 2;
            continue;
          }
          if (c === "'" || c === '"' || c === "`") {
            const q = c;
            k++;
            while (k < n) {
              if (sql[k] === "\\" && k + 1 < n) k += 2;
              else if (sql[k] === q) {
                if (sql[k + 1] === q) k += 2;
                else {
                  k++;
                  break;
                }
              } else k++;
            }
            continue;
          }
          if (c === "(" || c === "[") {
            depth++;
          } else if (c === ")" || c === "]") {
            if (depth === 0 && c === ")") {
              args.push(sql.slice(argStart, k).trim());
              return { name, start: i, end: k + 1, args };
            }
            depth--;
          } else if (c === "," && depth === 0) {
            args.push(sql.slice(argStart, k).trim());
            argStart = k + 1;
          }
          k++;
        }
        throw new Error(`Unclosed parenthesis in ${name}(...)`);
      }
    }
    i++;
  }
  return null;
}

/** Extract optional trailing `FORMAT <Name>` clause so chdb-wasm receives it as the format param. */
function extractFormat(sql: string, defaultFormat: string): { cleanSql: string; format: string } {
  const m = sql.match(/\s+FORMAT\s+([A-Za-z0-9_]+)\s*$/i);
  if (m) {
    return {
      cleanSql: sql.slice(0, m.index).trim(),
      format: m[1],
    };
  }
  return { cleanSql: sql, format: defaultFormat };
}

/**
 * Find any top-level `WITH ...` prefix before `SELECT` (only when the UDF call occurs AFTER `SELECT`),
 * and any top-level `FROM ...` clause for table/group-by queries.
 */
function findTopLevelKeyword(sql: string, keyword: string, fromIdx = 0): number {
  let i = fromIdx;
  const n = sql.length;
  let depth = 0;
  const upper = sql.toUpperCase();
  const kw = keyword.toUpperCase();

  while (i < n) {
    const ch = sql[i];
    const next = sql[i + 1];
    if (ch === "-" && next === "-") {
      i += 2;
      while (i < n && sql[i] !== "\n") i++;
      continue;
    }
    if (ch === "/" && next === "*") {
      i += 2;
      while (i < n && !(sql[i] === "*" && sql[i + 1] === "/")) i++;
      i += 2;
      continue;
    }
    if (ch === "'" || ch === '"' || ch === "`") {
      const q = ch;
      i++;
      while (i < n) {
        if (sql[i] === "\\" && i + 1 < n) i += 2;
        else if (sql[i] === q) {
          if (sql[i + 1] === q) i += 2;
          else {
            i++;
            break;
          }
        } else i++;
      }
      continue;
    }
    if (ch === "(" || ch === "[") depth++;
    else if (ch === ")" || ch === "]") depth = Math.max(0, depth - 1);
    else if (
      depth === 0 &&
      upper.startsWith(kw, i) &&
      !isIdentChar(sql[i - 1]) &&
      !isIdentChar(sql[i + kw.length])
    ) {
      return i;
    }
    i++;
  }
  return -1;
}

export class ChdbTimeseriesRunner {
  private helpersRegistered = false;
  private fileCounter = 0;

  constructor(
    private readonly db: AsyncChdb,
    private readonly conn: AsyncChdbConnection,
    private readonly inference: InferenceBridge,
  ) {}

  async ensureHelpers(): Promise<void> {
    if (this.helpersRegistered) return;
    for (const stmt of HELPERS_SQL) {
      await this.conn.query(stmt, "TabSeparated");
    }
    this.helpersRegistered = true;
  }

  async executeScript(sqlScript: string, defaultFormat = "PrettyCompact"): Promise<StatementResult[]> {
    await this.ensureHelpers();
    const statements = splitSqlStatements(sqlScript);
    const results: StatementResult[] = [];
    for (const stmt of statements) {
      results.push(await this.executeStatement(stmt, defaultFormat));
    }
    return results;
  }

  private async evaluateArgs(
    args: string[],
    fullStmt: string,
    callStart: number,
  ): Promise<{ rows: Record<string, unknown>[]; isMultiRow: boolean }> {
    const selectList = args.map((expr, idx) => `(${expr}) AS _a${idx}`).join(", ");

    // Preserve any preceding WITH bindings so CTE/alias references in arguments resolve
    // (works both when the UDF call is after SELECT and when chained inside WITH).
    const selectIdx = findTopLevelKeyword(fullStmt, "SELECT");
    const withIdx = findTopLevelKeyword(fullStmt, "WITH");
    let withPrefix = "";
    if (withIdx >= 0 && selectIdx > withIdx) {
      if (callStart > selectIdx) {
        withPrefix = fullStmt.slice(withIdx, selectIdx).trim() + " ";
      } else if (callStart > withIdx) {
        // Find the last top-level comma between WITH and callStart
        let depth = 0;
        let lastComma = -1;
        for (let i = withIdx + 4; i < callStart; i++) {
          const c = fullStmt[i];
          if (c === "'" || c === '"' || c === "`") {
            const q = c;
            i++;
            while (i < callStart && fullStmt[i] !== q) {
              if (fullStmt[i] === "\\") i++;
              i++;
            }
          } else if (c === "(" || c === "[") depth++;
          else if (c === ")" || c === "]") depth = Math.max(0, depth - 1);
          else if (c === "," && depth === 0) lastComma = i;
        }
        if (lastComma > withIdx) {
          withPrefix = fullStmt.slice(withIdx, lastComma).trim() + " ";
        }
      }
    }

    const scalarSql = `${withPrefix}SELECT ${selectList}`;
    try {
      const res = await this.conn.query(scalarSql, "JSONEachRow");
      const lines = res
        .text()
        .trim()
        .split("\n")
        .filter((l) => l.trim().length > 0);
      return { rows: lines.map((l) => JSON.parse(l)), isMultiRow: false };
    } catch (err) {
      // Fallback for table queries like `SELECT id, aiForecast(groupArray(v), 4) FROM t GROUP BY id`
      const fromIdx = selectIdx >= 0 ? findTopLevelKeyword(fullStmt, "FROM", selectIdx) : -1;
      if (fromIdx < 0) throw err;
      const tail = fullStmt.slice(fromIdx);
      const tableSql = `${withPrefix}SELECT ${selectList} ${tail}`;
      const res = await this.conn.query(tableSql, "JSONEachRow");
      const lines = res
        .text()
        .trim()
        .split("\n")
        .filter((l) => l.trim().length > 0);
      return { rows: lines.map((l) => JSON.parse(l)), isMultiRow: true };
    }
  }

  private async runUdfRow(
    name: UdfName,
    row: Record<string, unknown>,
  ): Promise<{ result: unknown; chart: ChartData }> {
    if (name === "aiForecast") {
      const values = row._a0 as number[];
      const horizon = Number(row._a1);
      const result = await this.inference.forecast(values, horizon);
      return { result, chart: { kind: "forecast", history: [values], forecast: [result] } };
    }
    if (name === "aiForecastMultivariate") {
      const targets = row._a0 as number[][];
      const horizon = Number(row._a1);
      const pastCovs = row._a2 as number[][];
      const futureCovs = row._a3 as number[][];
      const result = await this.inference.forecastMultivariate(targets, horizon, pastCovs, futureCovs);
      return { result, chart: { kind: "multivariate", history: targets, forecast: result } };
    }
    if (name === "aiDetectAnomalies") {
      const values = row._a0 as number[];
      const optionsJson = String(row._a1);
      const result = await this.inference.detectAnomalies(values, optionsJson);
      return { result, chart: { kind: "anomalies", history: [values], anomalies: result } };
    }
    throw new Error(`Unsupported UDF: ${name}`);
  }

  async executeStatement(rawStmt: string, defaultFormat = "PrettyCompact"): Promise<StatementResult> {
    const { cleanSql: initialSql, format } = extractFormat(rawStmt, defaultFormat);
    let rewritten = initialSql;
    let inferenceMs = 0;
    let modelCalls = 0;
    let lastChart: ChartData | undefined;

    while (true) {
      const call = findFirstUdfCall(rewritten);
      if (!call) break;

      const expectedArity =
        call.name === "aiForecastMultivariate" ? 4 : 2;
      if (call.args.length !== expectedArity) {
        throw new Error(`${call.name} expects ${expectedArity} arguments, got ${call.args.length}`);
      }

      const { rows, isMultiRow } = await this.evaluateArgs(call.args, rewritten, call.start);
      const t0 = performance.now();
      const chType = UDF_TYPES[call.name];
      const fileId = this.fileCounter++;

      let replacement: string;
      if (!isMultiRow && rows.length === 1) {
        const { result, chart } = await this.runUdfRow(call.name, rows[0]);
        modelCalls++;
        lastChart = chart;
        const vfsPath = `/__ai_res_${fileId}.json`;
        await this.db.putFile(vfsPath, encoder.encode(JSON.stringify({ result }) + "\n"));
        replacement = `(SELECT result FROM file('${vfsPath}', 'JSONEachRow', 'result ${chType}'))`;
      } else {
        const allResults: unknown[] = [];
        for (const row of rows) {
          const { result, chart } = await this.runUdfRow(call.name, row);
          modelCalls++;
          lastChart = chart;
          allResults.push(result);
        }
        const vfsPath = `/__ai_rows_${fileId}.json`;
        await this.db.putFile(vfsPath, encoder.encode(JSON.stringify({ results: allResults }) + "\n"));
        replacement = `((SELECT results FROM file('${vfsPath}', 'JSONEachRow', 'results Array(${chType})'))[rowNumberInAllBlocks() + 1])`;
      }
      inferenceMs += performance.now() - t0;
      rewritten = rewritten.slice(0, call.start) + replacement + rewritten.slice(call.end);
    }

    const res = await this.conn.query(rewritten, format);
    return {
      sql: rawStmt,
      format,
      text: res.text(),
      rowsRead: res.rowsRead,
      elapsedSeconds: res.elapsedSeconds,
      inferenceMs,
      modelCalls,
      chart: lastChart,
    };
  }
}
