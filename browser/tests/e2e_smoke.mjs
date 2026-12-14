#!/usr/bin/env node
/**
 * End-to-end smoke test running the REAL browser stack (chdb-wasm + onnxruntime-web WASM +
 * Chronos-3-tiny ONNX + sqlOrchestrator) against:
 *   1. Official ../tests/smoke.sql (all 6 assertions must print 0)
 *   2. Official ../examples/forecast.sql, multivariate.sql, anomalies.sql
 *   3. Multi-row ClickHouse Memory table + GROUP BY + aiForecast
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { AsyncChdb } from "chdb-wasm";
import * as ort from "onnxruntime-web";
import { createServer } from "vite";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const browserRoot = path.resolve(__dirname, "..");
const repoRoot = path.resolve(browserRoot, "..");

async function main() {
  const vite = await createServer({
    root: browserRoot,
    server: { middlewareMode: true },
    appType: "custom",
    logLevel: "error",
  });

  const { Chronos3Forecaster } = await vite.ssrLoadModule("/src/chronos3.ts");
  const { BrowserTimeseriesEngine } = await vite.ssrLoadModule("/src/engine.ts");
  const { ChdbTimeseriesRunner } = await vite.ssrLoadModule("/src/sqlOrchestrator.ts");

  // 1. Load Chronos-3-tiny ONNX via onnxruntime-web (WASM CPU backend)
  const modelDir = path.join(browserRoot, "public/models/chronos-3-tiny");
  const cfg = JSON.parse(fs.readFileSync(path.join(modelDir, "config.json"), "utf8"));
  const modelBytes = fs.readFileSync(path.join(modelDir, "model.onnx"));

  ort.env.wasm.numThreads = 1;
  console.log("Loading Chronos-3-tiny ONNX in onnxruntime-web (WASM)...");
  const tLoad = performance.now();
  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ["wasm"],
  });
  console.log(`Chronos-3 ONNX loaded in ${(performance.now() - tLoad).toFixed(0)} ms`);

  const runnerAdapter = {
    async run(feeds) {
      const ortFeeds = {};
      for (const [k, v] of Object.entries(feeds)) {
        ortFeeds[k] = new ort.Tensor(v.type, v.data, v.dims);
      }
      const out = await session.run(ortFeeds);
      const mapped = {};
      for (const [k, t] of Object.entries(out)) {
        mapped[k] = { data: t.data, dims: t.dims };
      }
      return mapped;
    },
  };

  const forecaster = new Chronos3Forecaster(runnerAdapter, cfg);
  const engine = new BrowserTimeseriesEngine(forecaster);

  // 2. Boot chdb-wasm (ClickHouse in WebAssembly)
  console.log("Booting chdb-wasm...");
  const db = await AsyncChdb.create({
    moduleUrl: path.join(browserRoot, "node_modules/chdb-wasm/dist/st/chdb.mjs"),
  });
  const conn = await db.connect();
  const version = (await conn.query("SELECT version()", "TabSeparated")).text().trim();
  console.log(`chdb-wasm ready: ClickHouse v${version}`);

  const sqlRunner = new ChdbTimeseriesRunner(db, conn, engine);

  try {
    // 3. Run ALL 6 official tests/smoke.sql assertions verbatim!
    console.log("\n=== Running ../tests/smoke.sql (6 assertions) ===");
    const smokeSql = fs.readFileSync(path.join(repoRoot, "tests/smoke.sql"), "utf8");
    const smokeResults = await sqlRunner.executeScript(smokeSql, "TabSeparated");
    assert.equal(smokeResults.length, 6, "Expected 6 assertions in tests/smoke.sql");
    smokeResults.forEach((r, idx) => {
      const out = r.text.trim();
      console.log(`  Assertion ${idx + 1}: output=${JSON.stringify(out)} (inference ${r.inferenceMs.toFixed(0)} ms)`);
      assert.equal(out, "0", `Smoke assertion ${idx + 1} failed with output: ${out}`);
    });

    // 4. Run official examples/*.sql verbatim!
    for (const file of ["examples/forecast.sql", "examples/multivariate.sql", "examples/anomalies.sql"]) {
      console.log(`\n=== Running ../${file} ===`);
      const sql = fs.readFileSync(path.join(repoRoot, file), "utf8");
      const res = await sqlRunner.executeScript(sql, "PrettyCompact");
      assert.equal(res.length, 1);
      const preview = res[0].text.trim();
      console.log(`  format=${res[0].format}, rows=${res[0].rowsRead}, inference=${res[0].inferenceMs.toFixed(0)} ms`);
      console.log(preview.length > 420 ? preview.slice(0, 420) + " ..." : preview);
      assert.ok(preview.length > 0, `Empty output for ${file}`);
    }

    // 5. Test multi-row ClickHouse table + GROUP BY + aiForecast!
    console.log("\n=== Running multi-row ClickHouse Memory table + GROUP BY ===");
    const tableSql = `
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
          arrayMap(p -> round(p.expected, 2), aiForecast(values, toUInt32(4))) AS fc
      FROM ordered
      ORDER BY series
      FORMAT JSONEachRow;
    `;
    const tableRes = await sqlRunner.executeScript(tableSql, "PrettyCompact");
    const lastRes = tableRes[tableRes.length - 1];
    const parsedRows = lastRes.text
      .trim()
      .split("\n")
      .map((l) => JSON.parse(l));
    console.log("  Rows:", parsedRows);
    assert.equal(parsedRows.length, 2);
    assert.equal(parsedRows[0].series, "cpu_load");
    assert.equal(parsedRows[0].fc.length, 4);
    assert.equal(parsedRows[1].series, "mem_gb");
    assert.equal(parsedRows[1].fc.length, 4);

    console.log("\nALL E2E CHECKS PASSED!");
  } finally {
    await conn.close();
    await db.terminate();
    await vite.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
