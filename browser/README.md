# In-Browser ClickHouse (`chdb-wasm`) + Chronos-3

Run ClickHouse SQL and Amazon Chronos-3 zero-shot forecasting, multivariate forecasting with covariates, and causal anomaly detection **100% client-side in the browser** — no Docker, no Python server, no backend.

## Architecture

```text
Browser SQL Editor
  │
  ├─► chdb-wasm (Web Worker, ClickHouse in WASM64 — mt or st)
  │     • Runs SQL, tables, aggregations, and native helpers.sql
  │       (aiForecastQuantile, aiForecastInterval)
  │     • Exchanges typed predictions via in-memory virtual FS (`file(...)`)
  │
  └─► Chronos-3 ONNX Worker (onnxruntime-web — WebGPU primary, WASM CPU fallback)
        • Exported numerical core of amazon/chronos-3-tiny (16.1M params, 30.9 MiB FP16 weights)
        • TypeScript port of Chronos-3 preprocessing/upsampling/quantiles + server/engine.py
```

## Setup & Run

1. **Export Chronos-3 to ONNX** (from the repo root, using the existing `uv` environment):

   ```sh
   uv run --frozen --with onnx --with onnxruntime --with onnxscript \
     python browser/scripts/export_chronos3_onnx.py \
     --model amazon/chronos-3-tiny \
     --quantize fp16
   ```

   This writes `browser/public/models/chronos-3-tiny/{model.onnx,config.json}` (~30.9 MiB) and verifies numerical parity against PyTorch `Chronos3Pipeline.predict`.
   You can also export `amazon/chronos-3-mini` or `amazon/chronos-3-small` by changing `--model` and `--out-dir`.

2. **Install dependencies and start the browser app:**

   ```sh
   cd browser
   npm install
   npm run dev
   ```

   Open the printed localhost URL in Chrome or Firefox (COOP/COEP headers are configured automatically in `vite.config.ts` so `chdb-wasm` uses its multi-threaded `mt` bundle):
   - **`/`** — **SQL Workbench** (interactive ClickHouse SQL + presets + **SQL Data** spreadsheet tab)
   - **`/studio`** — **Guided Studio (No SQL)** (drag-and-drop CSV upload or built-in sample datasets, automatic column/covariate detection, data-driven defaults with tooltips, charts, and CSV export)

3. **Run the end-to-end test suite** (runs all 6 official `tests/smoke.sql` assertions, `examples/*.sql`, and a multi-row `Memory` table + `GROUP BY` query):

   ```sh
   cd browser
   npm run test:e2e
   ```

## Static Hosting on GitHub Pages

This app builds into a completely self-contained static site (`browser/dist/`) with **zero backend**, **no Git LFS**, and **no external buckets required**:

- **GitHub Actions workflow:** [.github/workflows/pages.yaml](../.github/workflows/pages.yaml) exports `amazon/chronos-3-tiny` to ONNX, builds `browser/dist/` with `VITE_CHDB_THREADS=st` and `VITE_CHDB_GZIP=true`, and deploys via `actions/deploy-pages`.
- **Enable once in GitHub:** **Settings → Pages → Build and deployment → Source: GitHub Actions**, then trigger **Deploy Browser App to GitHub Pages** (or push to `main`).
- **How it fits GitHub Pages cleanly:**
  - `st/chdb.wasm` (151 MB raw → **28 MB `chdb.wasm.gz`**) and `ort-wasm-simd-threaded.jsep.wasm` (28 MB raw → **~7 MB `.wasm.gz`**) are gzipped at build time and transparently decompressed in Web Workers via native `DecompressionStream('gzip')` — no single file exceeds ~31 MB and total `dist/` is **~67 MB**.
  - All three large binaries (`chdb.wasm.gz`, `model.onnx`, and `ort-wasm-simd-threaded.jsep.wasm.gz`) are automatically persisted in browser **Cache Storage** (keyed by package versions and model checkpoint revision) so repeat visits load from local disk with zero re-downloads; a **Cached · Clear** button in the header lets users clear cached assets anytime.
  - Plain GitHub Pages doesn't send COOP/COEP headers, so `chdb-wasm` runs its single-threaded (`st`) bundle automatically while Chronos-3 still uses **WebGPU** (or single-threaded WASM fallback).
  - `dist/404.html` mirrors `dist/index.html` and all routes/assets use Vite's `BASE_URL` so direct visits and refreshes on `/<repo>/studio` work out of the box.

To test the exact GitHub Pages build locally:

```sh
cd browser
VITE_BASE=/clickhouse-timeseries-ai/ VITE_CHDB_THREADS=st npm run build
```

## Notes & Limitations

- `chdb-wasm` requires WebAssembly Memory64 (`WASM_BIGINT` + native exceptions): recent Chrome/Firefox, or Node ≥ 23.
- Because `chdb-wasm` cannot spawn OS subprocesses (`executable_pool` UDFs), `src/sqlOrchestrator.ts` intercepts `aiForecast`, `aiForecastMultivariate`, and `aiDetectAnomalies` calls, evaluates their SQL arguments in `chdb-wasm`, runs Chronos-3 in the ONNX worker, and injects the typed ClickHouse tuple arrays back via `db.putFile(...)` + `file(...)`.
- `aiForecastQuantile` and `aiForecastInterval` from `clickhouse/helpers.sql` run natively inside `chdb-wasm` without rewriting.
