import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { defineConfig, type Plugin } from "vite";

function readPkgVersion(pkgJsonPath: string): string {
  try {
    return String(JSON.parse(fs.readFileSync(pkgJsonPath, "utf8")).version || "0");
  } catch {
    return "0";
  }
}

const CHDB_VERSION = readPkgVersion(path.resolve(__dirname, "node_modules/chdb-wasm/package.json"));
const ORT_VERSION = readPkgVersion(path.resolve(__dirname, "node_modules/onnxruntime-web/package.json"));

function copyFileEnsured(src: string, dst: string) {
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  fs.copyFileSync(src, dst);
}

function gzipFileEnsured(src: string, dst: string) {
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  const raw = fs.readFileSync(src);
  const gz = zlib.gzipSync(raw, { level: 6 });
  fs.writeFileSync(dst, gz);
}

/**
 * Patch chdb-wasm's worker.js to:
 *  1) Check/store the fetched .wasm / .wasm.gz in browser Cache Storage (`chdb-chronos3-assets-chdb-<ver>`)
 *  2) Transparently gunzip `.wasm.gz` via DecompressionStream('gzip')
 */
function buildPatchedChdbWorker(rawWorkerSrc: string, chdbVersion: string): string {
  const fnStart = "async function fetchWithProgress(url, id) {";
  const fnEnd = "async function init(payload, id) {";
  const startIdx = rawWorkerSrc.indexOf(fnStart);
  const endIdx = rawWorkerSrc.indexOf(fnEnd);
  if (startIdx < 0 || endIdx < 0 || endIdx <= startIdx) {
    throw new Error("Unexpected chdb-wasm worker.js layout; cannot inject Cache API + gzip support");
  }

  const replacement = `const CHDB_CACHE_NAME = ${JSON.stringify(`chdb-chronos3-assets-chdb-${chdbVersion}`)};
async function maybeGunzip(bytes, url) {
    if (url.endsWith('.gz') && typeof DecompressionStream !== 'undefined') {
        const ds = new DecompressionStream('gzip');
        const decompressed = new Response(new Blob([bytes]).stream().pipeThrough(ds));
        return new Uint8Array(await decompressed.arrayBuffer());
    }
    return bytes;
}
async function fetchWithProgress(url, id) {
    if (typeof fetch === 'undefined')
        return null;
    if (typeof caches !== 'undefined') {
        try {
            const cache = await caches.open(CHDB_CACHE_NAME);
            const hit = await cache.match(url);
            if (hit) {
                const raw = new Uint8Array(await hit.arrayBuffer());
                post({ id, event: 'progress', loaded: raw.byteLength, total: raw.byteLength });
                return maybeGunzip(raw, url);
            }
        } catch {}
    }
    const resp = await fetch(url);
    if (!resp.ok)
        throw new Error(\`failed to fetch wasm module \${url}: HTTP \${resp.status} \${resp.statusText}\`);
    let out;
    if (!resp.body) {
        out = new Uint8Array(await resp.arrayBuffer());
    } else {
        const total = Number(resp.headers.get('content-length') || 0);
        const reader = resp.body.getReader();
        const chunks = [];
        let loaded = 0;
        for (;;) {
            const { done, value } = await reader.read();
            if (done)
                break;
            chunks.push(value);
            loaded += value.length;
            post({ id, event: 'progress', loaded, total });
        }
        out = new Uint8Array(loaded);
        let off = 0;
        for (const c of chunks) {
            out.set(c, off);
            off += c.length;
        }
    }
    if (typeof caches !== 'undefined') {
        try {
            const cache = await caches.open(CHDB_CACHE_NAME);
            const headers = new Headers({
                'Content-Type': resp.headers.get('content-type') || 'application/octet-stream',
                'Content-Length': String(out.byteLength),
            });
            await cache.put(url, new Response(out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength), { headers }));
        } catch {}
    }
    return maybeGunzip(out, url);
}
`;
  return rawWorkerSrc.slice(0, startIdx) + replacement + rawWorkerSrc.slice(endIdx);
}

function wasmAssetsPlugin(): Plugin {
  const chdbDir = path.resolve(__dirname, "node_modules/chdb-wasm/dist");
  const ortDir = path.resolve(__dirname, "node_modules/onnxruntime-web/dist");
  const base = (process.env.VITE_BASE || "/").replace(/\/?$/, "/");
  const threadsPref = process.env.VITE_CHDB_THREADS || "auto";
  const gzipWasm = process.env.VITE_CHDB_GZIP !== "false";

  const mounts: Record<string, string> = {
    [`${base}chdb/`]: chdbDir,
    [`${base}ort/`]: ortDir,
    "/chdb/": chdbDir,
    "/ort/": ortDir,
  };
  const mimeTypes: Record<string, string> = {
    ".wasm": "application/wasm",
    ".gz": "application/octet-stream",
    ".mjs": "application/javascript; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".map": "application/json; charset=utf-8",
  };

  let outDir = path.resolve(__dirname, "dist");

  return {
    name: "wasm-static-assets",
    configResolved(cfg) {
      outDir = path.resolve(cfg.root, cfg.build.outDir);
    },
    configureServer(server) {
      const patchedDevWorker = buildPatchedChdbWorker(
        fs.readFileSync(path.join(chdbDir, "worker.js"), "utf8"),
        CHDB_VERSION,
      );
      server.middlewares.use((req, res, next) => {
        const rawUrl = (req.url || "").split("?")[0];
        if (rawUrl === "/chdb/worker.js" || rawUrl === `${base}chdb/worker.js`) {
          const buf = Buffer.from(patchedDevWorker, "utf8");
          res.setHeader("Content-Type", "application/javascript; charset=utf-8");
          res.setHeader("Content-Length", String(buf.byteLength));
          res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
          res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
          res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
          res.end(buf);
          return;
        }
        for (const [prefix, dir] of Object.entries(mounts)) {
          if (rawUrl.startsWith(prefix)) {
            const rel = rawUrl.slice(prefix.length);
            const full = path.resolve(dir, rel);
            if (!full.startsWith(dir) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
              continue;
            }
            const ext = path.extname(full);
            const stat = fs.statSync(full);
            res.setHeader("Content-Type", mimeTypes[ext] || "application/octet-stream");
            res.setHeader("Content-Length", String(stat.size));
            res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
            res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
            res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
            fs.createReadStream(full).pipe(res);
            return;
          }
        }
        next();
      });
    },
    closeBundle() {
      // 1. Copy chdb-wasm JS runtime + Cache API / gzip-aware worker into dist/chdb/
      const chdbOut = path.join(outDir, "chdb");
      for (const f of ["bindings.js", "protocol.js", "status.js", "workers.js"]) {
        const src = path.join(chdbDir, f);
        if (fs.existsSync(src)) copyFileEnsured(src, path.join(chdbOut, f));
      }

      const patchedWorker = buildPatchedChdbWorker(
        fs.readFileSync(path.join(chdbDir, "worker.js"), "utf8"),
        CHDB_VERSION,
      );
      fs.mkdirSync(chdbOut, { recursive: true });
      fs.writeFileSync(path.join(chdbOut, "worker.js"), patchedWorker);

      // Always ship single-threaded (st) bundle (works on GitHub Pages without COOP/COEP headers)
      copyFileEnsured(path.join(chdbDir, "st/chdb.mjs"), path.join(chdbOut, "st/chdb.mjs"));
      if (gzipWasm) {
        gzipFileEnsured(path.join(chdbDir, "st/chdb.wasm"), path.join(chdbOut, "st/chdb.wasm.gz"));
      } else {
        copyFileEnsured(path.join(chdbDir, "st/chdb.wasm"), path.join(chdbOut, "st/chdb.wasm"));
      }

      // Include multi-threaded (mt) bundle unless VITE_CHDB_THREADS=st
      if (threadsPref !== "st") {
        copyFileEnsured(path.join(chdbDir, "chdb.mjs"), path.join(chdbOut, "chdb.mjs"));
        if (gzipWasm) {
          gzipFileEnsured(path.join(chdbDir, "chdb.wasm"), path.join(chdbOut, "chdb.wasm.gz"));
        } else {
          copyFileEnsured(path.join(chdbDir, "chdb.wasm"), path.join(chdbOut, "chdb.wasm"));
        }
      }

      // 2. Copy onnxruntime-web JSEP runtime into dist/ort/ (gzipped in prod -> ~7 MB vs 28 MB!)
      const ortOut = path.join(outDir, "ort");
      copyFileEnsured(
        path.join(ortDir, "ort-wasm-simd-threaded.jsep.mjs"),
        path.join(ortOut, "ort-wasm-simd-threaded.jsep.mjs"),
      );
      if (gzipWasm) {
        gzipFileEnsured(
          path.join(ortDir, "ort-wasm-simd-threaded.jsep.wasm"),
          path.join(ortOut, "ort-wasm-simd-threaded.jsep.wasm.gz"),
        );
      } else {
        copyFileEnsured(
          path.join(ortDir, "ort-wasm-simd-threaded.jsep.wasm"),
          path.join(ortOut, "ort-wasm-simd-threaded.jsep.wasm"),
        );
      }

      // Remove unused Vite-emitted duplicate ort wasm from dist/assets/
      const assetsDir = path.join(outDir, "assets");
      if (fs.existsSync(assetsDir)) {
        for (const f of fs.readdirSync(assetsDir)) {
          if (f.startsWith("ort-wasm-") && f.endsWith(".wasm")) {
            fs.unlinkSync(path.join(assetsDir, f));
          }
        }
      }

      // 3. GitHub Pages SPA fallback (404.html) + .nojekyll
      const indexHtml = path.join(outDir, "index.html");
      if (fs.existsSync(indexHtml)) {
        fs.copyFileSync(indexHtml, path.join(outDir, "404.html"));
      }
      fs.writeFileSync(path.join(outDir, ".nojekyll"), "");
    },
  };
}

export default defineConfig({
  base: process.env.VITE_BASE || "/",
  define: {
    __CHDB_VERSION__: JSON.stringify(CHDB_VERSION),
    __ORT_VERSION__: JSON.stringify(ORT_VERSION),
  },
  plugins: [wasmAssetsPlugin()],
  server: {
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    },
  },
  preview: {
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    },
  },
  worker: {
    format: "es",
  },
  optimizeDeps: {
    exclude: ["chdb-wasm", "onnxruntime-web"],
  },
});
