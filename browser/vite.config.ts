import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { defineConfig, type Plugin } from "vite";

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
      server.middlewares.use((req, res, next) => {
        const rawUrl = (req.url || "").split("?")[0];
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
      // 1. Copy chdb-wasm JS runtime + gzip-aware worker into dist/chdb/
      const chdbOut = path.join(outDir, "chdb");
      for (const f of ["bindings.js", "protocol.js", "status.js", "workers.js"]) {
        const src = path.join(chdbDir, f);
        if (fs.existsSync(src)) copyFileEnsured(src, path.join(chdbOut, f));
      }

      // Patch worker.js so .wasm.gz is transparently decompressed via DecompressionStream('gzip')
      const workerSrc = fs.readFileSync(path.join(chdbDir, "worker.js"), "utf8");
      const marker = "    return out;\n}";
      if (!workerSrc.includes(marker)) {
        throw new Error("Unexpected chdb-wasm worker.js layout; cannot inject .wasm.gz decompression");
      }
      const patchedWorker = workerSrc.replace(
        marker,
        `    if (url.endsWith('.gz') && typeof DecompressionStream !== 'undefined') {\n` +
          `        const ds = new DecompressionStream('gzip');\n` +
          `        const decompressed = new Response(new Blob([out]).stream().pipeThrough(ds));\n` +
          `        return new Uint8Array(await decompressed.arrayBuffer());\n` +
          `    }\n` +
          `    return out;\n}`,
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

      // Include multi-threaded (mt) bundle unless VITE_CHDB_THREADS=st (saves ~29 MB on GH Pages)
      if (threadsPref !== "st") {
        copyFileEnsured(path.join(chdbDir, "chdb.mjs"), path.join(chdbOut, "chdb.mjs"));
        if (gzipWasm) {
          gzipFileEnsured(path.join(chdbDir, "chdb.wasm"), path.join(chdbOut, "chdb.wasm.gz"));
        } else {
          copyFileEnsured(path.join(chdbDir, "chdb.wasm"), path.join(chdbOut, "chdb.wasm"));
        }
      }

      // 2. Copy onnxruntime-web WASM/JSEP runtime into dist/ort/
      const ortOut = path.join(outDir, "ort");
      for (const f of [
        "ort-wasm-simd-threaded.jsep.mjs",
        "ort-wasm-simd-threaded.jsep.wasm",
        "ort-wasm-simd-threaded.mjs",
        "ort-wasm-simd-threaded.wasm",
      ]) {
        const src = path.join(ortDir, f);
        if (fs.existsSync(src)) copyFileEnsured(src, path.join(ortOut, f));
      }

      // Remove unused Vite-emitted duplicate ort wasm from dist/assets/ (ORT loads from dist/ort/)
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
