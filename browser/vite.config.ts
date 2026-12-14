import fs from "node:fs";
import path from "node:path";
import { defineConfig, type Plugin } from "vite";

function serveStaticAssets(): Plugin {
  const mounts: Record<string, string> = {
    "/chdb/": path.resolve(__dirname, "node_modules/chdb-wasm/dist"),
    "/ort/": path.resolve(__dirname, "node_modules/onnxruntime-web/dist"),
  };
  const mimeTypes: Record<string, string> = {
    ".wasm": "application/wasm",
    ".mjs": "application/javascript; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".map": "application/json; charset=utf-8",
  };

  return {
    name: "serve-wasm-assets",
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
  };
}

export default defineConfig({
  plugins: [serveStaticAssets()],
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
