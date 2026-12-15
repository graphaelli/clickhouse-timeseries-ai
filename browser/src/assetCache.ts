/**
 * Client-side Cache Storage API helper for large static assets (.onnx, .wasm, .wasm.gz).
 *
 * Unlike the browser's HTTP cache (which routinely evicts >25 MB entries and obeys
 * GitHub Pages' 10-minute max-age), Cache Storage persists gigabytes across reloads
 * and works cleanly on static hosts without custom HTTP headers.
 */

export const CACHE_PREFIX = "chdb-chronos3-assets-";

export interface CachedFetchResult {
  buffer: ArrayBuffer;
  fromCache: boolean;
}

export function isCacheApiAvailable(): boolean {
  return typeof caches !== "undefined";
}

/** Delete older versions of our asset cache while keeping any cache names in `keep`. */
export async function pruneOldCaches(keep: Set<string>): Promise<void> {
  if (!isCacheApiAvailable()) return;
  try {
    const keys = await caches.keys();
    await Promise.all(
      keys
        .filter((k) => k.startsWith(CACHE_PREFIX) && !keep.has(k))
        .map((k) => caches.delete(k)),
    );
  } catch {
    // Ignore storage errors (e.g. private browsing restrictions)
  }
}

/** Clear all cached chDB/Chronos-3/ORT binary assets and return number of caches removed. */
export async function clearAllAssetCaches(): Promise<number> {
  if (!isCacheApiAvailable()) return 0;
  const keys = await caches.keys();
  const mine = keys.filter((k) => k.startsWith(CACHE_PREFIX));
  await Promise.all(mine.map((k) => caches.delete(k)));
  return mine.length;
}

/** Estimate total bytes currently stored across our asset caches. */
export async function getAssetCacheStats(): Promise<{ entries: number; bytes: number }> {
  if (!isCacheApiAvailable()) return { entries: 0, bytes: 0 };
  try {
    const keys = (await caches.keys()).filter((k) => k.startsWith(CACHE_PREFIX));
    let entries = 0;
    let bytes = 0;
    for (const k of keys) {
      const cache = await caches.open(k);
      const reqs = await cache.keys();
      for (const req of reqs) {
        const res = await cache.match(req);
        if (!res) continue;
        entries++;
        const len = Number(res.headers.get("content-length") || 0);
        if (len > 0) {
          bytes += len;
        } else {
          const buf = await res.clone().arrayBuffer();
          bytes += buf.byteLength;
        }
      }
    }
    return { entries, bytes };
  } catch {
    return { entries: 0, bytes: 0 };
  }
}

async function maybeGunzip(buf: ArrayBuffer, url: string): Promise<ArrayBuffer> {
  if (!url.endsWith(".gz") || typeof DecompressionStream === "undefined") {
    return buf;
  }
  const ds = new DecompressionStream("gzip");
  const decompressed = new Response(new Blob([buf]).stream().pipeThrough(ds));
  return decompressed.arrayBuffer();
}

/**
 * Fetch a binary asset with Cache API persistence and streaming download progress.
 * Transparently gunzips `.gz` URLs after caching the compact compressed bytes.
 */
export async function fetchCachedBinary(
  url: string,
  cacheName: string,
  onProgress?: (loaded: number, total: number) => void,
): Promise<CachedFetchResult> {
  if (isCacheApiAvailable()) {
    try {
      const cache = await caches.open(cacheName);
      const hit = await cache.match(url);
      if (hit) {
        const raw = await hit.arrayBuffer();
        onProgress?.(raw.byteLength, raw.byteLength);
        return { buffer: await maybeGunzip(raw, url), fromCache: true };
      }
    } catch {
      // Fall through to network fetch if Cache API is restricted
    }
  }

  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch ${url}: ${res.status} ${res.statusText}`);
  }
  const total = Number(res.headers.get("content-length") || 0);
  let rawBytes: Uint8Array;
  if (!res.body || !total) {
    rawBytes = new Uint8Array(await res.arrayBuffer());
    onProgress?.(rawBytes.byteLength, rawBytes.byteLength);
  } else {
    const reader = res.body.getReader();
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      onProgress?.(loaded, total);
    }
    rawBytes = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) {
      rawBytes.set(c, offset);
      offset += c.byteLength;
    }
  }

  const ab = new ArrayBuffer(rawBytes.byteLength);
  new Uint8Array(ab).set(rawBytes);

  // Persist the raw (possibly .gz) bytes in Cache Storage for instant repeat loads
  if (isCacheApiAvailable()) {
    try {
      const cache = await caches.open(cacheName);
      const headers = new Headers({
        "Content-Type": res.headers.get("content-type") || "application/octet-stream",
        "Content-Length": String(ab.byteLength),
      });
      await cache.put(url, new Response(ab.slice(0), { headers }));
    } catch {
      // Ignore quota errors; app still works from memory
    }
  }

  return { buffer: await maybeGunzip(ab, url), fromCache: false };
}
