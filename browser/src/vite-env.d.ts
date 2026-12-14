/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_BASE?: string;
  readonly VITE_CHDB_BASE_URL?: string;
  readonly VITE_MODEL_BASE_URL?: string;
  readonly VITE_ORT_BASE_URL?: string;
  readonly VITE_CHDB_THREADS?: "auto" | "mt" | "st";
  readonly VITE_CHDB_GZIP?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
