/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Base URL of demo/app.py, e.g. http://localhost:8000. Unset → live data is reported unavailable. */
  readonly VITE_DEMO_API_BASE?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
