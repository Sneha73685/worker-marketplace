import { fileURLToPath } from 'node:url'
import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'

// https://vite.dev/config/
export default defineConfig(({ command, mode }) => {
  // frontend/, not process.cwd(): `vite --config frontend/vite.config.ts`
  // from the repository root must still serve frontend/ and read its .env.
  const root = fileURLToPath(new URL('.', import.meta.url))
  // The marketplace API (POST/PATCH under /api/marketplace) is reached
  // same-origin through this proxy; the demo backend sends no CORS headers
  // for /api/marketplace. Vite's own CORS is off (`cors: false` below):
  // its default would let other localhost origins read, and POST through,
  // this proxy. The research views keep calling VITE_DEMO_API_BASE directly
  // (GET only, with the backend's `Access-Control-Allow-Origin: *`).
  const target = loadEnv(mode, root, 'VITE_')['VITE_DEMO_API_BASE']?.replace(/\/+$/, '')
  // `command` is 'serve' for both `vite` and `vite preview`. Without a target
  // the proxy would vanish and /api/marketplace would get the SPA's HTML.
  if (command === 'serve' && !target) {
    throw new Error('VITE_DEMO_API_BASE is not set (see frontend/.env), so /api/marketplace cannot be proxied to the backend.')
  }
  const proxy = target ? { '/api/marketplace': { target, changeOrigin: true } } : undefined
  return {
    root,
    plugins: [react()],
    server: { proxy, cors: false },
    preview: { proxy, cors: false },
  }
})
