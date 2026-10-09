import { defineConfig } from 'vitest/config'

// Unit tests for pure frontend logic (no DOM, no backend). Kept separate
// from vite.config.ts, which requires VITE_DEMO_API_BASE for its proxy.
export default defineConfig({
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts'],
  },
})
