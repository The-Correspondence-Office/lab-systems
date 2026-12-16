import { defineConfig } from "vite";
import { svelte } from "@sveltejs/vite-plugin-svelte";

// `npm run dev` serves the app and forwards API calls to a local labd (see deploy/workers.dev.toml).
const labd = process.env.LABD_URL ?? "http://127.0.0.1:7861";

export default defineConfig(({ mode }) => ({
  plugins: [svelte()],
  // DOM integration tests must use Svelte's client lifecycle (mount/onMount).
  ...(mode === "test" ? { resolve: { conditions: ["browser"] } } : {}),
  build: {
    outDir: "../backend/internal/web/dist", // embedded into the labd binary
    emptyOutDir: true,
  },
  server: {
    proxy: Object.fromEntries(["/api", "/media", "/thumbs"].map((path) => [path, { target: labd, changeOrigin: false }])),
  },
  test: {
    include: ["src/**/*.test.ts"],
  },
}));
