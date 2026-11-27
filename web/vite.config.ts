import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run build` writes into the Python package, so `uv sync` users get the UI without Node.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../src/mmrag/api/static", emptyOutDir: true },
  server: { proxy: { "/api": "http://127.0.0.1:8765" } },
});
