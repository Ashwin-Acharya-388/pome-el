import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Built files are served by FastAPI (asi_shapes.api) from src/asi_shapes/web_app/.
export default defineConfig({
  plugins: [react()],
  base: "/",
  build: { outDir: "../src/asi_shapes/web_app", emptyOutDir: true, chunkSizeWarningLimit: 900 },
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
});
