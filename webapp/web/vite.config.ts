import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev mode proxies /api to the FastAPI server; the production build is served
// BY the FastAPI server itself (single port, no CORS).
export default defineConfig({
  plugins: [react()],
  build: { outDir: "dist" },
  server: {
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:8400" },
  },
});
