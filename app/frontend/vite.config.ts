import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The frontend talks to the FastAPI backend through /api, proxied here, so the
// browser never needs CORS. API_TARGET points it at another backend (used to
// screenshot the empty-graph state against a throwaway Neo4j).
const target = process.env.API_TARGET ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    // IPv4 loopback: DEMO.md and the screenshot scripts use http://127.0.0.1:5173
    // (Vite's default "localhost" bound only [::1] on this Mac, Dec 6).
    host: "127.0.0.1",
    port: Number(process.env.PORT ?? 5173),
    strictPort: true,
    proxy: {
      "/api": { target, changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, "") },
    },
  },
});
