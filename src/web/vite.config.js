import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The dev server proxies /search to the FastAPI app, so no CORS setup is needed.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/search": "http://127.0.0.1:8000",
    },
  },
});
