import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

/** Dev server proxy so `/api` hits the FastAPI process on the same path as production. */
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        secure: false,
      },
    },
  },
})
