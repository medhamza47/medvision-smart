import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// En développement (npm run dev), Vite relaie /api vers la passerelle (GATEWAY_URL, défaut http://localhost:8080).
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { '/api': process.env.GATEWAY_URL ?? 'http://localhost:8080' } },
});
