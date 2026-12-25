import { defineConfig } from 'vite';

// scripts/live_server.py simulates laps for the page during development.
export default defineConfig({ server: { proxy: { '/api': 'http://127.0.0.1:8765' } } });
