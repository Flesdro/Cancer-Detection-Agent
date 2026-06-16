import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
// 开发期把 /api 代理到 FastAPI 后端（:8000），避免跨域并模拟同源部署。
export default defineConfig({
    plugins: [react()],
    server: {
        port: 5173,
        proxy: {
            '/api': { target: 'http://localhost:8000', changeOrigin: true },
        },
    },
});
