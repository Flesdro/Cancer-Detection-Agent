/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      spacing: { '4.5': '1.125rem', '5.5': '1.375rem' },
      colors: {
        bg: '#070b16',
        bgSoft: '#0d1426',
        panel: '#101a30',
        panel2: '#16223d',
        line: '#22304f',
        ink: '#eaf0fb',
        muted: '#93a3c4',
        faint: '#5e6f92',
        teal: '#2fe0c5',
        cyan: '#38bdf8',
        indigo: '#7c8cff',
        violet: '#b07cff',
        ct: '#38bdf8',
        path: '#c084fc',
        rose: '#ff5d6c',
        amber: '#ffb74d',
        green: '#43d39e',
      },
      fontFamily: {
        sans: ['"PingFang SC"', '"Microsoft YaHei"', '-apple-system', 'BlinkMacSystemFont', '"Segoe UI"', 'Roboto', 'sans-serif'],
        mono: ['"SF Mono"', 'ui-monospace', 'Menlo', 'Consolas', 'monospace'],
      },
      boxShadow: {
        glow: '0 18px 50px -20px rgba(0,0,0,.65)',
      },
      keyframes: {
        spin: { to: { transform: 'rotate(360deg)' } },
        fadeUp: { '0%': { opacity: 0, transform: 'translateY(8px)' }, '100%': { opacity: 1, transform: 'none' } },
      },
      animation: {
        'fade-up': 'fadeUp .4s ease both',
      },
    },
  },
  plugins: [],
}
