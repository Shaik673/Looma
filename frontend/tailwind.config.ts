import type { Config } from "tailwindcss";

const config: Config = {
  darkMode: ["class"],
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/features/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        midnight: "#050812",
        navy: {
          950: "#080D1B",
          900: "#0C1426",
          800: "#121D36",
          700: "#1B2A4A",
        },
        cyan: {
          glow: "#22D3EE",
        },
        violet: {
          glow: "#8B5CF6",
        },
      },
      fontFamily: {
        sans: ["var(--font-inter)", "system-ui", "sans-serif"],
        mono: ["var(--font-mono)", "ui-monospace", "monospace"],
      },
      boxShadow: {
        "glow-cyan": "0 0 30px -8px rgba(34, 211, 238, 0.35)",
        "glow-violet": "0 0 30px -8px rgba(139, 92, 246, 0.35)",
      },
    },
  },
  plugins: [],
};

export default config;
