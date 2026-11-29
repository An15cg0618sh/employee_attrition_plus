/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#F3F7FB",
        surface: "#FFFFFF",
        subtle: "#EEF3F8",
        accent: {
          blue: "#1F6FEB",
          rose: "#E879A9",
          indigo: "#6366F1",
          sky: "#0EA5E9",
        },
      },
    },
  },
  plugins: [],
};
