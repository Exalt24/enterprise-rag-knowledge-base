import type { NextConfig } from "next";
import { existsSync, readFileSync } from "node:fs";

// Old WordPress permalinks, written by cms/wordpress-import. Absent until an import has run.
const redirectsFile = "redirects.generated.json";

const nextConfig: NextConfig = {
  // Enable standalone output for Docker
  output: 'standalone',

  // Disable telemetry
  reactStrictMode: true,

  async redirects() {
    return existsSync(redirectsFile) ? JSON.parse(readFileSync(redirectsFile, "utf8")) : [];
  },
};

export default nextConfig;
