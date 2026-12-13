import { readFileSync } from "node:fs";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [{
    name: "three-license",
    generateBundle() {
      this.emitFile({
        type: "asset",
        fileName: "THREE-LICENSE.txt",
        source: readFileSync(new URL("./node_modules/three/LICENSE", import.meta.url), "utf8"),
      });
    },
  }],
  build: {
    rollupOptions: {
      input: "terrain.ts",
      preserveEntrySignatures: "strict",
      output: { format: "es", entryFileNames: "viewer.js" },
    },
    outDir: "../../src/api/static/atlas/terrain",
    emptyOutDir: false,
    target: "es2022",
  },
});
