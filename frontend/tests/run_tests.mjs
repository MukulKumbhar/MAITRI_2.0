import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";
import { createRequire } from "node:module";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const frontendDir = path.resolve(__dirname, "..");
const compiledDir = path.join(__dirname, ".compiled");

const require = createRequire(import.meta.url);
const esbuild = require(path.join(frontendDir, "node_modules/esbuild/lib/main.js"));

const mockAliasesPlugin = {
  name: "maitri-test-mocks",
  setup(build) {
    build.onResolve({ filter: /^@mediapipe\/tasks-vision$/ }, () => ({
      path: path.join(__dirname, "mocks/mediapipe.ts"),
    }));
    build.onResolve({ filter: /^(chart\.js|react-chartjs-2)$/ }, () => ({
      path: path.join(__dirname, "mocks/charts.ts"),
    }));
  },
};

const testEntries = [
  "visionPipeline.test.ts",
  "audioService.test.ts",
  "cockpitIntegration.test.tsx",
];

async function main() {
  fs.rmSync(compiledDir, { recursive: true, force: true });
  fs.mkdirSync(compiledDir, { recursive: true });

  try {
    for (const entry of testEntries) {
      const srcPath = path.join(__dirname, entry);
      const outPath = path.join(compiledDir, entry.replace(/\.tsx?$/, ".cjs"));

      await esbuild.build({
        entryPoints: [srcPath],
        outfile: outPath,
        bundle: true,
        platform: "node",
        format: "cjs",
        target: "node22",
        jsx: "automatic",
        plugins: [mockAliasesPlugin],
        nodePaths: [path.join(frontendDir, "node_modules")],
        logLevel: "silent",
      });

      execFileSync(process.execPath, [outPath], {
        cwd: frontendDir,
        stdio: "inherit",
        env: { ...process.env, NODE_ENV: "test" },
      });
    }
    console.log("ALL FRONTEND M1 TESTS PASSED");
  } finally {
    fs.rmSync(compiledDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
