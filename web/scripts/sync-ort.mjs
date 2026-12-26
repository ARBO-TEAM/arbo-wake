import { copyFileSync, existsSync, mkdirSync, rmSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const srcDir = join(root, 'node_modules', 'onnxruntime-web', 'dist');
const dstDir = join(root, 'public', 'ort');

// Only single-threaded WASM runtime files are needed for onnxruntime-web/wasm on GitHub Pages
const REQUIRED_FILES = [
  'ort-wasm-simd-threaded.mjs',
  'ort-wasm-simd-threaded.wasm',
];

if (!existsSync(srcDir)) {
  console.error(`[sync-ort] Missing source directory: ${srcDir}`);
  process.exit(1);
}

if (existsSync(dstDir)) {
  rmSync(dstDir, { recursive: true, force: true });
}
mkdirSync(dstDir, { recursive: true });

for (const file of REQUIRED_FILES) {
  const src = join(srcDir, file);
  if (!existsSync(src)) {
    console.error(`[sync-ort] Missing required runtime file: ${src}`);
    process.exit(1);
  }
  copyFileSync(src, join(dstDir, file));
}

console.log(`[sync-ort] Copied ${REQUIRED_FILES.length} runtime files to public/ort/: ${REQUIRED_FILES.join(', ')}`);
