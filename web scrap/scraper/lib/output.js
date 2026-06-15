import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(here, '..');

export const paths = {
  output: join(rootDir, 'output'),
  screenshots: join(rootDir, 'screenshots'),
};

export async function ensureDirs() {
  await mkdir(paths.output, { recursive: true });
  await mkdir(paths.screenshots, { recursive: true });
}

export async function writeJson(filename, data) {
  await ensureDirs();
  const file = join(paths.output, filename);
  const payload = {
    scrapedAt: new Date().toISOString(),
    ...data,
  };
  await writeFile(file, JSON.stringify(payload, null, 2), 'utf8');
  return file;
}

export function screenshotPath(filename) {
  return join(paths.screenshots, filename);
}
