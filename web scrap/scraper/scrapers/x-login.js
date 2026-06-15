import { mkdir } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { config } from '../config.js';
import { launchBrowser, closeBrowser } from '../lib/browser.js';

const here = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(here, '..');
const storagePath = resolve(rootDir, config.x.storageStateFile);

async function waitForLogin(page, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (page.isClosed()) throw new Error('browser window was closed before login completed');
    try {
      const status = await page.evaluate(() => {
        const url = location.href;
        const onHome = /x\.com\/home/.test(url);
        const hasArticle = !!document.querySelector('article');
        const hasPrimaryColumn = !!document.querySelector('[data-testid="primaryColumn"]');
        const hasComposer = !!document.querySelector('[data-testid="SideNav_NewTweet_Button"]');
        return { url, onHome, hasArticle, hasPrimaryColumn, hasComposer };
      });
      if (status.onHome && (status.hasArticle || status.hasComposer)) return status;
      if (status.hasComposer) return status;
    } catch {
      // page may be mid-navigation
    }
    await page.waitForTimeout(1500);
  }
  throw new Error('login was not detected within the timeout window');
}

async function main() {
  console.log('[x-login] opening Brave (or bundled Chromium fallback) in non-headless mode');
  console.log('[x-login] log in to X.com in the window that opens');
  console.log('[x-login] keep the window open — script auto-detects login when home timeline appears');
  console.log(`[x-login] timeout: ${config.x.loginTimeoutMs / 1000}s`);

  const { browser, context, page } = await launchBrowser({ headless: false });
  try {
    await page.goto(config.x.loginUrl, { waitUntil: 'domcontentloaded' });

    const status = await waitForLogin(page, config.x.loginTimeoutMs);
    console.log(`[x-login] login detected at ${status.url}`);

    await mkdir(dirname(storagePath), { recursive: true });
    await context.storageState({ path: storagePath });
    console.log(`[x-login] saved session to ${storagePath}`);
    console.log('[x-login] you can now run: npm run scrape:x');
  } finally {
    await closeBrowser(browser);
  }
}

main().catch((err) => {
  console.error('[x-login] failed:', err.message);
  if (err.message.includes('Timeout')) {
    console.error('[x-login] you did not complete login in time — re-run and try again');
  }
  process.exit(1);
});
