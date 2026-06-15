import { existsSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { config } from '../config.js';
import { launchBrowser, closeBrowser } from '../lib/browser.js';
import { writeJson, screenshotPath, ensureDirs } from '../lib/output.js';

const here = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(here, '..');
const storagePath = resolve(rootDir, config.x.storageStateFile);

const { url, outputFile, screenshotFile, navigationTimeoutMs, settleDelayMs, maxTweets } = config.x;

async function extractTweets(page, limit) {
  return page.evaluate((max) => {
    const text = (el) => (el?.textContent || '').replace(/\s+/g, ' ').trim();
    const absolutize = (href) => {
      try {
        return new URL(href, location.href).href;
      } catch {
        return href;
      }
    };

    const articles = Array.from(document.querySelectorAll('article'));
    const tweets = [];
    for (const a of articles) {
      const body = text(a.querySelector('[data-testid="tweetText"]')) || text(a);
      const author = text(a.querySelector('[data-testid="User-Name"]'));
      const time = a.querySelector('time');
      const permalink = time?.closest('a[href]')?.getAttribute('href') || null;
      tweets.push({
        author,
        text: body,
        timestamp: time?.getAttribute('datetime') || null,
        permalink: permalink ? absolutize(permalink) : null,
      });
      if (tweets.length >= max) break;
    }

    const banner = text(document.querySelector('main')) || '';
    const blocked =
      /something went wrong|try again|rate limit|log in to/i.test(banner) && tweets.length === 0;

    return {
      pageTitle: document.title,
      tweetsFound: tweets.length,
      tweets,
      blocked,
      bannerSample: banner.slice(0, 400),
    };
  }, limit);
}

async function main() {
  await ensureDirs();
  const hasAuth = existsSync(storagePath);
  if (!hasAuth) {
    console.warn('[x-test] no saved session found — run `npm run x:login` first to authenticate');
    console.warn('[x-test] continuing unauthenticated, expect 0 tweets');
  } else {
    console.log(`[x-test] using saved session: ${storagePath}`);
  }
  const { browser, page } = await launchBrowser({ storageStatePath: storagePath });
  try {
    console.log(`[x-test] navigating to ${url}`);

    await page.goto(url, { waitUntil: 'domcontentloaded', timeout: navigationTimeoutMs });

    try {
      await page.waitForSelector('article, [data-testid="primaryColumn"]', { timeout: 15_000 });
    } catch {
      console.warn('[x-test] no tweets found within 15s — likely blocked or login-walled');
    }

    await page.waitForTimeout(settleDelayMs);

    await page.evaluate(async () => {
      const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
      for (let i = 0; i < 4; i++) {
        window.scrollBy(0, 1200);
        await sleep(800);
      }
      window.scrollTo(0, 0);
    });
    await page.waitForTimeout(500);

    const data = await extractTweets(page, maxTweets);

    const shot = screenshotPath(screenshotFile);
    await page.screenshot({ path: shot, fullPage: false });

    const file = await writeJson(outputFile, {
      source: url,
      ...data,
      screenshot: shot,
    });

    console.log(`[x-test] tweets found: ${data.tweetsFound}`);
    if (data.blocked) {
      console.warn('[x-test] page appears blocked / login-walled');
    }
    console.log(`[x-test] wrote ${file}`);
    console.log(`[x-test] screenshot ${shot}`);
  } finally {
    await closeBrowser(browser);
  }
}

main().catch((err) => {
  console.error('[x-test] failed:', err);
  process.exit(1);
});
