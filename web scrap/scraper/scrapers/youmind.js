import { config } from '../config.js';
import { launchBrowser, closeBrowser } from '../lib/browser.js';
import { writeJson, screenshotPath, ensureDirs } from '../lib/output.js';

const { url, outputFile, screenshotFile, waitForSelector, navigationTimeoutMs, settleDelayMs } =
  config.youmind;

async function extractUseCases(page) {
  return page.evaluate(() => {
    const absolutize = (href) => {
      try {
        return new URL(href, location.href).href;
      } catch {
        return href;
      }
    };

    const text = (el) => (el?.textContent || '').replace(/\s+/g, ' ').trim();

    const cardLinks = Array.from(document.querySelectorAll('a[href^="/use-cases/"]')).filter((a) => {
      const href = a.getAttribute('href') || '';
      if (href === '/use-cases' || href === '/use-cases/') return false;
      if (href.includes('/category/')) return false;
      return true;
    });

    const cards = cardLinks.map((a) => {
      const img = a.querySelector('img');
      const title = img?.alt?.trim() || text(a.querySelector('h1, h2, h3, h4, h5, h6')) || '';
      const fullText = text(a);
      const description = title && fullText.startsWith(title) ? fullText.slice(title.length).trim() : fullText;

      return {
        title,
        description,
        href: absolutize(a.getAttribute('href')),
        image: img
          ? {
              src: absolutize(img.currentSrc || img.src || ''),
              alt: img.alt || null,
            }
          : null,
      };
    });

    const dedupedByTitle = [];
    const titleSeen = new Set();
    for (const c of cards) {
      const key = (c.title || c.href).toLowerCase();
      if (!key || titleSeen.has(key)) continue;
      titleSeen.add(key);
      dedupedByTitle.push(c);
    }

    const pageTitle = document.title;
    const pageDescription =
      document.querySelector('meta[name="description"]')?.getAttribute('content') ||
      document.querySelector('meta[property="og:description"]')?.getAttribute('content') ||
      null;

    const allImages = Array.from(document.querySelectorAll('main img, body img'))
      .map((img) => ({
        src: img.currentSrc || img.src ? absolutize(img.currentSrc || img.src) : null,
        alt: img.alt || null,
        width: img.naturalWidth || null,
        height: img.naturalHeight || null,
      }))
      .filter((i) => i.src);

    const allLinks = Array.from(document.querySelectorAll('main a[href], body a[href]'))
      .map((a) => ({
        href: absolutize(a.getAttribute('href')),
        text: text(a),
      }))
      .filter((l) => l.href && !l.href.startsWith('javascript:'));

    return {
      pageTitle,
      pageDescription,
      useCases: dedupedByTitle,
      allImages,
      allLinks,
    };
  });
}

async function main() {
  await ensureDirs();
  const { browser, page } = await launchBrowser();
  try {
    console.log(`[youmind] navigating to ${url}`);
    await page.goto(url, { waitUntil: 'domcontentloaded', timeout: navigationTimeoutMs });
    await page.waitForSelector(waitForSelector, { timeout: navigationTimeoutMs });

    try {
      await page.waitForLoadState('networkidle', { timeout: 15_000 });
    } catch {
      console.warn('[youmind] networkidle not reached within 15s, continuing');
    }

    await page.waitForTimeout(settleDelayMs);

    await page.evaluate(async () => {
      const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
      const step = 400;
      for (let y = 0; y < document.body.scrollHeight; y += step) {
        window.scrollTo(0, y);
        await sleep(60);
      }
      window.scrollTo(0, 0);
    });
    await page.waitForTimeout(500);

    const data = await extractUseCases(page);

    const shot = screenshotPath(screenshotFile);
    await page.screenshot({ path: shot, fullPage: true });

    const file = await writeJson(outputFile, {
      source: url,
      ...data,
      screenshot: shot,
    });

    console.log(`[youmind] use cases: ${data.useCases.length}`);
    console.log(`[youmind] total images: ${data.allImages.length}`);
    console.log(`[youmind] total links: ${data.allLinks.length}`);
    console.log(`[youmind] wrote ${file}`);
    console.log(`[youmind] screenshot ${shot}`);
  } finally {
    await closeBrowser(browser);
  }
}

main().catch((err) => {
  console.error('[youmind] failed:', err);
  process.exit(1);
});
