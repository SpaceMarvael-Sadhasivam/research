import { existsSync } from 'node:fs';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { config } from '../config.js';
import { launchBrowser, closeBrowser } from '../lib/browser.js';
import { paths, ensureDirs } from '../lib/output.js';

const here = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(here, '..');
const storagePath = resolve(rootDir, config.x.storageStateFile);

const args = process.argv.slice(2);
const flags = {};
const positional = [];
for (const a of args) {
  const m = a.match(/^--([\w-]+)(?:=(.*))?$/);
  if (m) flags[m[1]] = m[2] ?? 'true';
  else positional.push(a);
}
const flag = (name) => flags[name];

const SEARCH_QUERY = positional[0] || process.env.X_SEARCH_QUERY;
if (!SEARCH_QUERY || !SEARCH_QUERY.trim()) {
  console.error('[prompt-watch] error: a search query is required (no default)');
  console.error('[prompt-watch] usage: npm run watch:prompts -- "<your query>"');
  console.error('[prompt-watch] examples:');
  console.error('  npm run watch:prompts -- "#midjourney"');
  console.error('  npm run watch:prompts -- "#AI"');
  console.error('  npm run watch:prompts -- "\\"/imagine prompt:\\""');
  console.error('  npm run watch:prompts -- "from:nickfloats"');
  console.error('  npm run watch:trending -- "#midjourney"   # past trending, likes>=500');
  console.error('  npm run watch:trending -- "#aiart" --min-likes=1000');
  process.exit(1);
}

const STRICT = process.env.STRICT === 'true';
const LOOSE = !STRICT && process.env.LOOSE === 'true';
const RAW = !STRICT && !LOOSE;

const MODE = (flag('mode') || process.env.MODE || 'live').toLowerCase();
if (MODE !== 'live' && MODE !== 'trending') {
  console.error(`[prompt-watch] error: --mode must be 'live' or 'trending' (got '${MODE}')`);
  process.exit(1);
}
const IS_TRENDING = MODE === 'trending';

const MIN_LIKES = Number(flag('min-likes') ?? process.env.MIN_LIKES ?? (IS_TRENDING ? 500 : 0));
const MIN_REPLIES = Number(flag('min-replies') ?? process.env.MIN_REPLIES ?? 0);
const MIN_RETWEETS = Number(flag('min-retweets') ?? process.env.MIN_RETWEETS ?? 0);

const TRENDING_QUERY = MIN_LIKES > 0
  ? `${SEARCH_QUERY} min_faves:${MIN_LIKES}`
  : SEARCH_QUERY;
const EFFECTIVE_QUERY = IS_TRENDING ? TRENDING_QUERY : SEARCH_QUERY;
const FEED_TAB = IS_TRENDING ? 'top' : 'live';
const SEARCH_URL = `https://x.com/search?q=${encodeURIComponent(EFFECTIVE_QUERY)}&src=typed_query&f=${FEED_TAB}`;
const POLL_INTERVAL_MS = Number(process.env.POLL_INTERVAL_MS || 4000);
const TRENDING_IDLE_ROUNDS_MAX = Number(process.env.TRENDING_IDLE_ROUNDS_MAX || 6);

const PROMPT_KEYWORDS = [
  'midjourney', 'stable diffusion', 'stablediffusion', 'dalle', 'dall-e',
  'flux', 'sora', 'leonardo', 'comfyui', 'sdxl', 'nano banana', 'gpt-image',
  'prompt:', '/imagine', 'imagine:',
];
const PROMPT_HASHTAGS = [
  '#midjourney', '#aiart', '#stablediffusion', '#dalle', '#flux',
  '#aiimagegen', '#aigenerated', '#aiartist', '#nijijourney', '#sdxl',
];
const PROMPT_PARAM_REGEX = /\s--(ar|v|s|style|chaos|seed|niji|q|stylize|weird|c)\b/i;

const STRICT_PROMPT_REGEX =
  /(\/imagine\s+(prompt:?)?|(^|\s)prompt\s*:|--(ar|v|s|style|chaos|seed|niji|q|stylize|weird|c)\b)/i;

function looksLikePrompt(text) {
  if (!text) return false;
  if (RAW) return true;
  if (STRICT) {
    return STRICT_PROMPT_REGEX.test(text);
  }
  const lower = text.toLowerCase();
  if (PROMPT_KEYWORDS.some((k) => lower.includes(k))) return true;
  if (PROMPT_HASHTAGS.some((h) => lower.includes(h))) return true;
  if (PROMPT_PARAM_REGEX.test(text)) return true;
  return false;
}

function extractPrompt(text) {
  const imagineMatch = text.match(/\/imagine\s+(?:prompt:?\s*)?([\s\S]+)/i);
  if (imagineMatch) return imagineMatch[1].trim();

  const labeledMatch = text.match(/(?:^|\n)\s*(?:prompt|imagine)\s*:?\s*([\s\S]+)/i);
  if (labeledMatch) return labeledMatch[1].trim();

  return text
    .replace(/https?:\/\/\S+/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

async function extractVisibleTweets(page) {
  return page.evaluate(() => {
    const text = (el) => (el?.textContent || '').replace(/\s+/g, ' ').trim();
    const absolutize = (href) => {
      try { return new URL(href, location.href).href; } catch { return href; }
    };

    // X shows engagement counts either as a full number in aria-label
    // ("1,234 replies. Reply") or as a compact form ("1.2K") in a visible
    // span. Prefer aria-label since it carries the exact count.
    const parseCount = (raw) => {
      if (raw == null) return 0;
      const cleaned = String(raw).replace(/,/g, '').trim().toLowerCase();
      const m = cleaned.match(/([\d.]+)\s*([kmb])?/);
      if (!m) return 0;
      const n = parseFloat(m[1]);
      if (Number.isNaN(n)) return 0;
      const mult = m[2] === 'k' ? 1e3 : m[2] === 'm' ? 1e6 : m[2] === 'b' ? 1e9 : 1;
      return Math.round(n * mult);
    };

    const readMetric = (article, testid) => {
      const btn = article.querySelector(`[data-testid="${testid}"]`);
      if (!btn) return 0;
      const aria = btn.getAttribute('aria-label') || '';
      const ariaNum = aria.match(/([\d.,]+)\s*[kmb]?/i);
      if (ariaNum) {
        const n = parseCount(ariaNum[0]);
        if (n > 0) return n;
      }
      return parseCount(text(btn));
    };

    const articles = Array.from(document.querySelectorAll('article'));
    return articles
      .map((a) => {
        const body = text(a.querySelector('[data-testid="tweetText"]'));
        const time = a.querySelector('time');
        const permalink = time?.closest('a[href]')?.getAttribute('href') || null;
        const authorEl = a.querySelector('[data-testid="User-Name"]');

        const replies = readMetric(a, 'reply');
        const retweets = readMetric(a, 'retweet');
        const likes = readMetric(a, 'like');

        // Views don't have a stable data-testid in all renders; look for the
        // analytics link href as a fallback signal.
        let views = 0;
        const analyticsLink = a.querySelector('a[href*="/analytics"]');
        if (analyticsLink) {
          const label = analyticsLink.getAttribute('aria-label') || text(analyticsLink);
          views = parseCount(label.replace(/views?/i, ''));
        }

        return {
          author: text(authorEl),
          text: body,
          timestamp: time?.getAttribute('datetime') || null,
          permalink: permalink ? absolutize(permalink) : null,
          engagement: { likes, replies, retweets, views },
        };
      })
      .filter((t) => t.text && t.permalink);
  });
}

async function clickShowNewIfPresent(page) {
  try {
    const pill = await page.$('[data-testid="pillLabel"]');
    if (pill) {
      await pill.click({ timeout: 2000 }).catch(() => {});
      await page.waitForTimeout(1500);
      return true;
    }
  } catch {}
  return false;
}

function deriveOutputName(query) {
  const hashMatch = query.match(/#([a-zA-Z0-9_]+)/);
  if (hashMatch) return `prompts-${hashMatch[1].toLowerCase()}`;

  const quotedMatch = query.match(/"([^"]+)"/);
  if (quotedMatch) {
    const slug = quotedMatch[1]
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '')
      .slice(0, 40);
    if (slug) return `prompts-${slug}`;
  }

  const slug = query
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 40);
  return `prompts-${slug || 'default'}`;
}

async function loadOrInitFile(outputFile, query) {
  if (existsSync(outputFile)) {
    try {
      const raw = await readFile(outputFile, 'utf8');
      const data = JSON.parse(raw);
      if (Array.isArray(data.prompts)) return data;
    } catch (err) {
      console.warn(`[prompt-watch] existing file unreadable, starting fresh: ${err.message}`);
    }
  }
  return {
    query,
    firstCaptureAt: null,
    lastCaptureAt: null,
    count: 0,
    prompts: [],
  };
}

async function persistAtomic(outputFile, data) {
  data.count = data.prompts.length;
  data.lastCaptureAt = new Date().toISOString();
  const tmp = outputFile + '.tmp';
  await writeFile(tmp, JSON.stringify(data, null, 2), 'utf8');
  await rename(tmp, outputFile);
}

async function ensureCorrectTab(page) {
  const hrefNeedle = IS_TRENDING ? 'f=top' : 'f=live';
  try {
    const tab = await page.$(`a[href*="${hrefNeedle}"][role="tab"]`);
    if (tab) {
      const selected = await tab.getAttribute('aria-selected');
      if (selected !== 'true') {
        await tab.click().catch(() => {});
        await page.waitForTimeout(1500);
      }
    }
  } catch {}
}

async function main() {
  await ensureDirs();
  if (!existsSync(storagePath)) {
    console.error('[prompt-watch] no saved session — run `npm run x:login` first');
    process.exit(1);
  }

  const promptsDir = resolve(paths.output, 'prompts');
  await mkdir(promptsDir, { recursive: true });
  const outputName = deriveOutputName(SEARCH_QUERY);
  const outputFile = resolve(promptsDir, `${outputName}.json`);
  const fileExisted = existsSync(outputFile);
  const fileData = await loadOrInitFile(outputFile, SEARCH_QUERY);

  const seen = new Set();
  for (const p of fileData.prompts) {
    if (p.permalink) seen.add(p.permalink);
  }

  console.log(`[prompt-watch] query  : ${SEARCH_QUERY}`);
  console.log(`[prompt-watch] source : ${IS_TRENDING ? 'trending (historical, f=top)' : 'live (f=live)'}`);
  if (IS_TRENDING) {
    console.log(`[prompt-watch] effective query: ${EFFECTIVE_QUERY}`);
  }
  console.log(
    `[prompt-watch] filter : ${
      STRICT
        ? 'STRICT (real prompt syntax only — opt-in via STRICT=true)'
        : LOOSE
        ? 'LOOSE (AI-related keywords/hashtags — opt-in via LOOSE=true)'
        : 'RAW (default — save every tweet from the search)'
    }`,
  );
  console.log(`[prompt-watch] thresh : likes>=${MIN_LIKES}, replies>=${MIN_REPLIES}, retweets>=${MIN_RETWEETS}`);
  console.log(`[prompt-watch] url    : ${SEARCH_URL}`);
  console.log(`[prompt-watch] output : ${outputFile}`);
  console.log(`[prompt-watch] file   : ${fileExisted ? `existing, appending to ${fileData.prompts.length} prior prompt(s)` : 'new'}`);
  console.log(`[prompt-watch] poll   : every ${POLL_INTERVAL_MS}ms`);
  console.log(
    IS_TRENDING
      ? `[prompt-watch] stop   : auto after ${TRENDING_IDLE_ROUNDS_MAX} idle rounds, or Ctrl+C\n`
      : '[prompt-watch] press Ctrl+C to stop\n',
  );

  const initialCount = fileData.prompts.length;
  let tweetCount = 0;
  let running = true;

  const { browser, page } = await launchBrowser({
    headless: false,
    storageStatePath: storagePath,
  });

  const cleanup = async (signal) => {
    if (!running) return;
    running = false;
    const added = fileData.prompts.length - initialCount;
    console.log(`\n[prompt-watch] received ${signal || 'stop signal'}, shutting down`);
    console.log(`[prompt-watch] tweets seen      : ${tweetCount}`);
    console.log(`[prompt-watch] new this session : ${added}`);
    console.log(`[prompt-watch] total in file    : ${fileData.prompts.length}`);
    console.log(`[prompt-watch] output           : ${outputFile}`);
    try { await closeBrowser(browser); } catch {}
    process.exit(0);
  };

  process.on('SIGINT', () => cleanup('SIGINT'));
  process.on('SIGTERM', () => cleanup('SIGTERM'));

  try {
    await page.goto(SEARCH_URL, { waitUntil: 'domcontentloaded', timeout: 60_000 });
    try {
      await page.waitForSelector('article', { timeout: 30_000 });
    } catch {
      console.warn('[prompt-watch] no tweets visible yet, will keep polling');
    }
    await ensureCorrectTab(page);

    let idleRounds = 0;
    while (running) {
      if (!IS_TRENDING) await clickShowNewIfPresent(page);

      const tweets = await extractVisibleTweets(page);
      let newThisRound = 0;

      for (const t of tweets) {
        if (seen.has(t.permalink)) continue;
        seen.add(t.permalink);
        tweetCount++;
        newThisRound++;

        if (!looksLikePrompt(t.text)) continue;

        const eng = t.engagement || { likes: 0, replies: 0, retweets: 0, views: 0 };
        if (eng.likes < MIN_LIKES) continue;
        if (eng.replies < MIN_REPLIES) continue;
        if (eng.retweets < MIN_RETWEETS) continue;

        const prompt = extractPrompt(t.text);
        if (!prompt) continue;

        const record = {
          capturedAt: new Date().toISOString(),
          source: MODE,
          prompt,
          rawText: t.text,
          author: t.author,
          permalink: t.permalink,
          tweetTime: t.timestamp,
          engagement: eng,
        };

        fileData.prompts.push(record);
        if (!fileData.firstCaptureAt) fileData.firstCaptureAt = record.capturedAt;
        await persistAtomic(outputFile, fileData);
        const preview = prompt.length > 100 ? prompt.slice(0, 100) + '…' : prompt;
        console.log(
          `[+] #${fileData.prompts.length} [${MODE}] ` +
          `♥${eng.likes} 💬${eng.replies} 🔁${eng.retweets}  ${preview}`,
        );
      }

      if (newThisRound === 0) {
        idleRounds++;
        if (IS_TRENDING) {
          // Historical sweep: keep scrolling down to load older results,
          // stop after a few consecutive idle rounds (end of feed).
          if (idleRounds >= TRENDING_IDLE_ROUNDS_MAX) {
            console.log(`[prompt-watch] no new tweets for ${idleRounds} rounds — historical sweep complete`);
            await cleanup('done');
            return;
          }
          await page.evaluate(() => window.scrollBy(0, 2000));
        } else if (idleRounds % 3 === 0) {
          await page.evaluate(() => window.scrollBy(0, 1200));
        } else {
          await page.evaluate(() => window.scrollTo(0, 0));
        }
      } else {
        idleRounds = 0;
        if (IS_TRENDING) {
          // Trending mode: keep loading older tweets, do not return to top.
          await page.evaluate(() => window.scrollBy(0, 2000));
        } else {
          await page.evaluate(() => window.scrollTo(0, 0));
        }
      }

      await page.waitForTimeout(POLL_INTERVAL_MS);
    }
  } catch (err) {
    if (running) {
      console.error('[prompt-watch] error:', err.message);
      await cleanup('error');
    }
  }
}

main().catch((err) => {
  console.error('[prompt-watch] fatal:', err);
  process.exit(1);
});
