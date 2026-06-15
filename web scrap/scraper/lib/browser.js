import { existsSync } from 'node:fs';
import { chromium } from 'playwright';
import { config } from '../config.js';

export async function launchBrowser({ headless, storageStatePath } = {}) {
  const launchOptions = {
    headless: headless ?? config.browser.headless,
  };
  if (config.browser.executablePath && existsSync(config.browser.executablePath)) {
    launchOptions.executablePath = config.browser.executablePath;
  } else if (config.browser.executablePath) {
    console.warn(
      `[browser] configured executable not found, falling back to bundled Chromium: ${config.browser.executablePath}`,
    );
  }
  const browser = await chromium.launch(launchOptions);
  const contextOptions = {
    userAgent: config.browser.userAgent,
    viewport: config.browser.viewport,
    locale: 'en-US',
    timezoneId: 'America/New_York',
  };
  if (storageStatePath && existsSync(storageStatePath)) {
    contextOptions.storageState = storageStatePath;
  }
  const context = await browser.newContext(contextOptions);
  const page = await context.newPage();
  return { browser, context, page };
}

export async function closeBrowser(browser) {
  if (browser) await browser.close();
}
