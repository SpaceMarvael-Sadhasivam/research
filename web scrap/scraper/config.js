export const config = {
  youmind: {
    url: 'https://youmind.com/use-cases',
    outputFile: 'youmind-use-cases.json',
    screenshotFile: 'youmind-use-cases.png',
    waitForSelector: 'body',
    navigationTimeoutMs: 60_000,
    settleDelayMs: 2500,
  },
  x: {
    url: process.env.X_TEST_URL || 'https://x.com/home',
    loginUrl: 'https://x.com/login',
    loginSuccessUrlPattern: /x\.com\/home/,
    storageStateFile: 'auth/x-storage.json',
    outputFile: 'x-test.json',
    screenshotFile: 'x-test.png',
    navigationTimeoutMs: 60_000,
    settleDelayMs: 4000,
    maxTweets: 20,
    loginTimeoutMs: 5 * 60_000,
  },
  browser: {
    headless: process.env.HEADLESS !== 'false',
    userAgent:
      'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 ' +
      '(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36',
    viewport: { width: 1440, height: 900 },
    executablePath:
      process.env.BROWSER_EXECUTABLE ||
      'C:\\Program Files\\BraveSoftware\\Brave-Browser\\Application\\brave.exe',
  },
};
