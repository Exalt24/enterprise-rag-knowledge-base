// LIFESPAN: permanent
/**
 * Runs one search on Google Patents in a real browser, the way a person types it, and prints the first results as JSON: publication number, title, priority date.
 *
 *   node app/patent/google_patents_search.cjs "robotic garden tool" "boundary wire" --before 2012-01-01 --limit 5 > hits.json
 *
 * One query, one page load, no paging and no loop. The results feed `python -m app.patent chart --prior <numbers>`. Playwright is found as the `playwright` package, or at the path in
 * PLAYWRIGHT_PATH. Waits are short polls; when one ends it says what was on the page.
 */
'use strict';
let pw;
try { pw = require('playwright'); } catch (e) { pw = require(process.env.PLAYWRIGHT_PATH || 'playwright'); }

const args = process.argv.slice(2);
const flag = (name, dflt) => { const i = args.indexOf(name); if (i < 0) return dflt; const v = args[i + 1]; args.splice(i, 2); return v; };
const before = flag('--before', '');
const limit = Number(flag('--limit', '5'));
const phrases = args;
if (!phrases.length || !Number.isInteger(limit) || limit < 1 || limit > 20) {
  console.error('usage: google_patents_search.cjs "phrase" ["phrase" ...] [--before YYYY-MM-DD] [--limit 1-20]');
  process.exit(2);
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

(async () => {
  const browser = await pw.chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1300, height: 950 }, locale: 'en-US' })).newPage();
  const q = phrases.map((p) => `"${p}"`).join(' ');
  let url = `https://patents.google.com/?q=${encodeURIComponent(q).replace(/%20/g, '+')}`;
  if (before) url += `&before=priority:${before.replace(/-/g, '')}`;
  await page.goto(url, { waitUntil: 'domcontentloaded' });
  let n = 0;
  for (let i = 0; i < 40 && !n; i++) { await sleep(300); n = await page.locator('search-result-item').count(); }
  if (!n) {
    const text = (await page.locator('body').innerText().catch(() => '')).replace(/\s+/g, ' ').slice(0, 300);
    console.error('no results appeared; the page said: ' + text);
    await browser.close();
    process.exit(1);
  }
  await sleep(1200);
  const hits = await page.$$eval('search-result-item', (items, max) => items.slice(0, max).map((el) => {
    const text = (el.innerText || '').replace(/\s+/g, ' ');
    const holder = el.querySelector('[data-result]');
    const number = holder ? (holder.getAttribute('data-result').match(/^patent\/([^/]+)\//) || [])[1] || '' : '';
    const title = ((el.querySelector('h3 span#htmlContent, h3') || {}).textContent || '').replace(/\s+/g, ' ').trim();
    const prio = (text.match(/Priority (\d{4}-\d{2}-\d{2})/) || [])[1] || '';
    return { number: number.trim(), title, priority: prio };
  }), limit);
  console.log(JSON.stringify({ query: q, before, url, hits }, null, 2));
  await browser.close();
})().catch((e) => { console.error('error: ' + e.message); process.exit(1); });
