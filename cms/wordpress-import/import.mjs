// Moves the published posts of a WordPress export (WXR) into Strapi and writes a redirect list for the old URLs.
// Usage: node import.mjs <export.xml> [redirects.json]
// Env: STRAPI_URL (default http://127.0.0.1:1337), STRAPI_TOKEN or STRAPI_TOKEN_FILE.
import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { XMLParser } from 'fast-xml-parser';
import sanitizeHtml from 'sanitize-html';

const list = (value) => (value === undefined ? [] : Array.isArray(value) ? value : [value]);

export function cleanBody(raw) {
  // Block editor comments carry no content of their own.
  const text = String(raw).replace(/<!--\s*\/?wp:[\s\S]*?-->/g, '').trim();
  // Classic editor posts have no paragraph tags: a blank line is a paragraph.
  const html = /<(p|h[1-6]|ul|ol|table|blockquote|figure)\b/i.test(text)
    ? text
    : text.split(/\n\s*\n/).map((part) => `<p>${part.trim()}</p>`).join('\n');
  return sanitizeHtml(html, {
    allowedTags: sanitizeHtml.defaults.allowedTags.concat(['img']),
    allowedAttributes: { a: ['href', 'title'], img: ['src', 'alt', 'width', 'height'] },
  }).trim();
}

export function slugify(title) {
  return String(title).toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '') || 'article';
}

export function parseExport(xml) {
  const parser = new XMLParser({ ignoreAttributes: false, parseTagValue: false, trimValues: true });
  const doc = parser.parse(xml);
  const items = list(doc?.rss?.channel?.item);
  if (!doc?.rss?.channel?.['wp:wxr_version']) throw new Error('not a WordPress export file (no wp:wxr_version)');

  const articles = [];
  const skipped = [];
  for (const item of items) {
    const type = item['wp:post_type'];
    const status = item['wp:status'];
    if (type !== 'post' || status !== 'publish') {
      skipped.push({ id: Number(item['wp:post_id']), type, status });
      continue;
    }
    const gmt = item['wp:post_date_gmt'];
    articles.push({
      wpId: Number(item['wp:post_id']),
      title: String(item.title ?? '').trim(),
      slug: item['wp:post_name'] || slugify(item.title),
      excerpt: String(item['excerpt:encoded'] ?? '').trim(),
      body: cleanBody(item['content:encoded'] ?? ''),
      oldPath: item.link ? new URL(item.link).pathname : '',
      wpPublishedAt: gmt && !gmt.startsWith('0000') ? `${gmt.replace(' ', 'T')}.000Z` : null,
    });
  }
  return { articles, skipped };
}

// Permalinks of the ?p=123 kind have no path of their own, so they get no redirect line.
export function redirectsFor(articles) {
  return articles
    .filter((a) => a.oldPath && a.oldPath !== '/')
    .map((a) => ({
      source: a.oldPath.replace(/\/+$/, ''),
      destination: `/articles/${a.slug}`,
      permanent: true,
    }));
}

const FIELDS = ['title', 'slug', 'excerpt', 'body', 'oldPath', 'wpPublishedAt'];
const same = (stored, next) => FIELDS.every((f) => (stored[f] ?? '') === (next[f] ?? ''));

export async function importArticles(articles, { url, token, fetchFn = fetch }) {
  const counts = { created: 0, updated: 0, unchanged: 0 };
  const call = async (path, init = {}) => {
    const response = await fetchFn(`${url}${path}`, {
      ...init,
      headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' },
    });
    if (!response.ok) throw new Error(`${init.method ?? 'GET'} ${path} answered ${response.status}: ${await response.text()}`);
    return response.json();
  };

  for (const article of articles) {
    const found = await call(`/api/articles?filters[wpId][$eq]=${article.wpId}`);
    const stored = found.data[0];
    if (!stored) {
      await call('/api/articles', { method: 'POST', body: JSON.stringify({ data: article }) });
      counts.created += 1;
    } else if (same(stored, article)) {
      counts.unchanged += 1;
    } else {
      await call(`/api/articles/${stored.documentId}`, { method: 'PUT', body: JSON.stringify({ data: article }) });
      counts.updated += 1;
    }
  }
  return counts;
}

async function main() {
  const [file, redirectsFile = '../../frontend/redirects.generated.json'] = process.argv.slice(2);
  if (!file) throw new Error('usage: node import.mjs <export.xml> [redirects.json]');
  const url = process.env.STRAPI_URL ?? 'http://127.0.0.1:1337';
  const token = process.env.STRAPI_TOKEN
    ?? readFileSync(process.env.STRAPI_TOKEN_FILE ?? '../.tmp/import-token', 'utf8').trim();

  const { articles, skipped } = parseExport(readFileSync(file, 'utf8'));
  const counts = await importArticles(articles, { url, token });
  writeFileSync(redirectsFile, `${JSON.stringify(redirectsFor(articles), null, 2)}\n`);
  console.log(JSON.stringify({ ...counts, skipped: skipped.length, redirects: redirectsFor(articles).length }));
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) {
  main().catch((error) => {
    console.error(error.message);
    process.exit(1);
  });
}
