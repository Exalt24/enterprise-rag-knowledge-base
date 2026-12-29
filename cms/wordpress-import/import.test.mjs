import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { cleanBody, importArticles, parseExport, redirectsFor, slugify } from './import.mjs';

const xml = readFileSync(new URL('./sample-export.xml', import.meta.url), 'utf8');

test('only published posts are taken; drafts and pages are counted as skipped', () => {
  const { articles, skipped } = parseExport(xml);
  assert.deepEqual(articles.map((a) => a.wpId), [101, 102]);
  assert.deepEqual(skipped.map((s) => s.id), [103, 104]);
  assert.equal(articles[0].wpPublishedAt, '2025-03-04T02:15:00.000Z');
});

test('block comments and scripts are removed and classic paragraphs are wrapped', () => {
  const [blocks, classic] = parseExport(xml).articles;
  assert.ok(!blocks.body.includes('wp:'));
  assert.ok(blocks.body.includes('<li>National holidays are paid.</li>'));
  assert.ok(!classic.body.includes('<script') && !classic.body.includes('alert'));
  assert.equal(classic.body.match(/<p>/g).length, 2);
  assert.equal(cleanBody('<p onclick="x()">a</p><a href="javascript:x()">b</a>'), '<p>a</p><a>b</a>');
});

test('each old permalink gets a permanent redirect to its new page', () => {
  assert.deepEqual(redirectsFor(parseExport(xml).articles)[0], {
    source: '/2025/03/leave-requests',
    destination: '/articles/leave-requests',
    permanent: true,
  });
  assert.deepEqual(redirectsFor([{ oldPath: '/', slug: 'x' }]), []);
});

test('a file that is not an export is refused', () => {
  assert.throws(() => parseExport('<rss><channel><title>x</title></channel></rss>'), /not a WordPress export/);
});

test('slugify keeps letters and numbers', () => {
  assert.equal(slugify('  Café & Crème: 2 ways! '), 'cafe-creme-2-ways');
});

function fakeStrapi() {
  const rows = [];
  const fetchFn = async (url, init = {}) => {
    const { pathname, searchParams } = new URL(url);
    const ok = (body) => ({ ok: true, status: 200, json: async () => body, text: async () => '' });
    if (!init.method) {
      const id = Number(searchParams.get('filters[wpId][$eq]'));
      return ok({ data: rows.filter((r) => r.wpId === id) });
    }
    const { data } = JSON.parse(init.body);
    if (init.method === 'POST') rows.push({ documentId: `d${rows.length + 1}`, ...data });
    else Object.assign(rows.find((r) => pathname.endsWith(r.documentId)), data);
    return ok({ data });
  };
  return { rows, fetchFn };
}

test('a second run creates nothing, and an edited post updates its own row', async () => {
  const { rows, fetchFn } = fakeStrapi();
  const options = { url: 'http://strapi.test', token: 't', fetchFn };
  const { articles } = parseExport(xml);

  assert.deepEqual(await importArticles(articles, options), { created: 2, updated: 0, unchanged: 0 });
  assert.deepEqual(await importArticles(articles, options), { created: 0, updated: 0, unchanged: 2 });
  articles[1] = { ...articles[1], title: 'Setting up your work laptop' };
  assert.deepEqual(await importArticles(articles, options), { created: 0, updated: 1, unchanged: 1 });
  assert.equal(rows.length, 2);
  assert.equal(rows[1].title, 'Setting up your work laptop');
});

test('a refused request stops the run with the status in the message', async () => {
  const fetchFn = async () => ({ ok: false, status: 403, text: async () => 'Forbidden' });
  await assert.rejects(
    importArticles(parseExport(xml).articles, { url: 'http://strapi.test', token: 't', fetchFn }),
    /answered 403/,
  );
});
