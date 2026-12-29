# Articles from Strapi, imported from WordPress

## Run it

Node 22 or newer.

```
cd cms
cp .env.example .env          # fill the empty secrets first
npm install
npm run develop               # http://127.0.0.1:1337, writes the import token to .tmp/import-token

cd cms/wordpress-import
npm install
node import.mjs sample-export.xml

cd frontend
npm run build && npm start    # build after an import: it writes the redirect list the build reads
```

`CMS_URL` points the front end at another Strapi. `STRAPI_URL` and `STRAPI_TOKEN` do the same for the import.

## What the import does

- Takes published posts. Drafts, pages and attachments are counted as skipped.
- Removes block editor comments, wraps classic editor paragraphs and strips scripts and event handlers. The page cleans the HTML again when it renders, since editors can change it in Strapi.
- Matches rows by the WordPress post id, so a second run creates nothing and an edited post updates its own row.
- Writes `frontend/redirects.generated.json`, one permanent redirect per old permalink.

The token it uses can find, create and update articles and nothing else. Visitors can read published articles and cannot write.

## Limits

- Posts only: no pages, categories, tags or media downloads. Images keep their old addresses.
- `?p=123` permalinks have no path, so they get no redirect.
- Run with a local Strapi on SQLite and the sample export in this folder, not on a large site or a hosted database.
