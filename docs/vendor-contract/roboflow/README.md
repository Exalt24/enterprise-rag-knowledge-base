# Roboflow pages the client was written from

Saved on 2026-12-30 from docs.roboflow.com, as the Markdown the site itself serves. `backend/app/drawings/roboflow.py` and its stand-in test follow these.

| file | what the client takes from it |
|---|---|
| serverless-cloud-api.md | the host, the `POST /{dataset_id}/{version_id}` path, `confidence` and `overlap` as 0 to 1, the 20 MB limit, the answer's `predictions` |
| use-a-model-api-endpoint.md | the raw base64 body with `Content-Type: application/x-www-form-urlencoded` and the Bearer header |
| authenticate-with-the-rest-api.md | `Authorization: Bearer`, recommended over a key in the query |
| authentication.md | the private key stays on the server side |

Roboflow's documentation is theirs; these copies are kept as the record of what the code was built against.
