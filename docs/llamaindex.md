# LlamaIndex retrieval path

A second implementation of plain vector retrieval, written with LlamaIndex (llama-index-core 0.14.26, llama-index-vector-stores-qdrant 0.11.0), beside the LangChain one. The code is one module, [`backend/app/services/llamaindex_retrieval.py`](../backend/app/services/llamaindex_retrieval.py), and one setting.

## What is in it

- `RepoEmbedding` wraps the repo's own LangChain embedder (`embedding_service`) as a LlamaIndex `BaseEmbedding`, so a query is embedded by the model that embedded the chunks.
- `LlamaIndexRetrieval.from_collection` builds a `QdrantVectorStore` and a `VectorStoreIndex.from_vector_store` over the collection this service already fills through langchain-qdrant. That collection stores `page_content` and a nested `metadata` object, so the store is given `text_key="page_content"` and the chunk metadata is unwrapped on the way out. Nothing is indexed twice.
- `LlamaIndexRetrieval.from_chunks` lets LlamaIndex index the chunks itself (`VectorStoreIndex` over `TextNode`s with the chunk ids) into its own collection. Every metadata key is excluded from the embedded text, because LlamaIndex would otherwise prepend metadata to the text it embeds and the two paths would no longer rank on the same text. A test compares the stored vectors with the embedder's vectors of the bare chunk text.
- Retrieval runs through a `RetrieverQueryEngine` with a `NoText` synthesizer: it returns source nodes and their cosine scores and makes no LLM call. `get_response_synthesizer` with `ResponseMode.NO_TEXT` drops the `llm` argument in llama-index-core 0.14.26 and asks for the OpenAI package, so `NoText(llm=MockLLM())` is built directly. A test makes every `MockLLM` method raise and retrieves.
- Hits come back as LangChain `Document` objects, so the rest of the service and the evaluation harness need no change.
- `RETRIEVAL_BACKEND=llamaindex` (setting `retrieval_backend`, default `langchain`) sends `RetrievalService.retrieve` through `live_retrieval()`, built on first use from the service's own Qdrant client and embedder.

## Measured

`backend/eval/llamaindex_compare.py` scores three paths on the same labelled questions with the harness's own labels and metrics: the repo's vector search, LlamaIndex over the repo's collection, and LlamaIndex over its own collection. It uses the answerable questions of `eval/questions.jsonl` (n=32, split by category in the evaluation section of the README), the sample corpus and an in-memory Qdrant. Run on 2026-12-15.

| embedder | path | hit@1 | hit@3 | MRR | recall@5 |
|---|---|---|---|---|---|
| repo model, all-MiniLM-L6-v2 through HuggingFaceEmbeddings | vector search | 0.75 | 0.94 | 0.82 | 0.86 |
| repo model | LlamaIndex over the repo's collection | 0.75 | 0.94 | 0.82 | 0.86 |
| repo model | LlamaIndex over its own collection | 0.75 | 0.94 | 0.82 | 0.86 |
| hashing embedder (no semantics) | vector search | 0.72 | 0.88 | 0.79 | 0.91 |
| hashing embedder | LlamaIndex, either way | 0.72 | 0.88 | 0.79 | 0.91 |

Both LlamaIndex ways in gave the same top 5 chunk order as the repo's vector search on every answerable question (n=32) with each embedder. The repo model rows equal the vector rows of Table 2 in the README (for example hit@1 0.92 direct, 0.67 paraphrase, 0.62 multi-document). The result is parity, not an improvement: all three rank by the same cosine score over the same vectors, so it shows the wiring, the metadata handling and the query embedding are right. The full real-model report, per category and per question, is in `backend/eval/llamaindex_real_run.json`.

```bash
cd backend
pip install -r requirements-ci.txt -r requirements-llamaindex.txt
python eval/llamaindex_compare.py                                  # hashing embedder, no download, no network
python eval/llamaindex_compare.py --embedder real --json out.json  # the repo's embedding model, run locally
python -m pytest tests/test_llamaindex_retrieval.py                # offline tests
python eval/llamaindex_mutation_check.py                           # last line: N of N mutants caught
```

## Tests and the mutation check

`tests/test_llamaindex_retrieval.py` runs offline (in-memory Qdrant, hashing embedder). It checks the embedding adapter, that every chunk is stored under its own id, that the stored vector is the vector of the bare chunk text, that the owner chunk comes first on both ways in with scores in descending order, that LangChain metadata comes back unwrapped, that the depth asked for is the depth returned, that the query engine calls no LLM, the same top 5 order on every answerable question, hit@3 28 of 32 and hit@1 23 of 32 on the hashing run, that the default backend is `langchain`, and that the switch routes `RetrievalService.retrieve` through LlamaIndex with the same chunks and scores.

`eval/llamaindex_mutation_check.py` makes one exact text change at a time in a copy of the code (wrong text key, metadata not unwrapped, metadata embedded with the text, ranking reversed, depth ignored, chunk ids dropped, scores zeroed, query embedded as a document) and requires a failing test for each. Last line: `N of N mutants caught`. Dropping the chunk ids turns the fixture into an error rather than a failed assertion, which also exits 1. Both scripts run in CI after `pip install -r requirements-llamaindex.txt`.

## Limits

- Dense retrieval only. Hybrid search, the BM25 branch and reranking keep the repo's code, and the switch covers `RetrievalService.retrieve`.
- The engine is retrieval only. Answers still come from `app/services/generation.py`, and LlamaIndex's own LLM synthesis is not wired.
- Built and tested against the sample corpus in an in-memory Qdrant. No live Qdrant server, Ollama or hosted API was run for this path.
- Reading a collection written by LangChain relies on LlamaIndex falling back to a legacy payload reader when a point has no `_node_content`. A change to that fallback in llama-index-core would break `from_collection`, and the tests would show it.
- The corpus is small and the questions were written from it, so a tie in score order is the only place two paths could differ, and none occurred here.
