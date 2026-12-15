"""The LlamaIndex retrieval path (app/services/llamaindex_retrieval.py) against the repo's own vector search.

Offline: Qdrant runs in memory and the embedder is the evaluation's hashing embedder, so nothing here needs Docker, a
model download, a key or a network. Needs requirements-llamaindex.txt. Run it in its own invocation:
    pytest tests/test_llamaindex_retrieval.py
eval/llamaindex_mutation_check.py breaks the module one way at a time and requires a failure from this file for each.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("RENDER", "true")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from llama_index.core.llms import MockLLM  # noqa: E402

from app.core.config import settings  # noqa: E402
from app.services import llamaindex_retrieval  # noqa: E402
from app.services.embeddings import EmbeddingService  # noqa: E402
from app.services.llamaindex_retrieval import LlamaIndexRetrieval, RepoEmbedding  # noqa: E402
from app.services.retrieval import retrieval_service  # noqa: E402
from eval.embedders import HashingEmbeddings  # noqa: E402
from eval.harness import chunk_corpus, in_memory_store, load_corpus, quiet  # noqa: E402
from eval.llamaindex_compare import compare  # noqa: E402

EMB = HashingEmbeddings()
CHUNKS = chunk_corpus(load_corpus())
QUERY = "Who owns the programme risk register?"
OWNER_PHRASE = "The Programme Risk Lead owns it."
OWN = "llamaindex_own_test"


@pytest.fixture()
def store():
    with in_memory_store(EMB, CHUNKS) as vs:
        yield vs


@pytest.fixture()
def over_collection(store):
    with quiet():
        return LlamaIndexRetrieval.from_collection(store._client, settings.qdrant_collection, EMB, top_k=3)


@pytest.fixture()
def own_index(store):
    with quiet():
        return LlamaIndexRetrieval.from_chunks(CHUNKS, store._client, OWN, EMB, top_k=3)


@pytest.fixture(scope="module")
def report():
    return compare(EMB)


def test_embedding_adapter_returns_the_repo_embedders_vectors():
    adapter = RepoEmbedding(EMB)
    assert adapter.get_query_embedding(QUERY) == EMB.embed_query(QUERY)
    assert adapter.get_text_embedding(CHUNKS[0].page_content) == EMB.embed_documents([CHUNKS[0].page_content])[0]


def test_indexing_stores_every_chunk_under_its_own_id(store, own_index):
    count = store._client.count(OWN, exact=True).count
    assert count == len(CHUNKS)
    stored = {str(p.id) for p in store._client.scroll(OWN, limit=len(CHUNKS) + 5)[0]}
    assert stored == {c.id for c in CHUNKS}


def test_embedded_text_is_the_chunk_text_and_nothing_else(store, own_index):
    # LlamaIndex prepends metadata to the text it embeds unless told not to. The stored vector must equal the repo
    # embedder's vector of the bare chunk text, or the two paths would not rank on the same text.
    points, _ = store._client.scroll(OWN, limit=len(CHUNKS) + 5, with_vectors=True)
    by_id = {str(p.id): p.vector for p in points}
    for chunk in CHUNKS:
        assert by_id[chunk.id] == pytest.approx(EMB.embed_documents([chunk.page_content])[0], abs=1e-6)


def test_retrieval_finds_the_owner_chunk_first_on_both_ways_in(over_collection, own_index):
    for retrieval in (over_collection, own_index):
        docs, scores = retrieval.retrieve(QUERY, k=3)
        assert OWNER_PHRASE in docs[0].page_content
        assert docs[0].metadata["file_name"] == "risk-register-procedure.md"
        assert len(docs) == 3
        assert scores == sorted(scores, reverse=True)


def test_a_collection_written_by_langchain_comes_back_with_the_chunks_own_metadata(over_collection):
    docs, _ = over_collection.retrieve(QUERY, k=3)
    meta = docs[0].metadata
    assert set(meta) == {"file_name", "file_type", "source", "chunk_index", "total_chunks"}
    assert "page_content" not in meta and "metadata" not in meta


def test_the_depth_asked_for_is_the_depth_returned(over_collection):
    assert len(over_collection.retrieve(QUERY, k=1)[0]) == 1
    assert len(over_collection.retrieve(QUERY, k=5)[0]) == 5


def test_the_query_engine_makes_no_llm_call(over_collection, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("the retrieval-only engine called the LLM")

    for name in ("complete", "chat", "stream_complete", "stream_chat"):
        monkeypatch.setattr(MockLLM, name, boom)
    response = over_collection.query_engine(3).query(QUERY)
    assert len(response.source_nodes) == 3


def test_same_top5_order_as_the_repos_vector_search_on_every_question(report):
    assert report["n"] == 32
    assert report["same_ranking_as_vector"] == {"llamaindex": 32, "llamaindex-own": 32}


def test_hit_rate_matches_the_repos_vector_search_and_is_pinned(report):
    vector = report["summary"]["vector"]["all"]
    for path in ("llamaindex", "llamaindex-own"):
        assert report["summary"][path]["all"] == vector
    assert vector["hit@3"] == pytest.approx(28 / 32)
    assert vector["hit@1"] == pytest.approx(23 / 32)


def test_the_default_backend_is_langchain():
    assert settings.retrieval_backend == "langchain"


def test_the_switch_sends_plain_vector_retrieval_through_llamaindex(store, monkeypatch):
    monkeypatch.setattr(EmbeddingService, "_embeddings", EMB)
    monkeypatch.setattr(llamaindex_retrieval, "_live", None)
    calls = []
    original = LlamaIndexRetrieval.retrieve

    def spy(self, query, k=None):
        calls.append((query, k))
        return original(self, query, k)

    monkeypatch.setattr(LlamaIndexRetrieval, "retrieve", spy)
    with quiet():
        baseline = retrieval_service.retrieve(QUERY, k=3, with_scores=True)
    assert calls == []
    monkeypatch.setattr(settings, "retrieval_backend", "llamaindex")
    with quiet():
        routed = retrieval_service.retrieve(QUERY, k=3, with_scores=True)
    assert calls == [(QUERY, 3)]
    assert [d.page_content for d in routed.documents] == [d.page_content for d in baseline.documents]
    assert routed.scores == pytest.approx(baseline.scores)
