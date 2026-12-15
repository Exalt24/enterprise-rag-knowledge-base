"""Compare the LlamaIndex retrieval path with the repo's own vector search on the SAME labelled questions.

    python eval/llamaindex_compare.py                     hashing embedder (deterministic, no download, no network)
    python eval/llamaindex_compare.py --embedder real     the repo's own embedding model, run locally
    python eval/llamaindex_compare.py --json PATH         also write the numbers as JSON

Three paths score the answerable questions of eval/questions.jsonl, with the harness's own labels and metrics:

    vector            retrieval_service.retrieve, the repo's LangChain path
    llamaindex        LlamaIndex reads the collection the repo wrote (QdrantVectorStore, VectorStoreIndex, RetrieverQueryEngine)
    llamaindex-own    LlamaIndex indexes the same chunks itself into a second collection, then retrieves from that

All three use one embedder and one in-memory Qdrant. "same ranking" counts the questions where the top-5 chunk ids are
identical to the repo's path, in the same order.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `eval` and `app` import when run as a file

from eval.embedders import HashingEmbeddings, real_embeddings  # noqa: E402
from eval.harness import (  # noqa: E402
    QUESTIONS_PATH,
    Retrieved,
    chunk_corpus,
    in_memory_store,
    load_corpus,
    load_questions,
    question_metrics,
    quiet,
    RETRIEVAL_DEPTH,
)
from app.core.config import settings  # noqa: E402
from app.services.llamaindex_retrieval import LlamaIndexRetrieval  # noqa: E402
from app.services.retrieval import retrieval_service  # noqa: E402

PATHS = ("vector", "llamaindex", "llamaindex-own")
METRICS = ("hit@1", "hit@3", "mrr", "recall@5")
OWN_COLLECTION = "llamaindex_own"


def _ranked(path: str, query: str, vector_store_paths: Dict[str, LlamaIndexRetrieval], depth: int) -> Retrieved:
    if path == "vector":
        with quiet():
            result = retrieval_service.retrieve(query, k=depth, with_scores=True)
        return Retrieved(list(result.documents), float(result.scores[0]) if result.scores else 0.0)
    docs, scores = vector_store_paths[path].retrieve(query, k=depth)
    return Retrieved(docs, scores[0] if scores else 0.0)


def _chunk_key(doc) -> str:
    return f"{doc.metadata.get('file_name')}#{doc.metadata.get('chunk_index')}"


def compare(embeddings, depth: int = RETRIEVAL_DEPTH) -> dict:
    """Run every answerable question through the three paths. Returns per-path means, per-question detail and agreement."""
    chunks = chunk_corpus(load_corpus())
    questions = [q for q in load_questions(QUESTIONS_PATH) if q.category != "unanswerable"]
    per_question: Dict[str, Dict[str, dict]] = {}
    ranks: Dict[str, Dict[str, List[str]]] = {}
    with in_memory_store(embeddings, chunks) as store:
        client = store._client
        with quiet():
            paths = {
                "llamaindex": LlamaIndexRetrieval.from_collection(
                    client, settings.qdrant_collection, embeddings, top_k=depth
                ),
                "llamaindex-own": LlamaIndexRetrieval.from_chunks(
                    chunks, client, OWN_COLLECTION, embeddings, top_k=depth
                ),
            }
        for q in questions:
            per_question[q.id] = {}
            ranks[q.id] = {}
            for path in PATHS:
                with quiet():
                    retrieved = _ranked(path, q.text, paths, depth)
                per_question[q.id][path] = question_metrics(q, retrieved, threshold=0.0)
                ranks[q.id][path] = [_chunk_key(d) for d in retrieved.chunks]

    def mean(path, metric, subset):
        values = [per_question[q.id][path][metric] for q in subset]
        return sum(values) / len(values)

    categories = sorted({q.category for q in questions})
    summary = {}
    for path in PATHS:
        summary[path] = {"all": {m: mean(path, m, questions) for m in METRICS}}
        for cat in categories:
            subset = [q for q in questions if q.category == cat]
            summary[path][cat] = {m: mean(path, m, subset) for m in METRICS}
    agreement = {
        path: sum(1 for q in questions if ranks[q.id][path] == ranks[q.id]["vector"]) for path in PATHS[1:]
    }
    return {
        "n": len(questions),
        "n_by_category": {c: sum(1 for q in questions if q.category == c) for c in categories},
        "depth": depth,
        "summary": summary,
        "same_ranking_as_vector": agreement,
        "ranks": ranks,
    }


def format_report(report: dict, title: str) -> str:
    lines = [title, f"questions: {report['n']} answerable {report['n_by_category']}, depth {report['depth']}", ""]
    lines.append(f"{'path':<16}{'subset':<16}" + "".join(f"{m:>9}" for m in METRICS))
    for path in PATHS:
        for subset, values in report["summary"][path].items():
            lines.append(f"{path:<16}{subset:<16}" + "".join(f"{values[m]:>9.2f}" for m in METRICS))
    lines.append("")
    for path, count in report["same_ranking_as_vector"].items():
        lines.append(f"{path}: identical top-{report['depth']} order to vector on {count} of {report['n']} questions")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embedder", choices=("hashing", "real"), default="hashing")
    parser.add_argument("--json", metavar="PATH", help="also write the report as JSON")
    args = parser.parse_args(argv)
    if args.embedder == "hashing":
        embeddings = HashingEmbeddings()
        title = "HASHING EMBEDDER (harness check, no semantics)"
    else:
        with quiet():
            embeddings, backend = real_embeddings()
        title = f"REAL MODEL (repo default embedder, backend {backend})"
    report = compare(embeddings)
    print(format_report(report, title))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
