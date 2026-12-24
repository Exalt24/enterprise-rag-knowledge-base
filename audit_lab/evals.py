"""Policy retrieval on Pinecone Local, scored with Ragas and recorded through LangSmith and Braintrust, all offline."""
import time
import uuid
import warnings

import requests
from pinecone import Pinecone

POLICIES = {
    "dup": "A supplier invoice number may be paid once. A second payment with the same vendor, number and amount is held.",
    "limit": "Payments of 10,000 or more need a second approver. Splitting an order to stay under the limit is not allowed.",
    "sod": "The person who requests a payment cannot be the person who approves it.",
    "outlier": "A payment far above the usual amount for the ledger is reviewed before month end close.",
    "travel": "Travel claims need a receipt for every item and are filed within thirty days.",
    "access": "Access to the ledger is granted by role and reviewed every quarter.",
}
QUESTIONS = {
    "Can the same invoice be paid twice?": "dup",
    "Is it fine to split an order so it avoids the second approver?": "limit",
    "May I approve a payment I asked for myself?": "sod",
    "What happens to an unusually large payment?": "outlier",
    "How often is ledger access reviewed?": "access",
}


def embed(text, url="http://localhost:11434/api/embeddings", model="nomic-embed-text"):
    return requests.post(url, json={"model": model, "prompt": text}, timeout=60).json()["embedding"]


def index(host="http://localhost:5081"):
    idx = Pinecone(api_key="local-only").Index(host=host)
    idx.upsert(vectors=[{"id": key, "values": embed(text)} for key, text in POLICIES.items()], namespace="policy")
    time.sleep(2)
    return idx


def retrieve(idx, question, k=2):
    result = idx.query(vector=embed(question), top_k=k, namespace="policy")
    return [m.id for m in result.matches]


def ragas_scores(idx):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas.dataset_schema import SingleTurnSample
        from ragas.metrics import NonLLMContextPrecisionWithReference, NonLLMContextRecall
    recall, precision = NonLLMContextRecall(), NonLLMContextPrecisionWithReference()
    totals = {"context_recall": 0.0, "context_precision": 0.0}
    for question, wanted in QUESTIONS.items():
        sample = SingleTurnSample(retrieved_contexts=[POLICIES[i] for i in retrieve(idx, question)],
                                  reference_contexts=[POLICIES[wanted]])
        totals["context_recall"] += recall.single_turn_score(sample)
        totals["context_precision"] += precision.single_turn_score(sample)
    return {name: value / len(QUESTIONS) for name, value in totals.items()}


def langsmith_hits(idx):
    """LangSmith evaluate with upload off: no account, nothing leaves the machine."""
    from langsmith import Client, evaluate
    from langsmith.schemas import Example

    examples = [Example(id=uuid.uuid4(), inputs={"question": q}, outputs={"policy": p}) for q, p in QUESTIONS.items()]

    def hit(run, example):
        return {"key": "hit_at_2", "score": int(example.outputs["policy"] in run.outputs["ids"])}

    results = evaluate(lambda inputs: {"ids": retrieve(idx, inputs["question"])}, data=examples, evaluators=[hit],
                       upload_results=False, client=Client(api_key="local-only", auto_batch_tracing=False))
    scores = [r["evaluation_results"]["results"][0].score for r in results]
    return sum(scores) / len(scores)


def braintrust_top1(idx):
    """Braintrust Eval with no_send_logs: the same questions, first result only."""
    from braintrust import Eval

    def top1(input, output, expected):
        return 1.0 if output == expected else 0.0

    result = Eval("audit-lab", data=[{"input": q, "expected": p} for q, p in QUESTIONS.items()],
                  task=lambda q: retrieve(idx, q, k=1)[0], scores=[top1], no_send_logs=True)
    return result.summary.scores["top1"].score
