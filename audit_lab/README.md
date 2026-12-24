# Audit evidence lab

A small assurance pipeline over a made up payment ledger. It tests every row instead of a sample, keeps the evidence as a knowledge graph and scores the policy retrieval three ways. Everything runs on one machine with no account.

## What it does

- `detect.py` tests all 600 payments for duplicate invoices, amounts just under the approval limit, self approval and robust outliers, then orders the open exceptions with a logistic regression fitted on earlier auditor verdicts. Nothing is dropped from the list.
- `graph.py` loads control, payment, vendor and evidence into Neo4j and asks which exceptions no document supports yet.
- `evals.py` indexes policy text in Pinecone Local with `nomic-embed-text`, then scores retrieval with Ragas (non-LLM context recall and precision), LangSmith `evaluate` with `upload_results=False` and Braintrust `Eval` with `no_send_logs=True`.
- `triage.py` is a DSPy signature over a local Ollama model. It only suggests. The memo field is treated as untrusted, an answer outside the rule list is thrown away and an exception stays open until a reviewer closes it.

## Run it

```bash
docker run -d --name lab-neo4j -p 7687:7687 -e NEO4J_AUTH=neo4j/lab-password-local neo4j:5
docker run -d --name lab-pinecone -e PORT=5081 -e INDEX_TYPE=serverless -e VECTOR_TYPE=dense -e DIMENSION=768 -e METRIC=cosine -p 5081:5081 ghcr.io/pinecone-io/pinecone-index:latest
ollama pull nomic-embed-text && ollama pull qwen3.5:4b
pip install -r requirements.txt
pytest -q
python run.py
```

## One run, 2026-12-24

Four planted problems, four found. Three exceptions had no supporting document in the graph. Retrieval found the right policy on all five questions, which says the wiring works and nothing about quality at this size. The LangSmith and Braintrust runs stayed local, so neither hosted dashboard was used.
