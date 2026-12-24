"""Run the whole lab against the local services and print what each step returned."""
import json

import dspy

import detect
import evals
import graph
import triage


def main():
    rows = detect.population()
    found = detect.exceptions(rows)
    print("tested", len(rows), "payments, exceptions:", json.dumps(found))
    with graph.connect() as driver:
        graph.load(driver, rows, found, {"P0020": "approval-email-0020"})
        print("no evidence yet:", graph.without_evidence(driver))
    idx = evals.index()
    print("ragas:", evals.ragas_scores(idx))
    print("langsmith hit@2:", evals.langsmith_hits(idx))
    print("braintrust top1:", evals.braintrust_top1(idx))
    by_id = {p.pid: p for p in rows}
    lm = triage.local_model()
    for pid, reasons in found.items():
        print("triage:", triage.suggest(by_id[pid], reasons, lm))
    history = [(["self_approval"], True), (["amount_outlier"], False), (["duplicate_invoice"], True),
               (["amount_outlier"], False), (["just_under_approval_limit"], True)]
    print("review order:", detect.rank_by_review(found, history))
    print("dspy", dspy.__version__)


if __name__ == "__main__":
    main()
