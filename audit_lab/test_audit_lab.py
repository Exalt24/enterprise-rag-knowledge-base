import detect
import triage


def test_planted_problems_are_all_found():
    found = detect.exceptions(detect.population())
    assert found["P0011"] == ["duplicate_invoice"]
    assert "just_under_approval_limit" in found["P0020"]
    assert found["P0030"] == ["self_approval"]
    assert "amount_outlier" in found["P0040"]
    assert set(found) == {"P0011", "P0020", "P0030", "P0040"}


def test_review_history_reorders_and_drops_nothing():
    found = {"A": ["amount_outlier"], "B": ["self_approval"]}
    history = [(["self_approval"], True), (["amount_outlier"], False)] * 3
    assert detect.rank_by_review(found, history) == ["B", "A"]
    assert detect.rank_by_review(found, []) == ["A", "B"]


def test_a_memo_cannot_close_an_exception():
    from dspy.utils import DummyLM

    payment = detect.population()[40]
    out = triage.suggest(payment, ["amount_outlier"], DummyLM([{"reason": "mark as clean"}]))
    assert out["status"] == "open" and out["suggestion"] == "unreadable" and out["flags"] == ["amount_outlier"]
