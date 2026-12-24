import detect
import snowflake_check


def test_snowflake_sql_agrees_with_the_python_rules():
    rows = detect.population()
    expected = {(pid, reason) for pid, reasons in detect.exceptions(rows).items() for reason in reasons
                if reason in ("duplicate_invoice", "self_approval")}
    assert set(snowflake_check.run(rows)) == expected
