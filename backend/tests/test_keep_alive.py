import keep_alive

BOTH = {"QDRANT_URL": "https://q.example", "QDRANT_API_KEY": "k", "REDIS_URL": "redis://r.example:6379"}


def _boom(*_):
    raise ConnectionError("redis://user:password@r.example refused")


def test_both_alive_is_a_pass(capsys):
    assert keep_alive.run(BOTH, qdrant=lambda *_: "1 collection(s)", redis_ping=lambda *_: "0 key(s)") == 0
    assert capsys.readouterr().out.count("[OK]") == 2


def test_one_failure_fails_the_run_and_still_pings_the_other(capsys):
    assert keep_alive.run(BOTH, qdrant=_boom, redis_ping=lambda *_: "0 key(s)") == 1
    out = capsys.readouterr().out
    assert "[OK] Redis" in out and "[ERROR] Qdrant ping failed: ConnectionError" in out
    assert "password" not in out


def test_a_run_that_can_ping_nothing_is_not_green():
    assert keep_alive.run({}) == 1
