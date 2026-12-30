"""The Roboflow client against a stand-in server on this machine, written from docs/vendor-contract/roboflow/. No account, no key, no network."""
from __future__ import annotations

import base64
import io
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip("pypdfium2")

from PIL import Image

from app.drawings.__main__ import main
from app.drawings.detect import Detection, detect_page
from app.drawings.roboflow import RETRY, RoboflowDetector, RoboflowError

KEY = "stand-in-key-123"
ANSWER = {
    "inference_id": "stand-in", "time": 0.01, "image": {"width": 640, "height": 640},
    "predictions": [{"x": 100, "y": 60, "width": 40, "height": 20, "confidence": 0.9, "class": "door", "class_id": 0, "detection_id": "d1"}],
}


class Stand(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, body):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        parts = urlsplit(self.path)
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.server.seen.append({"path": parts.path, "query": parse_qs(parts.query), "headers": dict(self.headers), "body": body})
        if self.server.script:
            return self.reply(*self.server.script.pop(0))
        if self.headers.get("Authorization") != "Bearer " + KEY:
            return self.reply(401, {"message": "Unauthorized api_key " + (self.headers.get("Authorization") or "")})
        if parts.path != "/millwork/3":
            return self.reply(404, {"message": "no such model"})
        image = Image.open(io.BytesIO(base64.b64decode(body, validate=True)))
        assert image.size[0] > 0
        return self.reply(200, ANSWER)


@pytest.fixture()
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Stand)
    httpd.seen, httpd.script = [], []
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def client(server, **options):
    options.setdefault("api_key", KEY)
    options.setdefault("sleep", lambda seconds: None)
    return RoboflowDetector(options.pop("model", "millwork/3"), base_url="http://127.0.0.1:%d" % server.server_address[1], **options)


def tile():
    return Image.new("RGB", (640, 640), "white")


def test_the_request_matches_the_documented_shape(server):
    (found,) = client(server, confidence=0.5, overlap=0.3).detect_tile(tile())
    assert found == Detection("door", 0.9, 80, 50, 120, 70)
    (request,) = server.seen
    assert request["path"] == "/millwork/3" and request["query"] == {"confidence": ["0.5"], "overlap": ["0.3"]}
    assert request["headers"]["Authorization"] == "Bearer " + KEY
    assert request["headers"]["Content-Type"] == "application/x-www-form-urlencoded"
    assert KEY not in json.dumps(request["query"])
    assert Image.open(io.BytesIO(base64.b64decode(request["body"]))).size == (640, 640)


def test_a_wrong_key_fails_at_once_and_is_not_echoed(server):
    with pytest.raises(RoboflowError) as caught:
        client(server, api_key="wrong-key-999").detect_tile(tile())
    assert caught.value.status == 401 and len(server.seen) == 1
    assert "wrong-key-999" not in str(caught.value)


def test_retries_on_random_runs_of_failures(server):
    """Random sequences of statuses. Success comes exactly when a 200 arrives before the attempts run out or a status that is not worth a retry; waits grow."""
    for seed in range(120):
        rng = random.Random(seed)
        attempts = rng.randint(1, 5)
        statuses = [rng.choice(sorted(RETRY) + [200, 200, 400, 403, 413]) for _ in range(attempts + 2)]
        server.seen.clear()
        server.script[:] = [(s, ANSWER if s == 200 else {"message": "no " + KEY}) for s in statuses]
        waits = []
        detector = client(server, attempts=attempts, sleep=waits.append)
        used = next((i + 1 for i, s in enumerate(statuses[:attempts]) if s not in RETRY), attempts)
        final = statuses[used - 1]
        if final == 200:
            assert len(detector.detect_tile(tile())) == 1, "seed %d" % seed
        else:
            with pytest.raises(RoboflowError) as caught:
                detector.detect_tile(tile())
            assert caught.value.status == final and KEY not in str(caught.value), "seed %d" % seed
        assert len(server.seen) == used, "seed %d" % seed
        assert waits == [2 ** i for i in range(used - 1)], "seed %d" % seed
        server.script.clear()


@pytest.mark.parametrize("answer", [b"<html>", {"predictions": "none"}, {"top": "door"}, {"predictions": [{"x": 1}]}])
def test_an_answer_that_is_not_detections_is_an_error(server, answer):
    server.script.append((200, answer))
    with pytest.raises(RoboflowError):
        client(server).detect_tile(tile())


def test_the_key_is_not_sent_in_the_clear_or_followed_through_a_redirect(server):
    with pytest.raises(RoboflowError):
        RoboflowDetector("millwork/3", api_key=KEY, base_url="http://example.com")
    server.script.append((302, {}))
    with pytest.raises(RoboflowError) as caught:
        client(server).detect_tile(tile())
    assert caught.value.status == 302 and len(server.seen) == 1


@pytest.mark.parametrize("model", ["millwork", "millwork/3/x", "../etc/1", "millwork/..", "a b/1"])
def test_a_model_id_that_is_not_project_slash_version_is_refused(model):
    with pytest.raises(RoboflowError):
        RoboflowDetector(model, api_key=KEY)


def test_no_key_is_refused(monkeypatch):
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    with pytest.raises(RoboflowError):
        RoboflowDetector("millwork/3")


def test_a_whole_page_goes_through_the_same_tiling(server):
    found = detect_page(Image.new("RGB", (1000, 640), "white"), client(server))
    assert len(server.seen) == 2 and [(d.x0, d.y0) for d in found] == [(80, 50), (440, 50)]


def test_command_line_with_a_roboflow_model(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ROBOFLOW_API_KEY", KEY)
    plan = tmp_path / "plan.pdf"
    assert main(["sample", "--seed", "1", "--out", str(plan)]) == 0
    url = "http://127.0.0.1:%d" % server.server_address[1]
    assert main(["detect", str(plan), "--out", str(tmp_path / "out"), "--roboflow", "millwork/3", "--roboflow-url", url]) == 0
    assert json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))["model"] == "millwork/3"
    assert main(["detect", str(plan), "--out", str(tmp_path / "out"), "--roboflow", "millwork/9", "--roboflow-url", url]) == 2
    assert KEY not in capsys.readouterr().err
