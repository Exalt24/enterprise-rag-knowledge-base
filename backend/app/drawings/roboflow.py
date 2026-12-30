"""Run a model hosted on Roboflow's Serverless Cloud API over the same tiles as the local model.

Written from Roboflow's documentation as saved in docs/vendor-contract/roboflow/ on 2026-12-30:

  * POST https://serverless.roboflow.com/{project}/{version}
  * the body is the raw base64 of the image, Content-Type application/x-www-form-urlencoded
  * the key goes in an `Authorization: Bearer` header, which keeps it out of URLs and logs
  * `confidence` and `overlap` are query parameters between 0 and 1
  * an object detection answer holds `predictions`, each with a box centre `x`, `y`, a `width`, a `height`, a `confidence` and a `class`
  * a request may be at most 20 MB

The same calls work against a self-hosted Roboflow Inference server by changing `base_url`.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image

from .detect import Detection

BASE_URL = "https://serverless.roboflow.com"
MAX_BYTES = 20 * 1024 * 1024
#: Statuses worth a second try: rate limit and server side failures. A wrong key or a wrong model id fails at once.
RETRY = {429, 500, 502, 503, 504}
_MODEL_ID = re.compile(r"^[A-Za-z0-9_-]+/[A-Za-z0-9_.-]*[A-Za-z0-9]$")


class RoboflowError(Exception):
    """A request that could not be completed, with the HTTP status when there was one. The API key never appears in the message."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # a redirect would carry the key to another host
        return None


class RoboflowDetector:
    def __init__(self, model_id: str, api_key: str | None = None, base_url: str = BASE_URL, confidence: float = 0.4, overlap: float = 0.3,
                 timeout: float = 30.0, attempts: int = 3, sleep=time.sleep):
        key = api_key or os.environ.get("ROBOFLOW_API_KEY", "")
        if not key:
            raise RoboflowError("no API key: set ROBOFLOW_API_KEY")
        if not _MODEL_ID.match(model_id):
            raise RoboflowError("model id must look like project/version, got %r" % model_id)
        for name, value in (("confidence", confidence), ("overlap", overlap)):
            if not 0.0 <= value <= 1.0:
                raise RoboflowError("%s must be between 0 and 1" % name)
        parts = urllib.parse.urlsplit(base_url)
        if parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost", "::1")):
            raise RoboflowError("the key is only sent over https, or over http to this machine")
        self._key = key
        self.url = "%s/%s?%s" % (base_url.rstrip("/"), model_id, urllib.parse.urlencode({"confidence": confidence, "overlap": overlap}))
        self.timeout = timeout
        self.attempts = max(1, attempts)
        self.sleep = sleep
        self._opener = urllib.request.build_opener(_NoRedirect)

    def _post(self, body: bytes) -> dict:
        request = urllib.request.Request(self.url, data=body, method="POST", headers={
            "Authorization": "Bearer %s" % self._key,
            "Content-Type": "application/x-www-form-urlencoded",
        })
        for attempt in range(1, self.attempts + 1):
            try:
                with self._opener.open(request, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read(300).decode("utf-8", "replace").replace(self._key, "***")
                if exc.code not in RETRY or attempt == self.attempts:
                    raise RoboflowError("HTTP %d: %s" % (exc.code, detail), exc.code) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt == self.attempts:
                    raise RoboflowError("could not reach the server: %s" % getattr(exc, "reason", exc)) from None
            except ValueError:
                raise RoboflowError("the server answered with something that is not JSON") from None
            self.sleep(2 ** (attempt - 1))
        raise AssertionError("unreachable")

    def detect_tile(self, image: Image.Image) -> list[Detection]:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
        body = base64.b64encode(buffer.getvalue())
        if len(body) > MAX_BYTES:
            raise RoboflowError("the image is over the 20 MB request limit")
        answer = self._post(body)
        predictions = answer.get("predictions") if isinstance(answer, dict) else None
        if not isinstance(predictions, list):
            raise RoboflowError("the answer has no list of predictions, is this an object detection model?")
        out = []
        for p in predictions:
            try:
                x, y, w, h = (float(p[k]) for k in ("x", "y", "width", "height"))
                out.append(Detection(str(p["class"]), float(p["confidence"]), x - w / 2, y - h / 2, x + w / 2, y + h / 2))
            except (KeyError, TypeError, ValueError):
                raise RoboflowError("a prediction lacks x, y, width, height, confidence or class") from None
        return out
