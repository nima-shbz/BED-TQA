"""Live batch requests get authorization from the optional provider client."""

import sys
from types import SimpleNamespace
from contextlib import nullcontext
from io import BytesIO

from tqa_experiments import semantic_batch


def test_batch_uses_provider_headers_without_connecting(monkeypatch):
    def client(*, base_url):
        assert base_url == semantic_batch.API_ROOT
        return nullcontext(SimpleNamespace(auth_headers={"X-Local-Check": "ok"}))

    def offline(request, timeout):
        assert request.get_header("X-local-check") == "ok"
        assert request.get_method() == "GET"
        assert timeout > 0
        return BytesIO(b'{"status":"pending"}')

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=client))
    monkeypatch.setattr(semantic_batch.urllib.request, "urlopen", offline)
    assert semantic_batch._request_json("GET", "/batches/example") == {"status": "pending"}
