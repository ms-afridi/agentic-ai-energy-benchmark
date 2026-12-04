"""Exercises the real OllamaProvider + official client against a local mock of the Ollama HTTP API."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from providers.groq_provider import GroqProvider
from providers.ollama_provider import OllamaProvider

STATE = {"mode": "ok", "last_body": None}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send(200, {"models": [{"name": "qwen2.5:3b", "model": "qwen2.5:3b", "digest": "abcdef1234567890", "size": 1}]})
        elif self.path == "/api/version":
            self._send(200, {"version": "0.0-test"})
        else:
            self._send(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        STATE["last_body"] = body
        if STATE["mode"] == "error":
            self._send(404, {"error": "model 'x' not found"})
            return
        self._send(200, {"model": body["model"], "created_at": "2026-01-01T00:00:00Z", "done": True, "done_reason": "stop",
                         "message": {"role": "assistant", "content": '{"category": "billing"}'},
                         "total_duration": 2_000_000_000, "load_duration": 500_000_000, "prompt_eval_count": 40,
                         "prompt_eval_duration": 300_000_000, "eval_count": 8, "eval_duration": 900_000_000})


@pytest.fixture(scope="module")
def server():
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_generate_parses_runtime_metadata(server):
    STATE["mode"] = "ok"
    p = OllamaProvider("qwen2.5:3b", host=server, timeout_s=10)
    r = p.generate("hi", system="sys", json_mode=True)
    assert r.error is None and r.text == '{"category": "billing"}'
    assert (r.prompt_tokens, r.completion_tokens, r.token_source) == (40, 8, "runtime_reported")
    assert r.total_duration_s == 2.0 and r.load_duration_s == 0.5 and r.prompt_eval_s == 0.3 and r.generation_s == 0.9
    assert STATE["last_body"]["format"] == "json" and STATE["last_body"]["options"]["temperature"] == 0.0


def test_availability_and_version(server):
    assert OllamaProvider("qwen2.5:3b", host=server).is_available()[0]
    ok, msg = OllamaProvider("missing:1b", host=server).is_available()
    assert not ok and "ollama pull" in msg
    assert OllamaProvider("qwen2.5:3b", host=server).model_version() == "digest:abcdef123456"


def test_errors_are_returned_not_raised(server):
    STATE["mode"] = "error"
    r = OllamaProvider("qwen2.5:3b", host=server, timeout_s=5).generate("hi")
    assert r.error and r.text == ""
    STATE["mode"] = "ok"
    dead = OllamaProvider("qwen2.5:3b", host="http://127.0.0.1:9", timeout_s=2)
    assert dead.generate("hi").error and not dead.is_available()[0]


def test_groq_disabled_by_default_and_no_key_needed(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    g = GroqProvider("m")
    assert not g.is_available()[0] and g.generate("x").error
    monkeypatch.setenv("GROQ_API_KEY", "secret-value")
    g2 = GroqProvider("m", enabled=True)
    assert g2.is_available()[0]
    assert "secret-value" not in g2.energy_note
