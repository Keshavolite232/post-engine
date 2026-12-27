"""Offline test doubles: a fake Claude API and a fake news site, so the whole pipeline
can be exercised without an API key or network. Not used in normal operation."""
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

API_PORT = int(os.environ.get("FAKE_API_PORT", "8799"))
SITE_PORT = int(os.environ.get("FAKE_SITE_PORT", "8765"))  # change both to run tests side by side
REQUESTS = []  # captured API request bodies + headers

ARTICLES = {
    "/a1": ("Why month-end close still takes 10 days", "Finance teams report close cycles averaging ten days. Automation of reconciliations cut close time by forty percent at surveyed firms. " * 5),
    "/a2": ("ERP migrations: the hidden costs", "ERP migration projects overrun budgets because data cleansing and reconciliation are underestimated by finance leaders. " * 5),
    "/a3": ("AI in accounts payable", "Accounts payable teams use machine learning to match invoices and reduce manual reconciliation work in finance operations. " * 5),
    "/new1": ("Continuous close: finance teams ditch month-end", "A new survey shows finance teams adopting continuous close and automated reconciliation to shorten month-end close cycles. " * 5),
    "/new2": ("Celebrity chef opens restaurant", "A celebrity chef opened a new restaurant downtown with a tasting menu. " * 5),
}


SEARCH_RESULTS = [
    {"url": f"http://127.0.0.1:{SITE_PORT}/new1", "title": "", "summary": "Continuous close survey.", "published": "2026-12-01"},
    {"url": f"http://127.0.0.1:{SITE_PORT}/new2", "title": "", "summary": "Restaurant news.", "published": ""},
    {"url": "https://www.linkedin.com/pulse/finance-close-automation-someone", "title": "Close automation lessons", "summary": "A controller on automating reconciliations.", "published": ""},
]


class Site(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_GET(self):
        if self.path == "/robots.txt":
            body, ctype = b"User-agent: *\nDisallow: /private\n", "text/plain"
        elif self.path in ARTICLES:
            t, txt = ARTICLES[self.path]
            body = f"<html><head><title>{t}</title><meta property='og:title' content='{t}'></head><body><nav>menu menu menu menu menu menu menu menu menu menu</nav><article><p>{txt}</p></article></body></html>".encode()
            ctype = "text/html"
        else:
            self.send_response(404); self.end_headers(); return
        self.send_response(200); self.send_header("content-type", ctype); self.end_headers(); self.wfile.write(body)


def _fill(schema, defs, prompt, key=None):
    if "$ref" in schema:
        return _fill(defs[schema["$ref"].split("/")[-1]], defs, prompt, key)
    if "anyOf" in schema:
        return _fill(schema["anyOf"][0], defs, prompt, key)
    t = schema.get("type")
    if t == "object":
        return {k: _fill(v, defs, prompt, k) for k, v in schema.get("properties", {}).items()}
    if t == "array":
        item = schema.get("items", {})
        ids = re.findall(r'(?:post_id|candidate id)=\\?"(\d+)', prompt)
        n = len(ids) if key in ("items",) and ids else 3
        out = []
        for i in range(n):
            v = _fill(item, defs, prompt, key)
            if isinstance(v, dict):
                for idk in ("post_id", "candidate_id"):
                    if idk in v and ids:
                        v[idk] = int(ids[i])
            out.append(v)
        return out
    if t == "integer":
        return 7
    if t == "number":
        return 0.5
    if t == "boolean":
        return True
    return f"fake {key or 'text'}"


class Api(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        REQUESTS.append({"path": self.path, "headers": dict(self.headers), "body": body})
        prompt = json.dumps(body.get("messages", []))
        if ":generateContent" in self.path:  # fake Gemini
            schema = body["generationConfig"]["responseFormat"]["text"]["schema"]
            assert "$defs" not in json.dumps(schema) and "$ref" not in json.dumps(schema)
            prompt = json.dumps(body["contents"])
            out = {"candidates": [{"content": {"role": "model", "parts": [
                {"text": "thinking about it...", "thought": True},
                {"text": json.dumps(_fill(schema, {}, prompt))}]}, "finishReason": "STOP"}]}
            data = json.dumps(out).encode()
            self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers(); self.wfile.write(data)
            return
        if self.path.startswith("/api/chat"):  # fake Ollama
            schema = body["format"]
            out = {"model": body["model"], "message": {"role": "assistant",
                   "content": json.dumps(_fill(schema, schema.get("$defs", {}), prompt))}, "done": True}
            data = json.dumps(out).encode()
            self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers(); self.wfile.write(data)
            return
        fmt = (body.get("output_config") or {}).get("format")
        if fmt:
            schema = fmt["schema"]
            text = json.dumps(_fill(schema, schema.get("$defs", {}), prompt))
        elif body.get("tools"):
            text = "Here you go:\n" + json.dumps(SEARCH_RESULTS)
        else:
            text = "ok"
        resp = {
            "id": "msg_fake", "type": "message", "role": "assistant", "model": body["model"],
            "content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 10},
        }
        data = json.dumps(resp).encode()
        self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers(); self.wfile.write(data)


def start():
    for cls, port in ((Site, SITE_PORT), (Api, API_PORT)):
        s = ThreadingHTTPServer(("127.0.0.1", port), cls)
        threading.Thread(target=s.serve_forever, daemon=True).start()
