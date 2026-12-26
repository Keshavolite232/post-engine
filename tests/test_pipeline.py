"""End-to-end offline test (from the linkedin_engine folder):
    python -m tests.test_pipeline                                  # Gemini backend (default)
    $env:ENGINE_BACKEND="ollama"; python -m tests.test_pipeline    # local model backend
    $env:ENGINE_BACKEND="claude"; python -m tests.test_pipeline    # Claude API backend
"""
import io
import os
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["ENGINE_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ["ANTHROPIC_API_KEY"] = "fake"

from tests import fakes  # noqa: E402

os.environ["ANTHROPIC_BASE_URL"] = f"http://127.0.0.1:{fakes.API_PORT}"
os.environ["OLLAMA_URL"] = f"http://127.0.0.1:{fakes.API_PORT}"
os.environ["GEMINI_URL"] = f"http://127.0.0.1:{fakes.API_PORT}"
os.environ["GEMINI_API_KEY"] = "fake"
os.environ["GEMINI_MIN_GAP"] = "0"
os.environ["APP_PASSWORD"] = "test-pw"
fakes.start()

from engine import discovery, generator, indexer, llm  # noqa: E402
from engine.db import connect, get_profile  # noqa: E402

CLAUDE = llm.BACKEND == "claude"
if not CLAUDE:  # stand in for the free internet search
    discovery._free_search = lambda queries, source, log=print: [
        {**r, "source": source} for r in fakes.SEARCH_RESULTS
        if ("linkedin.com" in r["url"]) == (source == "linkedin")
    ]

S = f"http://127.0.0.1:{fakes.SITE_PORT}"
SHARES = f'''Date,ShareLink,ShareCommentary,SharedUrl,MediaUrl,Visibility
2026-11-02 09:00:00,https://www.linkedin.com/feed/update/urn:li:share:1,"Ten days to close the books in 2026?

Reconciliation is still the bottleneck. ""Automate it"" isn't a strategy.",{S}/a1,,MEMBER_NETWORK
2026-10-15 09:00:00,https://www.linkedin.com/feed/update/urn:li:share:2,"Every ERP migration I've seen underestimated data cleansing. Every single one.",{S}/a2,,MEMBER_NETWORK
2026-09-20 09:00:00,https://www.linkedin.com/feed/update/urn:li:share:3,"AP automation is finally getting good. Worth a read: {S}/a3",,,MEMBER_NETWORK
'''
COMMENTS = '''Date,Link,Message
2026-11-05 10:00:00,https://www.linkedin.com/feed/update/urn:li:activity:9,"Strong point on controls - audit trails matter more than speed."
'''

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w") as z:
    z.writestr("Basic_LinkedInDataExport/Shares.csv", SHARES)
    z.writestr("Basic_LinkedInDataExport/Comments.csv", COMMENTS)

added = indexer.import_export("export.zip", buf.getvalue())
assert added == {"share": 3, "comment": 1}, added
assert indexer.import_export("export.zip", buf.getvalue()) == {"share": 0, "comment": 0}  # idempotent

indexer.run_index()
with connect() as c:
    rows = c.execute("SELECT * FROM posts ORDER BY id").fetchall()
assert all(r["analysis"] for r in rows), "every post analysed"
assert rows[2]["article_url"].endswith("/a3"), "URL pulled from post text"
assert sum(bool(r["article_text"]) for r in rows) == 3, "three articles crawled"
assert '"Automate it"' in rows[0]["text"]
assert get_profile()["search_queries"]

discovery.discover(sources=("web", "linkedin"))
with connect() as c:
    cands = {r["url"]: r for r in c.execute("SELECT * FROM candidates")}
new1, new2 = cands[f"{S}/new1"], cands[f"{S}/new2"]
li = [r for u, r in cands.items() if "linkedin.com" in u][0]
assert new1["text"] and new1["similarity"] > new2["similarity"], (new1["similarity"], new2["similarity"])
assert li["text"] is None, "linkedin pages must not be crawled"
assert new1["final_score"] is not None

did = generator.generate(new1["id"])
with connect() as c:
    assert c.execute("SELECT data FROM drafts WHERE id=?", (did,)).fetchone()

# request shape sent to the model
r0 = fakes.REQUESTS[0]
if CLAUDE:
    assert r0["body"]["model"] == "claude-opus-5-5"
    assert r0["body"]["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in r0["headers"].get("anthropic-beta", "")
    assert r0["body"]["output_config"]["effort"] and r0["body"]["output_config"]["format"]
    ws = [r for r in fakes.REQUESTS if r["body"].get("tools")]
    assert any(t.get("allowed_domains") == ["linkedin.com"] for r in ws for t in r["body"]["tools"])
elif llm.BACKEND == "ollama":
    assert all(r["path"] == "/api/chat" for r in fakes.REQUESTS), "no paid API calls"
    assert r0["body"]["model"] == "qwen3:8b" and r0["body"]["format"]["type"] == "object"
    assert r0["body"]["options"]["num_ctx"] == 16384
    gen = fakes.REQUESTS[-1]["body"]
    assert gen["think"] is True and r0["body"]["think"] is False
else:  # gemini
    assert all(r["path"].endswith("/models/gemini-3.8-flash:generateContent") for r in fakes.REQUESTS)
    assert r0["headers"].get("x-goog-api-key") == "fake"
    assert r0["body"]["system_instruction"]["parts"][0]["text"]
    gen = fakes.REQUESTS[-1]["body"]["generationConfig"]["thinkingConfig"]["thinkingLevel"]
    assert gen == "high" and r0["body"]["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "low"

# UI (Streamlit): password gate, all three pages render with real data, a button runs a job
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "streamlit_app.py")
at = AppTest.from_file(APP, default_timeout=60).run()
assert not at.exception and not at.sidebar.radio, "locked behind the password"
at.text_input[0].input("wrong").run()
assert at.error and not at.sidebar.radio
at.text_input[0].input("test-pw").run()
assert not at.exception, at.exception


def page_text(a):
    parts = [m.value for m in a.markdown] + [c.value for c in a.caption] + [c.value for c in a.code]
    return "\n".join(map(str, parts))


assert "Your interest" in [h.value for h in at.subheader][0] or "interest" in page_text(at)
at.sidebar.radio[0].set_value("2 · Find articles").run()
assert not at.exception, at.exception
assert "Continuous close" in page_text(at)
before = len(fakes.REQUESTS)
next(b for b in at.button if b.key and b.key.startswith("gen")).click().run()
assert not at.exception, at.exception
assert len(fakes.REQUESTS) == before + 1 and "fake post" in page_text(at), "Draft button generated drafts"
at.sidebar.radio[0].set_value("3 · Drafts").run()
assert not at.exception and "fake post" in page_text(at)
with connect() as c:
    assert c.execute("SELECT count(*) FROM drafts").fetchone()[0] == 2

print(f"OK [{llm.BACKEND}]  sims: relevant={new1['similarity']:.3f} irrelevant={new2['similarity']:.3f}; "
      f"{len(fakes.REQUESTS)} API calls")
