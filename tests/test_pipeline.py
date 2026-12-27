"""End-to-end offline test (from the project folder):
    python -m tests.test_pipeline                                  # Gemini backend (default)
    $env:ENGINE_BACKEND="ollama"; python -m tests.test_pipeline    # local model backend
    $env:ENGINE_BACKEND="claude"; python -m tests.test_pipeline    # Claude API backend
"""
import io
import json
import os
import sys
import tempfile
import time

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

from PIL import Image  # noqa: E402

from engine import llm, writer  # noqa: E402
from engine.db import connect  # noqa: E402

S = f"http://127.0.0.1:{fakes.SITE_PORT}"
searched = []
writer.search_news = lambda q, n=6: searched.append(q) or [{"url": f"{S}/new1", "title": ""}]


def last_prompt():
    return json.dumps(fakes.REQUESTS[-1]["body"])


# a big RGBA picture, to check it gets shrunk and converted
buf = io.BytesIO()
Image.new("RGBA", (3000, 2000), (200, 30, 30, 255)).save(buf, "PNG")
png = buf.getvalue()

# 1. keywords + links + picture
aid = writer.create_article("month-end close automation",
                            [f"{S}/a1", "https://www.linkedin.com/pulse/someone", f"{S}/private/x", ""],
                            [("image/png", png)])
a = writer.get_article(aid)
assert a["title"] and a["body"] and a["chat"][0]["role"] == "assistant"
assert [s["url"] for s in a["sources"]] == [f"{S}/a1"], a["sources"]
assert len(a["problems"]) == 2 and any("robots" in p for p in a["problems"]), a["problems"]
assert not searched, "no news search when links were given"
p = last_prompt()
assert "month-end close automation" in p and "close cycles averaging ten days" in p, "source text sent"
if llm.SUPPORTS_IMAGES:
    assert len(a["images"]) == 1 and a["images"][0]["mime"] == "image/jpeg"
    assert len(a["images"][0]["data"]) < len(png)
    w, h = Image.open(io.BytesIO(a["images"][0]["data"])).size
    assert max(w, h) <= 1600
    key = "inline_data" if llm.BACKEND == "gemini" else '"type": "image"'
    assert key in p, "picture sent to the model"
else:  # local model: picture kept with the article but not sent to the model
    assert len(a["images"]) == 1 and '"images"' not in p and "base64" not in p

# 2. keywords only -> searches news for sources
aid2 = writer.create_article("continuous close\nmore notes here", [], [])
assert searched == ["continuous close"]
assert writer.get_article(aid2)["sources"][0]["url"] == f"{S}/new1"

# 3. nothing given -> clear error, no model call
n = len(fakes.REQUESTS)
try:
    writer.create_article("  ", [""], [])
    raise AssertionError("should have refused empty input")
except ValueError:
    pass
assert len(fakes.REQUESTS) == n

# 4. chat revision
writer.revise(aid, "make it shorter")
a = writer.get_article(aid)
assert [m["role"] for m in a["chat"]] == ["assistant", "user", "assistant"]
assert a["chat"][1]["text"] == "make it shorter"
p = last_prompt()
assert "make it shorter" in p and "current_article" in p and "close cycles averaging" in p
if llm.SUPPORTS_IMAGES:
    assert ("inline_data" if llm.BACKEND == "gemini" else '"type": "image"') in p, "pictures resent on revise"

# 5. request shape per backend
r0 = fakes.REQUESTS[0]
if llm.BACKEND == "claude":
    assert r0["body"]["model"] == "claude-opus-5-5" and r0["body"]["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in r0["headers"].get("anthropic-beta", "")
    assert r0["body"]["output_config"]["effort"] == "high"
elif llm.BACKEND == "ollama":
    assert all(r["path"] == "/api/chat" for r in fakes.REQUESTS)
    assert r0["body"]["model"] == "qwen3:8b" and r0["body"]["think"] is True
else:
    assert all(r["path"].endswith("/models/gemini-3.8-flash:generateContent") for r in fakes.REQUESTS)
    assert r0["headers"].get("x-goog-api-key") == "fake"
    assert r0["body"]["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "high"

# 6. the web page: password, generate from the form, revise through chat
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "streamlit_app.py")
at = AppTest.from_file(APP, default_timeout=60).run()
assert not at.exception and not at.sidebar.button, "locked behind the password"
at.text_input[0].input("wrong").run()
assert at.error
at.text_input[0].input("test-pw").run()
assert not at.exception, at.exception
assert any(b.label == "Generate article" for b in at.button)
at.text_area[0].input("finance automation")
at.text_area[1].input(f"{S}/a2")
next(b for b in at.button if b.label == "Generate article").click().run()
assert not at.exception, at.exception
md = "\n".join(m.value for m in at.markdown)
assert "fake title" in md and "fake body" in md, md[:300]
n = len(fakes.REQUESTS)
at.chat_input[0].set_value("add a section on costs").run()
assert not at.exception, at.exception
assert len(fakes.REQUESTS) == n + 1
with connect() as c:
    newest = c.execute("SELECT chat FROM articles ORDER BY id DESC LIMIT 1").fetchone()[0]
assert "add a section on costs" in newest
past = [b for b in at.sidebar.button if b.key and b.key.startswith("open")]
assert len(past) == 3, "sidebar lists all articles"

# 7. LinkedIn finder: filters, dates, comment drafts
from engine import linkedin  # noqa: E402

now_id = (int(time.time() * 1000) - 86400_000) << 22
old_id = 1600000000000 << 22
HITS = [
    {"href": f"https://fr.linkedin.com/posts/jo_close-activity-{now_id}-ab?utm=1", "title": "Finance automation wins", "body": "Our close got faster"},
    {"href": f"https://www.linkedin.com/posts/al_x-activity-{old_id}-cd", "title": "Finance automation old", "body": ""},
    {"href": "https://www.linkedin.com/pulse/finance-automation-guide", "title": "Finance automation guide", "body": "Steps"},
    {"href": "https://www.linkedin.com/posts/job-ad", "title": "Jobs in Dakar", "body": "Apply now"},
    {"href": "https://www.linkedin.com/in/someone", "title": "Finance automation person", "body": ""},
    {"href": "https://linkedin.com.evil.test/posts/x", "title": "Finance automation", "body": ""},
]
linkedin._search = lambda q, b, t: HITS
linkedin.time = type("T", (), {"sleep": staticmethod(lambda s: None)})
posts = linkedin.find_posts(["finance automation", " "])
assert [p["kind"] for p in posts] == ["post", "article"], posts
assert posts[0]["url"].startswith("https://www.linkedin.com/posts/jo_close") and "?" not in posts[0]["url"]
assert posts[0]["date"] and not posts[1]["date"]
assert len(linkedin.find_posts(["finance automation"], recent_only=False)) == 3, "older post kept"

next(b for b in at.sidebar.button if "LinkedIn" in b.label).click().run()
assert not at.exception, at.exception
at.text_area(key="topics").input("finance automation")
next(b for b in at.button if b.label == "Find posts").click().run()
assert not at.exception, at.exception
n = len(fakes.REQUESTS)
next(b for b in at.button if b.label == "Draft comments").click().run()
assert not at.exception, at.exception
assert len(fakes.REQUESTS) == n + 1 and "Our close got faster" in last_prompt()
assert sum("fake comments" in c.value for c in at.code) == 3
at.sidebar.button[0].click().run()
assert any(b.label == "Generate article" for b in at.button), "New article leaves the LinkedIn page"
assert any(b.label == "Find posts" for b in at.button), "finder is on the first page too"
at.text_area(key="topics").input("finance automation")
next(b for b in at.button if b.label == "Find posts").click().run()
assert not at.exception, at.exception
next(b for b in at.button if b.label == "Draft comments").click().run()
assert not at.exception and sum("fake comments" in c.value for c in at.code) == 3
assert any(b.label == "Generate article" for b in at.button), "still on the first page"

print(f"OK [{llm.BACKEND}]  {len(fakes.REQUESTS)} model calls")
