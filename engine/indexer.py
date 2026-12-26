"""PART 1 - Index your LinkedIn posts and the articles they responded to.

Source of truth is LinkedIn's own data export (Settings & Privacy -> Data privacy ->
Get a copy of your data). It contains Shares.csv (your posts, with the URL you shared)
and Comments.csv (your comments). LinkedIn's API does not let individual developers
read their own post history, and scraping linkedin.com breaks its User Agreement and
risks your account, so the export is the reliable and safe route.
"""
import csv
import io
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import List

from pydantic import BaseModel

from . import crawler, llm
from .db import connect, save_profile

# ---------------------------------------------------------------- import ----


def _rows_from_csv(raw: bytes):
    text = raw.decode("utf-8-sig", errors="replace")
    return list(csv.DictReader(io.StringIO(text)))


def _first_external_url(*texts):
    for t in texts:
        for u in crawler.extract_urls(t):
            if not crawler.is_linkedin(u):
                return u.rstrip(".,;")
    return None


def import_export(filename: str, raw: bytes) -> dict:
    """Accepts the export .zip, or Shares.csv / Comments.csv on their own."""
    files = {}
    if filename.lower().endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            for name in z.namelist():
                base = os.path.basename(name).lower()
                if base in ("shares.csv", "comments.csv"):
                    files[base] = z.read(name)
    else:
        files[os.path.basename(filename).lower()] = raw

    added = {"share": 0, "comment": 0}
    with connect() as c:
        for row in _rows_from_csv(files.get("shares.csv", b"")) if "shares.csv" in files else []:
            text = (row.get("ShareCommentary") or "").replace('""', '"').strip()
            shared = (row.get("SharedUrl") or "").strip() or _first_external_url(text)
            if not text and not shared:
                continue
            cur = c.execute(
                "INSERT OR IGNORE INTO posts (kind, date, post_url, text, article_url) VALUES (?,?,?,?,?)",
                ("share", row.get("Date"), row.get("ShareLink"), text or "(no commentary)", shared or None),
            )
            added["share"] += cur.rowcount
        for row in _rows_from_csv(files.get("comments.csv", b"")) if "comments.csv" in files else []:
            text = (row.get("Message") or "").strip()
            if not text:
                continue
            cur = c.execute(
                "INSERT OR IGNORE INTO posts (kind, date, post_url, text, article_url) VALUES (?,?,?,?,?)",
                ("comment", row.get("Date"), row.get("Link"), text, _first_external_url(text)),
            )
            added["comment"] += cur.rowcount
    if not files:
        raise ValueError("No Shares.csv or Comments.csv found in the upload.")
    return added


def add_manual(text: str, article_url: str = None, date: str = None):
    with connect() as c:
        c.execute(
            "INSERT OR IGNORE INTO posts (kind, date, text, article_url) VALUES ('share', ?, ?, ?)",
            (date, text.strip(), (article_url or "").strip() or _first_external_url(text)),
        )


# ----------------------------------------------------------------- crawl ----


def crawl_articles(log=print):
    with connect() as c:
        rows = c.execute(
            "SELECT id, article_url FROM posts WHERE article_url IS NOT NULL "
            "AND article_text IS NULL AND fetch_error IS NULL"
        ).fetchall()
    log(f"Crawling {len(rows)} shared articles...")

    def work(row):
        return row["id"], crawler.fetch_article(row["article_url"])

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(work, rows))
    with connect() as c:
        for pid, res in results:
            c.execute(
                "UPDATE posts SET article_url=?, article_title=?, article_text=?, fetch_error=? WHERE id=?",
                (res["url"], res["title"], res["text"], res["error"], pid),
            )
    ok = sum(1 for _, r in results if r["text"])
    log(f"Crawled {ok}/{len(results)} articles with readable text.")


# --------------------------------------------------------------- analyse ----


class PostAnalysis(BaseModel):
    post_id: int
    article_topic: str          # what the article/content was about, one sentence
    tags: List[str]             # 2-5 short topic tags
    article_type: str           # e.g. "industry news", "research/data", "opinion", "how-to", "product launch"
    user_angle: str             # the take the user added (agree/disagree/extend/personal lesson...)
    engagement_reason: str      # best guess why this piece made the user respond
    format_notes: str           # hook style, length, structure, hashtags/emojis


class AnalysisBatch(BaseModel):
    items: List[PostAnalysis]


ANALYSE_SYSTEM = (
    "You analyse a professional's LinkedIn activity to learn what content they react to and how "
    "they write. Be concrete and specific; avoid generic labels like 'business' or 'technology' "
    "when a sharper one fits (e.g. 'month-end close automation', 'ERP migration risk')."
)


LOCAL = llm.SMALL_CONTEXT
EXCERPT = 1500 if LOCAL else 3000          # article chars per post sent for analysis
BATCH = 4 if LOCAL else (15 if llm.BACKEND == "gemini" else 8)  # posts per analysis call
# (bigger batches on Gemini = fewer requests against the free tier's daily limit)


def _post_block(r) -> str:
    art = ""
    if r["article_title"] or r["article_text"]:
        art = (
            f"\nArticle title: {r['article_title'] or '(unknown)'}\n"
            f"Article excerpt:\n{(r['article_text'] or '')[:EXCERPT]}"
        )
    elif r["article_url"]:
        art = f"\nArticle URL (not readable): {r['article_url']}"
    kind = "POST" if r["kind"] == "share" else "COMMENT on someone else's post"
    return f"<item post_id=\"{r['id']}\" kind=\"{kind}\" date=\"{r['date'] or ''}\">\nUser wrote:\n{r['text']}{art}\n</item>"


def analyse_posts(log=print, batch_size=BATCH):
    with connect() as c:
        rows = c.execute("SELECT * FROM posts WHERE analysis IS NULL ORDER BY id").fetchall()
    log(f"Analysing {len(rows)} posts with {llm.name()}...")
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        prompt = (
            "Analyse each item below. Return one entry per item, using its post_id.\n\n"
            + "\n\n".join(_post_block(r) for r in batch)
        )
        result = llm.structured(ANALYSE_SYSTEM, prompt, AnalysisBatch, effort="low")
        ids = {r["id"] for r in batch}
        with connect() as c:
            for item in result.items:
                if item.post_id in ids:
                    c.execute("UPDATE posts SET analysis=? WHERE id=?", (item.model_dump_json(), item.post_id))
        missed = ids - {i.post_id for i in result.items}
        if missed:
            log(f"  (no analysis returned for posts {sorted(missed)}; they'll be retried next run)")
        log(f"  analysed {min(i + batch_size, len(rows))}/{len(rows)}")


# --------------------------------------------------------------- profile ----


class Topic(BaseModel):
    name: str
    weight: int                 # 1-10, how central to the user's activity
    description: str


class InterestProfile(BaseModel):
    summary: str                # who this person is professionally, as seen through their posts
    topics: List[Topic]
    article_traits: List[str]   # what makes an article "their kind of article"
    voice: str                  # how they write: tone, perspective, vocabulary
    structure_patterns: List[str]
    typical_length_words: int
    hashtag_style: str
    emoji_style: str
    dos: List[str]
    donts: List[str]
    avoid_topics: List[str]
    search_queries: List[str]   # 8-12 web search queries to find fresh articles they'd respond to


PROFILE_SYSTEM = (
    "You build an interest and voice profile of a LinkedIn author from their post history. "
    "The profile drives (1) a search for new articles they would want to respond to and "
    "(2) a ghost-writer imitating their voice, so be precise, evidence-based and specific."
)


def build_profile(log=print):
    with connect() as c:
        rows = c.execute(
            "SELECT * FROM posts WHERE analysis IS NOT NULL ORDER BY date DESC"
        ).fetchall()
    if not rows:
        raise ValueError("No analysed posts yet.")
    # Newest first; stop adding once the prompt budget is used (matters for local models).
    budget = llm.PROMPT_CHARS
    shares = [r for r in rows if r["kind"] == "share" and len(r["text"]) > 80]
    ex_list = []
    for r in shares[: 8 if LOCAL else 15]:
        if sum(map(len, ex_list)) + len(r["text"]) > budget * 0.4:
            break
        ex_list.append(r["text"])
    examples = "\n\n---\n\n".join(ex_list)
    lines = []
    for r in rows:
        a = json.loads(r["analysis"])
        line = json.dumps({"kind": r["kind"], "topic": a["article_topic"], "tags": a["tags"],
                           "type": a["article_type"], "angle": a["user_angle"],
                           "why": a["engagement_reason"], "format": a["format_notes"]})
        if sum(map(len, lines)) + len(line) > budget - len(examples) - 2000:
            break
        lines.append(line)
    analyses = "\n".join(lines)
    log(f"Profile built from {len(lines)} of {len(rows)} analysed posts (newest first).")
    prompt = (
        f"Per-post analyses ({len(lines)} items):\n{analyses}\n\n"
        f"Verbatim examples of the user's own posts:\n\n{examples}\n\n"
        "Build the profile. Weight topics by how often and how energetically the user engages. "
        "Search queries should be specific enough to surface fresh, substantive articles "
        "(not generic listicles)."
    )
    log("Building interest & voice profile...")
    profile = llm.structured(PROFILE_SYSTEM, prompt, InterestProfile, effort="high")
    save_profile(profile.model_dump())
    log("Profile saved.")
    return profile


def run_index(log=print):
    crawl_articles(log)
    analyse_posts(log)
    build_profile(log)
