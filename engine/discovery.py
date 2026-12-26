"""PART 2 - Find new articles similar to the ones you usually respond to.

Sources:
  web      - recent news articles (free metasearch; Claude's web search on the paid backend)
  linkedin - public LinkedIn articles/posts that search engines index. We read search
             results only; we never log in to or crawl LinkedIn ourselves.
  rss      - any RSS/Atom feeds you list (trade publications, newsletters, blogs)

Ranking = TF-IDF similarity to the articles you've engaged with, then the LLM re-ranks
the shortlist against your interest profile and suggests an angle for each.
"""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import List

from pydantic import BaseModel

from . import crawler, llm
from .db import connect, get_profile
from .similarity import TfIdf, centroid, cosine

SEARCH_SYSTEM = (
    "You are a research assistant finding fresh, substantive articles for a LinkedIn author to "
    "respond to. Prefer original reporting, research, data and strong opinion pieces from the "
    "last 30 days. Skip listicles, press-release rewrites, paywalled stubs and anything the "
    "author already shared."
)


def _free_search(queries, source, per_query=6, log=print):
    """Free search (no API key) through the `ddgs` metasearch library.
    web      -> recent news articles (last month)
    linkedin -> public LinkedIn articles/posts that search engines have indexed
    """
    from ddgs import DDGS

    d = DDGS()
    out = []
    for q in queries[:10]:
        try:
            if source == "linkedin":
                # Free search engines are flaky; try several until one returns real LinkedIn links.
                attempts = [(f"{q} site:linkedin.com", b) for b in ("yahoo", "auto", "brave")]
                attempts.append((f"linkedin pulse {q}", "yahoo"))
                for query, backend in attempts:
                    try:
                        hits = d.text(query, max_results=per_query * 2, backend=backend)
                    except Exception:
                        continue
                    found = []
                    for h in hits:
                        url = re.sub(r"^https?://[a-z]{2}\.linkedin\.com", "https://www.linkedin.com",
                                     h.get("href", "")).split("?")[0]
                        if re.match(r"https://www\.linkedin\.com/(pulse|posts)/", url):
                            found.append({"url": url, "title": h.get("title", ""),
                                          "summary": h.get("body", ""), "published": ""})
                    if found:
                        out += found[:per_query]
                        break
                    time.sleep(1)
            else:
                hits = d.news(q, max_results=per_query, timelimit="m")
                for h in hits:
                    if h.get("url", "").startswith("http"):
                        out.append({"url": h["url"], "title": h.get("title", ""), "summary": h.get("body", ""),
                                    "published": (h.get("date") or "")[:10]})
        except Exception as e:  # "no results" or rate limiting - skip this query
            log(f"  search '{q[:40]}' ({source}): {str(e)[:80]}")
        time.sleep(1.5)  # be gentle with the search engines
    for i in out:
        i["source"] = source
    return out


def _search(profile, queries, source, per_source=12, log=print):
    if llm.BACKEND != "claude":
        return _free_search(queries, source, log=log)
    domains = ["linkedin.com"] if source == "linkedin" else None
    where = (
        "Search only LinkedIn (public articles at linkedin.com/pulse and public posts)."
        if source == "linkedin"
        else "Search the open web."
    )
    prompt = (
        f"Today is {date.today().isoformat()}. {where}\n\n"
        f"Author profile:\n{profile['summary']}\n"
        f"Topics: {', '.join(t['name'] for t in profile['topics'])}\n"
        f"What their favourite articles have in common: {'; '.join(profile['article_traits'])}\n"
        f"Avoid: {', '.join(profile.get('avoid_topics') or []) or 'n/a'}\n\n"
        f"Starting queries (adapt freely):\n- " + "\n- ".join(queries) + "\n\n"
        f"Find up to {per_source} distinct articles. Reply with ONLY a JSON array of objects "
        '{"url": str, "title": str, "summary": str (2-3 sentences on what the piece actually says), '
        '"published": str (date if known, else "")}.'
    )
    text, seen = llm.claude_web_search(SEARCH_SYSTEM, prompt, allowed_domains=domains, max_uses=6)
    items = [i for i in llm.extract_json_array(text) if isinstance(i, dict) and i.get("url")]
    if not items:  # fall back to raw search hits if the model didn't return JSON
        items = [{"url": u, "title": t, "summary": "", "published": ""} for u, t in seen[:per_source]]
    for i in items:
        i["source"] = source
    return items


def _rss(feeds, profile):
    words = {w.lower() for t in profile["topics"] for w in t["name"].split() if len(w) > 3}
    out = []
    for f in feeds:
        try:
            for it in crawler.fetch_rss(f):
                blob = (it["title"] + " " + it["summary"]).lower()
                if any(w in blob for w in words):
                    it["source"] = "rss"
                    out.append(it)
        except Exception as e:  # a bad feed shouldn't stop discovery
            print(f"RSS failed for {f}: {e}")
    return out[:40]


class Rerank(BaseModel):
    candidate_id: int
    relevance: int          # 0-10: how likely the author is to want to respond to this
    reason: str             # one sentence, specific to this author
    suggested_angle: str    # the take the author could add, in one sentence


class RerankBatch(BaseModel):
    items: List[Rerank]


LOCAL = llm.SMALL_CONTEXT


def discover(sources=("web", "linkedin"), feeds=(), queries=None, log=print, shortlist=12 if LOCAL else 20):
    profile = get_profile()
    if not profile:
        raise ValueError("Build the index/profile first (Part 1).")
    queries = queries or profile["search_queries"]

    with connect() as c:
        known = {r[0] for r in c.execute("SELECT url FROM candidates")}
        known |= {r[0] for r in c.execute("SELECT article_url FROM posts WHERE article_url IS NOT NULL")}
        engaged = c.execute(
            "SELECT article_title, article_text, text FROM posts WHERE kind='share'"
        ).fetchall()

    found = []
    for s in sources:
        if s in ("web", "linkedin"):
            log(f"Searching {s}...")
            found += _search(profile, queries, s, log=log)
    if "rss" in sources and feeds:
        log(f"Reading {len(feeds)} RSS feeds...")
        found += _rss(feeds, profile)

    uniq = {}
    for f in found:
        u = f["url"].split("#")[0]
        if u not in known and u not in uniq:
            uniq[u] = {**f, "url": u}
    cands = list(uniq.values())
    log(f"{len(cands)} new candidates. Crawling article text...")

    def fill(c_):
        if not crawler.is_linkedin(c_["url"]):
            res = crawler.fetch_article(c_["url"])
            c_["text"] = res["text"]
            c_["title"] = c_.get("title") or res["title"]
        return c_

    with ThreadPoolExecutor(max_workers=6) as pool:
        cands = list(pool.map(fill, cands))

    # --- similarity to what the user has engaged with
    engaged_docs = [
        f"{r['article_title'] or ''} {r['article_text'] or ''} {r['text']}" for r in engaged
    ]
    cand_docs = [f"{c_['title']} {c_.get('summary', '')} {c_.get('text') or ''}" for c_ in cands]
    model = TfIdf(engaged_docs + cand_docs)
    evecs = [model.vec(d) for d in engaged_docs] or [{}]
    cent = centroid(evecs)
    for c_, doc in zip(cands, cand_docs):
        v = model.vec(doc)
        c_["similarity"] = round(0.5 * max(cosine(v, e) for e in evecs) + 0.5 * cosine(v, cent), 4)

    with connect() as c:
        for c_ in cands:
            cur = c.execute(
                "INSERT OR IGNORE INTO candidates (url, title, source, summary, published, text, similarity) "
                "VALUES (?,?,?,?,?,?,?)",
                (c_["url"], c_.get("title"), c_["source"], c_.get("summary"), c_.get("published"),
                 c_.get("text"), c_["similarity"]),
            )
            c_["id"] = cur.lastrowid

    # --- LLM re-rank of the shortlist
    top = sorted(cands, key=lambda x: x["similarity"], reverse=True)[:shortlist]
    if top:
        log(f"{llm.name()} is re-ranking the top {len(top)}...")
        excerpt = 600 if LOCAL else 1500
        blocks = "\n\n".join(
            f"<candidate id=\"{c_['id']}\" source=\"{c_['source']}\">\nTitle: {c_['title']}\n"
            f"Summary: {c_.get('summary') or ''}\nText excerpt: {(c_.get('text') or '')[:excerpt]}\n</candidate>"
            for c_ in top
        )
        prompt = (
            f"Author profile:\n{json.dumps({k: profile[k] for k in ('summary', 'topics', 'article_traits', 'avoid_topics')})}\n\n"
            f"Score every candidate below.\n\n{blocks}"
        )
        ranked = llm.structured(
            "You predict which articles a specific LinkedIn author would want to respond to. "
            "Be discerning: reserve 8-10 for articles squarely in their wheelhouse with room for a take.",
            prompt, RerankBatch, effort="medium",
        )
        sims = {c_["id"]: c_["similarity"] for c_ in top}
        max_sim = max(sims.values()) or 1
        with connect() as c:
            for r in ranked.items:
                if r.candidate_id not in sims:
                    continue
                final = 0.35 * (sims[r.candidate_id] / max_sim) + 0.65 * (r.relevance / 10)
                c.execute(
                    "UPDATE candidates SET llm_score=?, reason=?, angle=?, final_score=? WHERE id=?",
                    (r.relevance, r.reason, r.suggested_angle, round(final, 4), r.candidate_id),
                )
    log("Discovery done.")
