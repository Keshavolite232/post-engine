"""Web UI for Streamlit Community Cloud (free hosting). Run locally:  streamlit run streamlit_app.py"""
import hmac
import json
import os
import shutil
import tempfile

import streamlit as st

st.set_page_config(page_title="LinkedIn Post Engine", page_icon="✍️", layout="wide")

# Secrets set in Streamlit Cloud (GEMINI_API_KEY, APP_PASSWORD, ...) become environment
# variables before the engine reads its settings.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float)):
            os.environ.setdefault(_k, str(_v))
except Exception:  # no secrets configured (e.g. running locally)
    pass

from engine import crawler, db as dbmod, discovery, generator, indexer, llm  # noqa: E402
from engine.db import connect, get_profile  # noqa: E402

# ---- optional password (Streamlit's own "only specific people" sharing is better) -
PW = os.environ.get("APP_PASSWORD", "")
if PW and not st.session_state.get("ok"):
    st.title("LinkedIn Post Engine")
    entered = st.text_input("Password", type="password")
    if entered:
        if hmac.compare_digest(entered, PW):
            st.session_state.ok = True
            st.rerun()
        st.error("Wrong password.")
    st.stop()


def run(label, fn, *args, **kw):
    """Run a job with a live progress log. Keep this tab open until it finishes."""
    with st.status(label, expanded=True) as box:
        try:
            out = fn(*args, log=box.write, **kw)
            box.update(label=label + " — done", state="complete")
            return out
        except Exception as e:
            box.update(label=label + " — failed", state="error")
            st.error(f"{e.__class__.__name__}: {e}")


def link(title, url):
    title = (title or url).replace("[", "(").replace("]", ")")
    return f"[{title}]({url})" if url.startswith("https://") else f"{title} — {url}"


def show_drafts(row):
    data = json.loads(row["data"])
    for i, d in enumerate(data["drafts"], 1):
        st.markdown(f"**{i}. {d['angle']}** — _{d['why_it_fits']}_")
        st.code(d["post"], language=None, wrap_lines=True)  # has a copy button
        if d.get("placeholders"):
            st.caption("Fill in: " + " · ".join(d["placeholders"]))
    if data.get("first_comment"):
        st.caption("First comment: " + data["first_comment"])


# ---- sidebar: navigation, backup/restore ---------------------------------------
with st.sidebar:
    st.title("✍️ Post Engine")
    page = st.radio("Step", ["1 · My posts", "2 · Find articles", "3 · Drafts"], label_visibility="collapsed")
    st.caption(f"Model: {llm.name()}")
    st.divider()
    st.caption("Free hosting can wipe saved data when the app restarts or goes to sleep. "
               "Download a backup after big changes.")
    with connect():
        pass
    with open(dbmod.DB_PATH, "rb") as f:
        st.download_button("Download backup", f.read(), "post-engine-backup.db", use_container_width=True)
    up = st.file_uploader("Restore a backup", type=["db"], key="restore")
    if up and st.button("Restore it", use_container_width=True):
        raw = up.getvalue()
        if not raw.startswith(b"SQLite format 3\x00"):
            st.error("That file isn't a Post Engine backup.")
        else:
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(dbmod.DB_PATH))
            with os.fdopen(fd, "wb") as out:
                out.write(raw)
            shutil.move(tmp, dbmod.DB_PATH)
            st.success("Backup restored.")

profile = get_profile()

# ---- 1 · index -------------------------------------------------------------------
if page.startswith("1"):
    st.header("1 · Index your LinkedIn posts")
    st.caption("Get your data from LinkedIn: **Me → Settings & Privacy → Data privacy → Get a copy of your data** "
               "(choose Posts/Shares and Comments, or the full archive). Upload the .zip or Shares.csv.")
    f = st.file_uploader("LinkedIn export (.zip or .csv)", type=["zip", "csv"])
    if f and st.button("Import"):
        try:
            added = indexer.import_export(f.name, f.getvalue())
            st.success(f"Imported {added['share']} new posts and {added['comment']} new comments.")
        except Exception as e:
            st.error(str(e))
    with st.expander("…or add a post by hand"):
        with st.form("manual", clear_on_submit=True):
            text = st.text_area("Your post text")
            url = st.text_input("URL of the article it responded to (optional)")
            if st.form_submit_button("Add") and text.strip():
                indexer.add_manual(text, url)
                st.success("Added.")

    with connect() as c:
        rows = c.execute("SELECT * FROM posts ORDER BY date DESC").fetchall()
    n_art = sum(bool(r["article_text"]) for r in rows)
    n_an = sum(bool(r["analysis"]) for r in rows)
    st.write(f"**{len(rows)}** posts & comments · **{n_art}** with article text · **{n_an}** analysed")
    if st.button("Crawl articles + analyse + build profile", type="primary", disabled=not rows):
        run("Indexing", indexer.run_index)
        profile = get_profile()

    if profile:
        st.subheader("Your interest & voice profile")
        st.write(profile["summary"])
        st.dataframe([{"Topic": t["name"], "Weight": t["weight"], "Notes": t["description"]}
                      for t in sorted(profile["topics"], key=lambda t: -t["weight"])],
                     hide_index=True, use_container_width=True)
        st.markdown("**Articles you respond to:** " + " · ".join(profile["article_traits"]))
        st.markdown("**Voice:** " + profile["voice"])
        st.markdown("**Structure:** " + " · ".join(profile["structure_patterns"])
                    + f" · ~{profile['typical_length_words']} words · hashtags: {profile['hashtag_style']}"
                    + f" · emoji: {profile['emoji_style']}")

    if rows:
        st.subheader("Indexed posts")
        table = []
        for r in rows:
            a = json.loads(r["analysis"]) if r["analysis"] else {}
            table.append({"Date": (r["date"] or "")[:10], "Type": r["kind"], "Your text": r["text"][:300],
                          "Article": r["article_title"] or r["article_url"] or "",
                          "Topic": a.get("article_topic", ""), "Your angle": a.get("user_angle", ""),
                          "Note": r["fetch_error"] or ""})
        st.dataframe(table, hide_index=True, use_container_width=True)

# ---- 2 · discover ----------------------------------------------------------------
elif page.startswith("2"):
    st.header("2 · Find articles like the ones you respond to")
    if not profile:
        st.warning("Build your profile in step 1 first.")
    else:
        cols = st.columns(3)
        srcs = [s for s, on in (("web", cols[0].checkbox("Recent news", True)),
                                ("linkedin", cols[1].checkbox("LinkedIn articles", True)),
                                ("rss", cols[2].checkbox("RSS feeds", False))) if on]
        queries = st.text_area("Search queries (one per line, from your profile; edit freely)",
                               "\n".join(profile["search_queries"]), height=150)
        feeds = st.text_area("RSS feed URLs (one per line, optional)", height=70)
        lines = lambda s: [l.strip() for l in s.splitlines() if l.strip()]
        if st.button("Search", type="primary"):
            run("Searching", discovery.discover, sources=srcs, feeds=lines(feeds), queries=lines(queries) or None)

    with st.expander("Or draft posts about any article URL"):
        url = st.text_input("Article URL")
        if st.button("Draft posts", key="manual_url") and url.strip():
            res = crawler.fetch_article(url.strip())
            if not res["text"]:
                st.error(f"Couldn't read that article ({res['error']}).")
            else:
                with connect() as c:
                    c.execute("INSERT OR IGNORE INTO candidates (url, title, source, text) VALUES (?,?,?,?)",
                              (res["url"], res["title"], "manual", res["text"]))
                    cid = c.execute("SELECT id FROM candidates WHERE url=?", (res["url"],)).fetchone()[0]
                did = run("Drafting posts", lambda log: generator.generate(cid))
                if did:
                    with connect() as c:
                        show_drafts(c.execute("SELECT * FROM drafts WHERE id=?", (did,)).fetchone())

    st.subheader("Ranked articles")
    with connect() as c:
        cands = c.execute("SELECT * FROM candidates ORDER BY final_score IS NULL, final_score DESC, "
                          "similarity DESC LIMIT 60").fetchall()
    if not cands:
        st.caption("Nothing yet. Run a search.")
    for cnd in cands:
        with st.container(border=True):
            left, right = st.columns([6, 1])
            score = f"{cnd['final_score'] * 100:.0f}" if cnd["final_score"] else "–"
            left.markdown(f"**{score}** · {link(cnd['title'], cnd['url'])}")
            left.caption(f"[{cnd['source']}] {cnd['published'] or ''} · similarity {cnd['similarity'] or 0:.2f}"
                         + (f" · relevance {int(cnd['llm_score'])}/10" if cnd["llm_score"] is not None else ""))
            if cnd["reason"]:
                left.write(f"**Why:** {cnd['reason']}  \n**Angle:** {cnd['angle']}")
            if right.button("Draft posts", key=f"gen{cnd['id']}"):
                did = run("Drafting posts", lambda log, i=cnd["id"]: generator.generate(i))
                if did:
                    with connect() as c:
                        show_drafts(c.execute("SELECT * FROM drafts WHERE id=?", (did,)).fetchone())

# ---- 3 · drafts ------------------------------------------------------------------
else:
    st.header("3 · Draft posts")
    with connect() as c:
        rows = c.execute("SELECT d.*, c.url, c.title FROM drafts d JOIN candidates c ON c.id = d.candidate_id "
                         "ORDER BY d.id DESC").fetchall()
    if not rows:
        st.caption("No drafts yet. Pick an article in step 2.")
    for r in rows:
        with st.container(border=True):
            st.markdown(f"#### {link(r['title'], r['url'])}")
            st.caption(r["created"])
            show_drafts(r)
            extra = st.text_input("Regenerate with instructions", key=f"x{r['id']}",
                                  placeholder="e.g. shorter, more contrarian")
            if st.button("Regenerate", key=f"re{r['id']}"):
                if run("Drafting posts", lambda log, i=r["candidate_id"], e=extra:
                       generator.generate(i, extra_instructions=e)):
                    st.rerun()
