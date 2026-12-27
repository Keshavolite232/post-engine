"""Article generator web app (Streamlit). Run locally:  streamlit run streamlit_app.py"""
import hmac
import os
import shutil
import tempfile

import streamlit as st

st.set_page_config(page_title="Article Generator", page_icon="✍️", layout="wide")

# Secrets set in Streamlit Cloud (GEMINI_API_KEY, APP_PASSWORD, ...) become environment
# variables before the engine reads its settings.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float)):
            os.environ.setdefault(_k, str(_v))
except Exception:  # no secrets configured (e.g. running locally)
    pass

from engine import db as dbmod, linkedin, llm, writer  # noqa: E402
from engine.db import connect  # noqa: E402

# ---- optional password (Streamlit's own "only specific people" sharing is better) -
PW = os.environ.get("APP_PASSWORD", "")
if PW and not st.session_state.get("ok"):
    st.title("Article Generator")
    entered = st.text_input("Password", type="password")
    if entered:
        if hmac.compare_digest(entered, PW):
            st.session_state.ok = True
            st.rerun()
        st.error("Wrong password.")
    st.stop()


def open_article(aid):
    st.session_state.aid = aid
    st.session_state.view = "article"


def open_linkedin():
    st.session_state.view = "linkedin"


# ---- sidebar: new / past articles, backup -----------------------------------------
with st.sidebar:
    st.title("✍️ Article Generator")
    st.button("➕ New article", on_click=open_article, args=(None,), use_container_width=True, type="primary")
    st.button("💬 Find LinkedIn posts", on_click=open_linkedin, use_container_width=True)
    past = writer.list_articles()
    if past:
        st.caption("Your articles")
        for row in past:
            st.button((row["title"] or "Untitled")[:60], key=f"open{row['id']}", on_click=open_article,
                      args=(row["id"],), use_container_width=True)
    st.divider()
    st.caption(f"Model: {llm.name()}")
    st.caption("Free hosting can wipe saved articles when the app restarts or sleeps. "
               "Download a backup to keep them.")
    with connect():
        pass
    with open(dbmod.DB_PATH, "rb") as f:
        st.download_button("Download backup", f.read(), "articles-backup.db", use_container_width=True)
    up = st.file_uploader("Restore a backup", type=["db"], key="restore")
    if up and st.button("Restore it", use_container_width=True):
        raw = up.getvalue()
        if not raw.startswith(b"SQLite format 3\x00"):
            st.error("That file isn't a backup from this app.")
        else:
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(dbmod.DB_PATH))
            with os.fdopen(fd, "wb") as out:
                out.write(raw)
            shutil.move(tmp, dbmod.DB_PATH)
            st.session_state.aid = None
            st.rerun()

# ---- LinkedIn posts to comment on ---------------------------------------------------
def linkedin_section():
    st.header("Find LinkedIn posts to comment on")
    st.caption("Finds public LinkedIn posts and articles through search engines and drafts comments. "
               "You post them yourself; the app never signs in to LinkedIn.")
    with st.form("find"):
        topics = st.text_area(f"Topics (one per line, up to {linkedin.MAX_TOPICS})", key="topics",
                              placeholder="month-end close automation\nPower BI")
        recent = st.checkbox("Past month only", value=True)
        search = st.form_submit_button("Find posts", type="primary")
    if search:
        with st.status("Searching…", expanded=True) as box:
            try:
                st.session_state.posts = linkedin.find_posts(topics.splitlines(), recent, log=box.write)
                st.session_state.comments = {}
                box.update(label="Search finished", state="complete", expanded=False)
            except Exception as e:
                box.update(label="Search failed", state="error")
                st.error(f"{e}")

    posts = st.session_state.get("posts")
    if posts == []:
        st.info("Nothing found. Free search is patchy: try shorter topics, untick “Past month only”, "
                "or search again in a minute.")
    drafts = st.session_state.setdefault("comments", {})
    for post in posts or []:
        url = post["url"]
        with st.container(border=True):
            st.markdown("**" + post["title"].replace("[", "(").replace("]", ")").replace("*", "") + "**")
            st.caption(f"{post['kind'].title()} · {post['date'] or 'date unknown'} · {post['topic']}")
            st.text(post["snippet"])
            st.link_button("Open on LinkedIn", url)
            with st.expander("Draft comments", expanded=url in drafts):
                full = st.text_area("Paste the post's text for better comments (optional)", key=f"full{url}")
                angle = st.text_input("What do you want to say? (optional)", key=f"angle{url}")
                if st.button("Draft comments", key=f"draft{url}"):
                    with st.spinner("Drafting…"):
                        try:
                            drafts[url] = linkedin.draft_comments(post, full, angle)
                        except Exception as e:
                            st.error(f"{e}")
                if url in drafts:
                    for comment in drafts[url].comments:
                        st.code(comment, language=None, wrap_lines=True)
                    st.caption(drafts[url].note)


if st.session_state.get("view") == "linkedin":
    linkedin_section()
    st.stop()

aid = st.session_state.get("aid")
article = writer.get_article(aid) if aid else None

# ---- new article -------------------------------------------------------------------
if not article:
    st.header("New article")
    st.caption("Give it what you have: keywords or notes, links to articles, and pictures. "
               "With keywords but no links, it searches recent news for sources.")
    with st.form("new"):
        keywords = st.text_area("Keywords or notes",
                                placeholder="e.g. month-end close automation, why finance teams still take 10 days")
        links = st.text_area("Links to articles (one per line)", placeholder="https://…")
        pics = st.file_uploader("Pictures (optional)", type=["png", "jpg", "jpeg", "webp"],
                                accept_multiple_files=True)
        go = st.form_submit_button("Generate article", type="primary")
    if go:
        images = [(p.type, p.getvalue()) for p in (pics or [])]
        if len(images) > writer.MAX_IMAGES:
            st.warning(f"Only the first {writer.MAX_IMAGES} pictures are used.")
        with st.status("Writing your article…", expanded=True) as box:
            try:
                new_id = writer.create_article(keywords, links.splitlines(), images, log=box.write)
                box.update(label="Article ready", state="complete")
                st.session_state.aid = new_id
                st.rerun()
            except Exception as e:
                box.update(label="Couldn't write the article", state="error")
                st.error(f"{e}")

    st.divider()
    linkedin_section()

# ---- article + chat ----------------------------------------------------------------
else:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(f"# {article['title']}")
        st.markdown(article["body"])
        full = f"{article['title']}\n\n{article['body']}"
        c1, c2 = st.columns(2)
        c1.download_button("Download (.md)", full, f"article-{aid}.md", use_container_width=True)
        with c2.popover("Copy text", use_container_width=True):
            st.code(full, language=None, wrap_lines=True)
        with st.expander("What it was written from"):
            if article["keywords"]:
                st.markdown("**Keywords / notes:** " + article["keywords"])
            for s in article["sources"]:
                st.markdown(f"- {s['title']} — {s['url']}")
            for p in article["problems"]:
                st.caption(f"Couldn't read: {p}")
            if article["images"]:
                st.image([i["data"] for i in article["images"]], width=140)

    with right:
        st.subheader("Ask for changes")
        box = st.container(height=520)
        with box:
            for m in article["chat"]:
                with st.chat_message(m["role"]):
                    st.write(m["text"])
        request = st.chat_input("e.g. make it shorter, add a section on costs, punchier title")
        if request:
            with box:
                with st.chat_message("user"):
                    st.write(request)
                with st.chat_message("assistant"):
                    with st.spinner("Revising…"):
                        try:
                            writer.revise(aid, request)
                            st.rerun()
                        except Exception as e:
                            st.error(f"{e}")
