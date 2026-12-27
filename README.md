# Article Generator

A small website: give it **keywords or notes, links to articles, and pictures**, and it writes a
publish-ready article (for LinkedIn or a blog). A chat box next to the article revises it on
request ("make it shorter", "add a section on costs", "punchier title").

| File | What it does |
|---|---|
| `streamlit_app.py` | The web page: inputs, the article, the revision chat, past articles, backup/restore. |
| `engine/writer.py` | Reads the links, searches recent news when you give keywords but no links, writes the article and applies chat revisions. |
| `engine/linkedin.py` | Finds public LinkedIn posts and articles on your topics and drafts comments for you to paste. |
| `engine/crawler.py` | Fetches article text politely (follows robots.txt, rate-limits, never fetches linkedin.com). |
| `engine/llm.py` | Talks to the AI model: Gemini free tier by default, or a local Ollama model, or the paid Claude API. |

**Facts stay grounded.** The writer is told to use only facts from your notes, the linked articles
and the pictures, and to credit and list its sources. It can still make mistakes, so read the draft
before you publish it. LinkedIn links, paywalled pages and sites that block automated
reading can't be fetched; the app tells you which ones failed. For those, paste the important text
into the notes box.

## Finding LinkedIn posts to comment on
The finder is on the first page, under the article form, and on its own page through
**Find LinkedIn posts** in the sidebar. It takes up to 5 topics and lists matching public posts and
articles, newest first, with a button that drafts three comments for each. You open the post and
paste the comment yourself.

It uses free search engines, because LinkedIn forbids automated scrolling and can restrict accounts
that do it. So it can't see your feed or connections-only posts, very new posts may be missing, and
the AI sees only a short snippet unless you paste the post's text in.

## Put it online for free (Streamlit Community Cloud + Gemini free tier)

1. **Get a free Gemini key:** sign in at https://aistudio.google.com/apikey → *Create API key* → copy it.
2. **Put the code on GitHub** (private repository), with every file and folder here except `data/`.
3. **Deploy:** go to https://share.streamlit.io, sign in with GitHub, *Create app* → deploy from a
   GitHub repo → pick your repo, branch `main`, main file `streamlit_app.py`.
   Open **Advanced settings**, choose Python 3.12, and paste into **Secrets**:
   ```toml
   GEMINI_API_KEY = "paste-your-key-here"
   ```
4. **Keep it private:** in the app's *Settings → Sharing*, choose **Only specific people can view
   this app** and add your email. Optionally add `APP_PASSWORD = "…"` to Secrets as a second lock.

Pushing new commits to GitHub updates the app automatically.

### Things to know about the free setup
- **Keep the tab open while an article is being written.** Closing it stops the job.
- **Saved articles can disappear** when the app restarts, sleeps or is updated. Use
  **Download backup** in the sidebar, and **Restore a backup** to bring them back.
- **It sleeps when unused** and takes about a minute to wake.
- **Gemini free-tier limits:** requests are capped per minute and per day (see
  https://aistudio.google.com/rate-limit). The app spaces requests out and retries.
- **Privacy:** Google's free tier says content sent to it may be used to improve its products.
  Don't upload confidential text or pictures.

## Settings (Streamlit Secrets or environment variables)
| Variable | Default | Notes |
|---|---|---|
| `ENGINE_BACKEND` | `gemini` | `gemini` (free tier), `ollama` (model on your own computer, free; ignores pictures) or `claude` (paid Claude API). |
| `GEMINI_API_KEY` | – | Required for `gemini`. |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Any Gemini model your key can use. |
| `APP_PASSWORD` | – | If set, the app asks for it. |
| `ENGINE_DB` | `data/engine.db` | Where articles are stored. |
| `ENGINE_LOCAL_MODEL`, `ENGINE_NUM_CTX` | `qwen3:8b`, `16384` | Only for `ollama`. |
| `ANTHROPIC_API_KEY`, `ENGINE_MODEL` | –, `claude-opus-5-5` | Only for `claude`. |

## Run it on a computer instead
```
pip install -r requirements.txt
$env:GEMINI_API_KEY="..."        (Command Prompt: set GEMINI_API_KEY=...)
streamlit run streamlit_app.py
```

## Test (offline, no keys needed)
`python -m tests.test_pipeline` runs the whole app against fake AI servers and a fake news site.
Set `ENGINE_BACKEND` to `ollama` or `claude` first to test those versions.
