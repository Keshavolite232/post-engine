# LinkedIn Post Engine

A small website with three parts. Once it's hosted, you open it in any browser on any computer.

| Part | File | What it does |
|---|---|---|
| 1 · Index | `engine/indexer.py` | Imports your LinkedIn data export (Shares.csv + Comments.csv), crawls every article you shared, and has the model tag each post (topic, article type, your angle, why it grabbed you, format). Builds an **interest & voice profile** plus search queries. |
| 2 · Discover | `engine/discovery.py` | Searches recent news and public LinkedIn articles (free search engines) and any RSS feeds you add, crawls the results, scores them by TF‑IDF similarity to articles you've engaged with, then the model re-ranks the shortlist and suggests an angle for each. |
| 3 · Generate | `engine/generator.py` | Writes 3 drafts in different angles, using your voice profile and your 4 most similar past posts as examples. It never invents stats or anecdotes: anything it doesn't know becomes a `[placeholder]` for you to fill in. |

## Put it online for free (Streamlit Community Cloud + Gemini free tier), about 10 minutes

1. **Get a free Gemini key:** sign in at https://aistudio.google.com/apikey with a Google account →
   *Create API key* → copy it.
2. **Put the code on GitHub:** sign up at https://github.com (free) → *New repository* → name it
   e.g. `post-engine`, choose **Private** → *Create*. Then *uploading an existing file*, and drag in
   everything in this folder **except** `data/` (the `engine/` and `tests/` folders must stay folders).
   *Commit changes*.
3. **Deploy:** go to https://share.streamlit.io, sign in with GitHub, *Create app* → deploy from a
   GitHub repo → pick your repo, branch `main`, main file `streamlit_app.py`.
   Open **Advanced settings**: choose Python 3.12, and paste into **Secrets**:
   ```toml
   GEMINI_API_KEY = "paste-your-key-here"
   ```
   *Deploy*. It builds for a few minutes and gives you a `….streamlit.app` address.
4. **Keep it private:** because the repo is private, the app is too. In the app's *Settings → Sharing*
   choose **Only specific people can view this app** and add your own email. You sign in with
   Google or an emailed link from any computer. (Free accounts get one private app, which is all you need.)
   As an extra lock you can also add `APP_PASSWORD = "…"` to Secrets.

### Things to know about the free setup
- **Keep the tab open while a job runs.** Indexing, searching and drafting run while you watch the
  progress log; closing the tab stops the job. Run it again and it continues where it stopped
  (posts and articles already done aren't redone).
- **Saved data can disappear.** Free hosting can wipe its disk when the app restarts, sleeps or you
  update the code. Click **Download backup** in the sidebar after you index or draft, and use
  **Restore a backup** if your data is gone.
- **It sleeps when unused.** After a while without visits the app goes to sleep; the next visit
  wakes it, which takes a minute or so.
- **Gemini free-tier limits.** There's a cap on requests per minute and per day (see
  https://aistudio.google.com/rate-limit). The app spaces out requests and retries automatically. A big
  first index (hundreds of posts) may hit the daily cap; run it again the next day to finish.
  Already-analysed posts aren't redone.
- **Privacy.** Google's free tier says content sent to it may be used to improve its products. Your
  posts are public on LinkedIn anyway, but don't paste anything confidential into the app.

## Why the LinkedIn data export instead of "connecting" to LinkedIn
LinkedIn's API doesn't let individual developers read their own post history, and scraping
linkedin.com breaks its User Agreement and can get your account restricted. The export is
official and complete: **Me → Settings & Privacy → Data privacy → Get a copy of your data**.
Upload the .zip (or Shares.csv) in step 1. Re-import later; duplicates are skipped.

The crawler follows robots.txt, rate-limits per site, and never fetches linkedin.com pages.
LinkedIn results in step 2 come from search-engine results (title + snippet); the pages themselves are never fetched.

## Settings (Streamlit Secrets or environment variables)
| Variable | Default | Notes |
|---|---|---|
| `ENGINE_BACKEND` | `gemini` | `gemini` (free tier), `ollama` (model on your own computer, free) or `claude` (paid Claude API, best quality). |
| `GEMINI_API_KEY` | – | Required for `gemini`. |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Any Gemini model your key can use. |
| `APP_PASSWORD` | – | If set, the app asks for it. Set it whenever the app is reachable from the internet. |
| `ENGINE_DB` | `data/engine.db` | Where data is stored. |
| `ENGINE_LOCAL_MODEL`, `ENGINE_NUM_CTX` | `qwen3:8b`, `16384` | Only for `ollama`. |
| `ANTHROPIC_API_KEY`, `ENGINE_MODEL` | –, `claude-opus-5-5` | Only for `claude`. |

## Run it on a computer instead
```
pip install -r requirements.txt
set GEMINI_API_KEY=...        (PowerShell: $env:GEMINI_API_KEY="...")
streamlit run streamlit_app.py   (opens in your browser)
```

## Test (offline, no keys needed)
`python -m tests.test_pipeline` runs all three parts against fake AI servers and a fake news site.
Set `ENGINE_BACKEND` to `ollama` or `claude` first to test those versions.
