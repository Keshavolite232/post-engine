"""PART 3 - Draft LinkedIn posts in your voice responding to a discovered article."""
import json
from typing import List

from pydantic import BaseModel

from . import llm
from .db import connect, get_profile
from .similarity import TfIdf, cosine


class Draft(BaseModel):
    angle: str            # e.g. "contrarian", "practical lesson", "data takeaway"
    hook: str             # the opening line on its own
    post: str             # the full post, ready to paste (include the hook)
    why_it_fits: str      # which of the author's habits this follows
    placeholders: List[str]  # any [bracketed] gaps the author must fill with real details


class DraftSet(BaseModel):
    drafts: List[Draft]
    first_comment: str    # optional first comment, e.g. the article link + a question


SYSTEM = """You ghost-write LinkedIn posts for one specific author, in their voice.

Rules:
- Match the author's real voice, length, structure, hashtag and emoji habits as shown in their example posts. Imitate them; don't upgrade them into generic "LinkedIn influencer" style.
- Every factual claim about the article must come from the article text provided. Never invent statistics, quotes, client stories or personal anecdotes. Where a personal detail would make the post stronger, leave a short [bracketed placeholder] for the author to fill in, and list it in placeholders.
- Each draft takes a genuinely different angle, and each must add the author's own take rather than summarise the article.
- No "I'm thrilled", "game-changer", "In today's fast-paced world", or other filler unless the author's own posts use it."""


def _examples(article_doc: str, k: int = 4):
    with connect() as c:
        rows = c.execute(
            "SELECT text, article_title, article_text FROM posts WHERE kind='share' AND length(text) > 80"
        ).fetchall()
    if not rows:
        return []
    docs = [f"{r['article_title'] or ''} {r['article_text'] or ''} {r['text']}" for r in rows]
    model = TfIdf(docs + [article_doc])
    target = model.vec(article_doc)
    scored = sorted(zip(rows, docs), key=lambda rd: cosine(model.vec(rd[1]), target), reverse=True)
    return [r for r, _ in scored[:k]]


def generate(candidate_id: int, n: int = 3, extra_instructions: str = "") -> int:
    profile = get_profile()
    if not profile:
        raise ValueError("Build the index/profile first (Part 1).")
    with connect() as c:
        cand = c.execute("SELECT * FROM candidates WHERE id=?", (candidate_id,)).fetchone()
    if not cand:
        raise ValueError("Unknown article.")

    article = cand["text"] or cand["summary"] or ""
    examples = _examples(f"{cand['title']} {article}")
    ex_text = "\n\n".join(
        f"<example>\nResponding to: {r['article_title'] or '(unknown article)'}\n{r['text']}\n</example>"
        for r in examples
    )
    voice = {k: profile[k] for k in (
        "voice", "structure_patterns", "typical_length_words", "hashtag_style", "emoji_style", "dos", "donts"
    )}
    prompt = (
        f"Author's voice profile:\n{json.dumps(voice, indent=1)}\n\n"
        f"The author's most relevant past posts:\n{ex_text or '(none)'}\n\n"
        f"<article url=\"{cand['url']}\">\nTitle: {cand['title']}\n{article[:6000 if llm.SMALL_CONTEXT else 12000]}\n</article>\n"
        + ("\n(Only a summary of this article is available; stick to what it says.)\n" if not cand["text"] else "")
        + (f"\nSuggested angle from triage: {cand['angle']}\n" if cand["angle"] else "")
        + (f"\nExtra instructions from the author: {extra_instructions}\n" if extra_instructions else "")
        + f"\nWrite {n} drafts responding to this article."
    )
    result = llm.structured(SYSTEM, prompt, DraftSet, effort="high")
    with connect() as c:
        cur = c.execute(
            "INSERT INTO drafts (candidate_id, data) VALUES (?, ?)", (candidate_id, result.model_dump_json())
        )
        return cur.lastrowid
