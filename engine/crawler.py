"""A small, polite article crawler: honours robots.txt, rate-limits per host,
and never scrapes linkedin.com (LinkedIn's terms forbid automated scraping)."""
import re
import threading
import time
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

UA = "Mozilla/5.0 (compatible; PostEngine/0.1; personal research crawler)"
TIMEOUT = 15
MAX_CHARS = 15000
MIN_GAP_SECONDS = 1.0

_robots: dict = {}
_last_hit: dict = {}
_lock = threading.Lock()


def host(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def is_linkedin(url: str) -> bool:
    h = host(url)
    return h == "linkedin.com" or h.endswith(".linkedin.com")


def extract_urls(text: str):
    return re.findall(r"https?://[^\s<>\"')\]]+", text or "")


def resolve_shortlink(url: str) -> str:
    """lnkd.in is LinkedIn's URL shortener; follow it once to find the real article."""
    if host(url) != "lnkd.in":
        return url
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=TIMEOUT, allow_redirects=True)
        if not is_linkedin(r.url) and host(r.url) != "lnkd.in":
            return r.url
        # Interstitial page: the destination is the first external link on it.
        soup = BeautifulSoup(r.text, "html.parser")
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if href.startswith("http") and not is_linkedin(href) and host(href) != "lnkd.in":
                return href
    except requests.RequestException:
        pass
    return url


def _allowed(url: str) -> bool:
    p = urlparse(url)
    base = f"{p.scheme}://{p.netloc}"
    with _lock:
        rp = _robots.get(base)
    if rp is None:
        rp = RobotFileParser()
        try:
            r = requests.get(base + "/robots.txt", headers={"User-Agent": UA}, timeout=TIMEOUT)
            rp.parse(r.text.splitlines() if r.status_code == 200 else [])
        except requests.RequestException:
            rp.parse([])
        with _lock:
            _robots[base] = rp
    return rp.can_fetch(UA, url)


def _throttle(h: str):
    with _lock:
        wait = _last_hit.get(h, 0) + MIN_GAP_SECONDS - time.time()
        _last_hit[h] = max(time.time(), _last_hit.get(h, 0) + MIN_GAP_SECONDS)
    if wait > 0:
        time.sleep(wait)


def fetch_article(url: str) -> dict:
    """Returns {url, title, text, error}."""
    url = resolve_shortlink(url)
    out = {"url": url, "title": None, "text": None, "error": None}
    if is_linkedin(url):
        out["error"] = "linkedin.com page (not crawled)"
        return out
    if not _allowed(url):
        out["error"] = "blocked by robots.txt"
        return out
    _throttle(host(url))
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=TIMEOUT)
        r.raise_for_status()
    except requests.RequestException as e:
        out["error"] = f"fetch failed: {e.__class__.__name__}"
        return out
    if "html" not in r.headers.get("content-type", "html"):
        out["error"] = "not an HTML page"
        return out

    soup = BeautifulSoup(r.text, "html.parser")
    og = soup.find("meta", property="og:title")
    out["title"] = (og.get("content") if og else None) or (
        soup.title.get_text(strip=True) if soup.title else None
    )
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
        tag.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    paras = [p.get_text(" ", strip=True) for p in root.find_all(["p", "h2", "h3", "li"])]
    paras = [p for p in paras if len(p) > 40]
    text = "\n".join(paras)
    if not text:
        desc = soup.find("meta", attrs={"name": "description"})
        text = desc.get("content", "") if desc else ""
    out["text"] = text[:MAX_CHARS] or None
    if not out["text"]:
        out["error"] = "no readable text"
    return out


def fetch_rss(feed_url: str):
    """Minimal RSS/Atom reader -> [{url, title, summary, published}]."""
    import xml.etree.ElementTree as ET

    r = requests.get(feed_url, headers={"User-Agent": UA}, timeout=TIMEOUT)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    items = []
    for it in root.iter():
        tag = it.tag.split("}")[-1]
        if tag not in ("item", "entry"):
            continue
        get = lambda name: next(
            (c for c in it if c.tag.split("}")[-1] == name), None
        )
        link_el = get("link")
        link = (link_el.get("href") or link_el.text) if link_el is not None else None
        title = get("title")
        desc = get("description") or get("summary")
        date = get("pubDate") or get("published") or get("updated")
        if link:
            items.append({
                "url": link.strip(),
                "title": (title.text or "").strip() if title is not None else "",
                "summary": BeautifulSoup(desc.text or "", "html.parser").get_text(" ", strip=True)[:500]
                if desc is not None else "",
                "published": date.text if date is not None else "",
            })
    return items
