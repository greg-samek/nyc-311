"""Crawl https://portal.311.nyc.gov/resources/ into the local Postgres DB.

Walks the category -> subcategory -> article hierarchy, uses Ollama Cloud
(nemotron-3-nano) to strip nav/CTA noise from article HTML, embeds each
cleaned article with OpenAI text-embedding-3-large, and upserts into the
``articles`` table defined in ``shared.models``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock, Semaphore
from typing import Iterable
from urllib.parse import parse_qs, urljoin, urlparse

import ollama
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI
from sqlalchemy import select

from shared.database import SessionLocal
from shared.models import Article


BASE_URL = "https://portal.311.nyc.gov"
RESOURCES_URL = f"{BASE_URL}/resources/"

REQUEST_DELAY = 0.5
USER_AGENT = "Mozilla/5.0 (compatible; nyc311-crawler/0.1)"

HTTP_WORKERS = 8
LLM_WORKERS = 4

EXTRACT_PROMPT = (
    "Extract only the help/informational text from this NYC 311 article. "
    "Omit navigation, social share buttons, embedded form links, app download "
    "links, and calls to action. Return plain text only."
)

EMBED_BATCH = 32
EMBED_MAX_CHARS = 28_000  # text-embedding-3-large limit is ~8192 tokens; stay well under


@dataclass
class ArticleRef:
    url: str
    ka_number: str
    category: str
    subcategories: list[str] = field(default_factory=list)
    title: str | None = None


def http_get(url: str) -> str:
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    resp.raise_for_status()
    return resp.text


def sleep() -> None:
    time.sleep(REQUEST_DELAY)


def parse_ka_number(url: str) -> str | None:
    qs = parse_qs(urlparse(url).query)
    return qs.get("kanumber", [None])[0]


def normalize_article_href(href: str) -> str | None:
    if not href:
        return None
    if href.startswith("/article/") or href.startswith("../article/"):
        return urljoin(RESOURCES_URL, href)
    if href.startswith(f"{BASE_URL}/article/") or href.startswith("https://portal.311.nyc.gov/article/"):
        return href
    return None


def discover_categories_and_subcategories() -> "OrderedDict[str, list[tuple[str, str, str]]]":
    """Return an ordered mapping: top-level category name -> [(subcategory_name, subcategory_url, top_category)]."""
    html = http_get(RESOURCES_URL)
    sleep()
    soup = BeautifulSoup(html, "html.parser")

    cards: "OrderedDict[str, list[tuple[str, str, str]]]" = OrderedDict()
    for card in soup.select("div.card-container"):
        title_el = card.select_one("h3.card-header-title")
        if not title_el:
            continue
        category = title_el.get_text(strip=True)
        subs: list[tuple[str, str, str]] = []
        for a in card.select("a.grid-link"):
            href = a.get("href")
            if not href or "/kacategory/" not in href:
                continue
            name = a.get_text(" ", strip=True)
            for sep in ("►", "▸", "›"):
                name = name.split(sep, 1)[0].strip()
            sub_url = urljoin(RESOURCES_URL, href)
            subs.append((name, sub_url, category))
        cards[category] = subs

    return cards


def collect_articles_for_subcategory(
    category: str, sub_name: str, sub_url: str
) -> list[ArticleRef]:
    try:
        html = http_get(sub_url)
    except requests.HTTPError as e:
        print(f"  ! {category} > {sub_name}: HTTP {e.response.status_code} on {sub_url}", flush=True)
        return []
    sleep()
    soup = BeautifulSoup(html, "html.parser")

    refs: "OrderedDict[str, ArticleRef]" = OrderedDict()
    for a in soup.find_all("a", href=True):
        art_url = normalize_article_href(a["href"])
        if not art_url:
            continue
        ka = parse_ka_number(art_url)
        if not ka:
            continue
        if art_url in refs:
            continue
        title = a.get_text(" ", strip=True)
        refs[art_url] = ArticleRef(
            url=art_url,
            ka_number=ka,
            category=category,
            subcategories=[sub_name] if sub_name else [],
            title=title or None,
        )
    return list(refs.values())


def collect_top_level_articles(cards_keys: Iterable[str]) -> list[ArticleRef]:
    """Some articles are linked directly from /resources/ (e.g. under 'Noise')."""
    try:
        html = http_get(RESOURCES_URL)
    except requests.HTTPError:
        return []
    soup = BeautifulSoup(html, "html.parser")

    refs: "OrderedDict[str, ArticleRef]" = OrderedDict()
    for a in soup.find_all("a", href=True):
        art_url = normalize_article_href(a["href"])
        if not art_url:
            continue
        ka = parse_ka_number(art_url)
        if not ka:
            continue
        if art_url in refs:
            continue
        card = a.find_parent("div", class_="card-container")
        category = None
        if card:
            title_el = card.select_one("h3.card-header-title")
            if title_el:
                category = title_el.get_text(strip=True)
        refs[art_url] = ArticleRef(
            url=art_url,
            ka_number=ka,
            category=category or "Unknown",
            subcategories=[],
            title=a.get_text(" ", strip=True) or None,
        )
    return list(refs.values())


def collect_all_article_refs() -> list[ArticleRef]:
    cards = discover_categories_and_subcategories()
    print(f"Found {len(cards)} top-level categories.", flush=True)

    all_refs: "OrderedDict[str, ArticleRef]" = OrderedDict()

    try:
        for top_level_extra in collect_top_level_articles(cards.keys()):
            all_refs[top_level_extra.url] = top_level_extra
    except Exception as e:
        print(f"  ! top-level article collection failed: {e}", file=sys.stderr, flush=True)

    for category, subs in cards.items():
        if not subs:
            print(f"  - {category}: no subcategories listed", flush=True)
            continue
        for sub_name, sub_url, sub_top_category in subs:
            print(f"  - {category} > {sub_name}", flush=True)
            try:
                for ref in collect_articles_for_subcategory(sub_top_category, sub_name, sub_url):
                    if ref.url not in all_refs:
                        all_refs[ref.url] = ref
                    else:
                        existing = all_refs[ref.url]
                        if not existing.subcategories and ref.subcategories:
                            existing.subcategories = ref.subcategories
                        if existing.category in (None, "Unknown") and ref.category:
                            existing.category = ref.category
                        if not existing.title and ref.title:
                            existing.title = ref.title
            except Exception as e:
                print(f"  ! {category} > {sub_name} failed: {e}", file=sys.stderr, flush=True)

    subcategory_to_category = _build_subcategory_map(cards)
    recategorize_existing(subcategory_to_category)

    return list(all_refs.values())


def _build_subcategory_map(cards: "OrderedDict[str, list[tuple[str, str, str]]]") -> dict[str, str]:
    """Return {subcategory_name -> top_level_category_name}."""
    out: dict[str, str] = {}
    for _top_cat, subs in cards.items():
        for sub_name, _sub_url, top_cat in subs:
            if sub_name and sub_name not in out:
                out[sub_name] = top_cat
    return out


def recategorize_existing(subcategory_to_category: dict[str, str]) -> None:
    """Backfill `category` on existing rows from their first subcategory."""
    if not subcategory_to_category:
        return
    updated = 0
    with SessionLocal() as session:
        rows = session.execute(select(Article.pk, Article.category, Article.subcategories)).all()
        for pk, current_cat, subs in rows:
            if not subs:
                continue
            new_cat = subcategory_to_category.get(subs[0])
            if new_cat and new_cat != current_cat:
                session.execute(
                    Article.__table__.update().where(Article.pk == pk).values(category=new_cat)
                )
                updated += 1
        session.commit()
    if updated:
        print(f"Recategorized {updated} existing rows.", flush=True)


def fetch_existing_urls(urls: list[str]) -> set[str]:
    if not urls:
        return set()
    with SessionLocal() as session:
        rows = session.execute(select(Article.url).where(Article.url.in_(urls))).all()
    return {row[0] for row in rows}


def build_ollama_cloud_client() -> ollama.Client:
    host = os.environ.get("OLLAMA_BASE_URL", "https://ollama.com").rstrip("/")
    api_key = os.environ.get("OLLAMA_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    return ollama.Client(host=host, headers=headers)


def extract_article_text(html: str, ollama_client: ollama.Client, extract_model: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")

    title_el = soup.select_one("h1.entry-title, h1.page-title")
    title = title_el.get_text(strip=True) if title_el else None

    content_el = soup.select_one(".ka-content")
    if content_el is None:
        raise RuntimeError("could not locate .ka-content region")
    raw_text = content_el.get_text("\n", strip=True)

    response = ollama_client.chat(
        model=extract_model,
        messages=[
            {"role": "system", "content": "You clean up webpage excerpts into plain informational text."},
            {"role": "user", "content": f"{EXTRACT_PROMPT}\n\n---\n\n{raw_text}"},
        ],
    )
    cleaned = (response.get("message") or {}).get("content", "").strip()
    if not cleaned:
        cleaned = raw_text
    return title or "", cleaned


def embed_texts(openai_client: OpenAI, model: str, texts: list[str]) -> list[list[float]]:
    """Return one embedding per input text. Truncates overlong inputs."""
    cleaned = [t[:EMBED_MAX_CHARS] if t else " " for t in texts]
    vectors: list[list[float]] = []
    for i in range(0, len(cleaned), EMBED_BATCH):
        batch = cleaned[i : i + EMBED_BATCH]
        resp = openai_client.embeddings.create(model=model, input=batch)
        vectors.extend(item.embedding for item in resp.data)
    return vectors


def upsert_articles(
    rows: list[tuple[ArticleRef, str, str, list[float]]]
) -> None:
    """rows: (ref, title, help_text, embedding)."""
    now = datetime.now(timezone.utc)
    with SessionLocal() as session:
        urls = [r.url for r, *_ in rows]
        existing_by_url: dict[str, Article] = {
            row.url: row
            for row in session.execute(select(Article).where(Article.url.in_(urls))).scalars()
        }
        for ref, title, help_text, vector in rows:
            article = existing_by_url.get(ref.url)
            if article is None:
                session.add(Article(
                    url=ref.url,
                    ka_number=ref.ka_number,
                    title=title or ref.title,
                    category=ref.category,
                    subcategories=ref.subcategories,
                    help_text=help_text,
                    embedding=vector,
                    embedded_at=now,
                ))
            else:
                article.ka_number = ref.ka_number
                article.title = title or ref.title
                article.category = ref.category
                article.subcategories = ref.subcategories
                article.help_text = help_text
                article.embedding = vector
                article.embedded_at = now
        session.commit()


def breadcrumb(ref: ArticleRef) -> str:
    parts = [ref.category]
    parts.extend(ref.subcategories)
    return " > ".join(p for p in parts if p)


class Progress:
    """Thread-safe single-line progress reporter.

    When stderr is a TTY, status overwrites itself via \\r. Otherwise it prints
    a fresh line each interval (suitable for file logs).
    """

    def __init__(self, total: int, interval: float = 10.0) -> None:
        self.total = total
        self.interval = interval
        self.completed = 0
        self.failed = 0
        self.start = time.monotonic()
        self.last_print = 0.0
        self.is_tty = sys.stderr.isatty()
        self.lock = Lock()

    def tick(self, ok: bool) -> None:
        with self.lock:
            self.completed += 1
            if not ok:
                self.failed += 1
            now = time.monotonic()
            if now - self.last_print >= self.interval or self.completed == self.total:
                self._emit(now)
                self.last_print = now

    def finish(self) -> None:
        with self.lock:
            self._emit(time.monotonic(), final=True)

    def _emit(self, now: float, final: bool = False) -> None:
        elapsed = now - self.start
        rate = self.completed / elapsed if elapsed > 0 else 0.0
        eta = (self.total - self.completed) / rate if rate > 0 else 0.0
        pct = (self.completed / self.total * 100) if self.total else 100.0
        msg = (
            f"[{self.completed}/{self.total} {pct:5.1f}%] "
            f"ok={self.completed - self.failed} failed={self.failed} "
            f"elapsed={_fmt_duration(elapsed)} rate={rate:.2f}/s eta={_fmt_duration(eta)}"
        )
        if self.is_tty and not final:
            sys.stderr.write("\r" + msg + "   ")
            sys.stderr.flush()
        else:
            print(msg, file=sys.stderr, flush=True)


def _fmt_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def process_article(
    ref: ArticleRef,
    ollama_client: ollama.Client,
    extract_model: str,
    rate_limiter: Semaphore,
) -> tuple[ArticleRef, str, str]:
    rate_limiter.acquire()
    try:
        html = http_get(ref.url)
    finally:
        rate_limiter.release()
    sleep()
    title, help_text = extract_article_text(html, ollama_client, extract_model)
    return ref, title, help_text


def main() -> int:
    parser = argparse.ArgumentParser(description="Crawl portal.311.nyc.gov into Postgres.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N new articles (after dedup).")
    parser.add_argument("--log-file", type=str, default=None, help="Redirect all output to this file (default: stdout).")
    parser.add_argument("--progress-interval", type=float, default=10.0, help="Seconds between status-line updates.")
    args = parser.parse_args()

    if args.log_file:
        log = open(args.log_file, "a", buffering=1)  # line-buffered
        os.dup2(log.fileno(), sys.stdout.fileno())
        os.dup2(log.fileno(), sys.stderr.fileno())

    load_dotenv()

    extract_model = os.environ.get("OLLAMA_EXTRACT_MODEL", "nemotron-3-nano:30b")
    embed_model = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-large")
    openai_api_key = os.environ["OPENAI_API_KEY"]

    ollama_client = build_ollama_cloud_client()
    openai_client = OpenAI(api_key=openai_api_key)

    print(f"Ollama host: {os.environ.get('OLLAMA_BASE_URL', 'https://ollama.com')}", flush=True)
    print(f"Extract model: {extract_model}", flush=True)
    print(f"Embed model: {embed_model}", flush=True)
    print(f"Workers: http={HTTP_WORKERS} llm={LLM_WORKERS}", flush=True)

    refs = collect_all_article_refs()
    total = len(refs)
    print(f"Discovered {total} article URLs.", flush=True)

    urls = [r.url for r in refs]
    already = fetch_existing_urls(urls)
    print(f"Skipping {len(already)} already in DB; {total - len(already)} to process.", flush=True)

    todo = [r for r in refs if r.url not in already]
    if args.limit is not None:
        todo = todo[: args.limit]
        print(f"Limiting to first {len(todo)} new articles.", flush=True)
    tags = {r.url: f"[{breadcrumb(r)}] {r.ka_number}" for r in refs}

    if not todo:
        print("Nothing to do.", flush=True)
        return 0

    saved = 0
    skipped = len(already)
    failed = 0
    progress = Progress(total=len(todo), interval=args.progress_interval)
    rate_limiter = Semaphore(HTTP_WORKERS)

    pool = ThreadPoolExecutor(max_workers=LLM_WORKERS)
    futures = {pool.submit(process_article, r, ollama_client, extract_model, rate_limiter): r for r in todo}

    buf: list[tuple[ArticleRef, str, str]] = []
    buf_tags: list[str] = []

    def flush_buf() -> None:
        nonlocal saved
        if not buf:
            return
        vectors = embed_texts(openai_client, embed_model, [t for _, _, t in buf])
        upsert_articles([(ref, title, text, vec) for (ref, title, text), vec in zip(buf, vectors)])
        saved += len(buf)
        for tag in buf_tags:
            print(f"  {tag} — saved", flush=True)
        buf.clear()
        buf_tags.clear()

    for fut in as_completed(futures):
        ref = futures[fut]
        tag = tags[ref.url]
        try:
            r, title, help_text = fut.result()
            progress.tick(ok=True)
            print(f"  {tag} — extracted", flush=True)
            buf.append((r, title, help_text))
            buf_tags.append(tag)
            if len(buf) >= EMBED_BATCH:
                flush_buf()
        except Exception as e:
            failed += 1
            progress.tick(ok=False)
            print(f"  {tag} — FAILED: {e}", file=sys.stderr, flush=True)

    try:
        flush_buf()
    except Exception as e:
        failed += len(buf)
        print(f"  flush failed: {e}", file=sys.stderr, flush=True)

    pool.shutdown(wait=True)
    progress.finish()

    print(
        f"\nDone. fetched={total} saved={saved} skipped={skipped} failed={failed}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())