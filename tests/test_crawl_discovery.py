"""Unit tests for data/crawl.py URL helpers and discovery functions.

Pure helpers are tested directly; the HTML-parsing discovery functions
(``discover_categories_and_subcategories``, ``collect_articles_for_subcategory``,
``collect_top_level_articles``) are tested with ``http_get`` mocked so no
network call happens.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from data.crawl import (
    BASE_URL,
    RESOURCES_URL,
    ArticleRef,
    _build_subcategory_map,
    collect_articles_for_subcategory,
    collect_top_level_articles,
    normalize_article_href,
    parse_ka_number,
)


# ── parse_ka_number ───────────────────────────────────────────────────


class TestParseKaNumber:
    @pytest.mark.parametrize(
        "url,expected",
        [
            ("https://portal.311.nyc.gov/article/?kanumber=KA-1234", "KA-1234"),
            ("/article/?kanumber=KA-0099", "KA-0099"),
            ("?kanumber=KA-1", "KA-1"),
            ("https://example.com/?kanumber=KA-X", "KA-X"),  # doesn't check host
            ("https://portal.311.nyc.gov/article/", None),  # no kanumber param
            ("https://portal.311.nyc.gov/other/?foo=1", None),
            ("", None),
            ("not a url", None),
        ],
    )
    def test_parse(self, url: str, expected: str | None) -> None:
        assert parse_ka_number(url) == expected


# ── normalize_article_href ────────────────────────────────────────────


class TestNormalizeArticleHref:
    @pytest.mark.parametrize(
        "href,expected",
        [
            # Relative paths get joined to RESOURCES_URL.
            ("/article/?kanumber=KA-1", f"{BASE_URL}/article/?kanumber=KA-1"),
            ("../article/?kanumber=KA-1", f"{BASE_URL}/article/?kanumber=KA-1"),
            # Absolute portal URLs pass through unchanged.
            (f"{BASE_URL}/article/?kanumber=KA-1", f"{BASE_URL}/article/?kanumber=KA-1"),
            ("https://portal.311.nyc.gov/article/?kanumber=KA-1", "https://portal.311.nyc.gov/article/?kanumber=KA-1"),
            # Non-portal hosts rejected.
            ("https://evil.com/article/?kanumber=KA-1", None),
            ("https://example.com/?kanumber=KA-1", None),
            # Non-article paths rejected.
            ("/kacategory/noise", None),
            ("/some-other-page", None),
            # Empty / falsy.
            ("", None),
            (None, None),
        ],
    )
    def test_normalize(self, href: str | None, expected: str | None) -> None:
        assert normalize_article_href(href) == expected


# ── _build_subcategory_map ────────────────────────────────────────────


class TestBuildSubcategoryMap:
    def test_maps_sub_name_to_top_category(self):
        from collections import OrderedDict
        cards: OrderedDict = OrderedDict([
            ("Noise", [("Loud Music", "url1", "Noise"), ("Barking Dogs", "url2", "Noise")]),
            ("Sanitation", [("Recycling", "url3", "Sanitation")]),
        ])
        out = _build_subcategory_map(cards)
        assert out == {"Loud Music": "Noise", "Barking Dogs": "Noise", "Recycling": "Sanitation"}

    def test_first_occurrence_wins_on_duplicate_sub(self):
        from collections import OrderedDict
        cards: OrderedDict = OrderedDict([
            ("Noise", [("Shared", "url1", "Noise")]),
            ("Sanitation", [("Shared", "url2", "Sanitation")]),
        ])
        out = _build_subcategory_map(cards)
        # "Shared" maps to the first category that introduced it.
        assert out["Shared"] == "Noise"

    def test_empty_cards_returns_empty(self):
        from collections import OrderedDict
        assert _build_subcategory_map(OrderedDict()) == {}


# ── collect_articles_for_subcategory ──────────────────────────────────


_RESOURCES_HTML_WITH_LINKS = """
<html><body>
  <a href="/article/?kanumber=KA-100">Noise Article</a>
  <a href="/article/?kanumber=KA-200">Another</a>
  <a href="https://portal.311.nyc.gov/article/?kanumber=KA-300">Absolute</a>
  <a href="https://evil.com/article/?kanumber=KA-EVIL">Evil</a>
  <a href="/kacategory/other">Category link (not an article)</a>
  <a href="/article/?kanumber=KA-100">Duplicate KA-100</a>
  <a href="mailto:help@nyc.gov">Email</a>
</body></html>
"""


class TestCollectArticlesForSubcategory:
    def test_extracts_article_refs_from_subcategory_page(self):
        with patch("data.crawl.http_get", return_value=_RESOURCES_HTML_WITH_LINKS), \
             patch("data.crawl.sleep"):
            refs = collect_articles_for_subcategory("Noise", "Loud Music", "https://example.com/sub")
        kas = [r.ka_number for r in refs]
        assert "KA-100" in kas
        assert "KA-200" in kas
        assert "KA-300" in kas
        assert "KA-EVIL" not in kas  # external host rejected

    def test_dedupes_by_url(self):
        with patch("data.crawl.http_get", return_value=_RESOURCES_HTML_WITH_LINKS), \
             patch("data.crawl.sleep"):
            refs = collect_articles_for_subcategory("Noise", "Loud Music", "https://example.com/sub")
        urls = [r.url for r in refs]
        assert len(urls) == len(set(urls))  # no dupes

    def test_inherits_category_and_subcategory(self):
        with patch("data.crawl.http_get", return_value=_RESOURCES_HTML_WITH_LINKS), \
             patch("data.crawl.sleep"):
            refs = collect_articles_for_subcategory("Noise", "Loud Music", "https://example.com/sub")
        for r in refs:
            assert r.category == "Noise"
            assert r.subcategories == ["Loud Music"]

    def test_http_error_returns_empty_list(self):
        import requests
        bad_resp = requests.Response()
        bad_resp.status_code = 404
        err = requests.HTTPError("not found", response=bad_resp)
        with patch("data.crawl.http_get", side_effect=err), \
             patch("data.crawl.sleep"):
            refs = collect_articles_for_subcategory("Noise", "Loud Music", "https://example.com/sub")
        assert refs == []


# ── collect_top_level_articles ────────────────────────────────────────


_TOP_LEVEL_HTML = """
<html><body>
  <div class="card-container">
    <h3 class="card-header-title">Noise</h3>
    <a href="/article/?kanumber=KA-10">Noise Article</a>
  </div>
  <div class="card-container">
    <h3 class="card-header-title">Sanitation</h3>
    <a href="/article/?kanumber=KA-20">Recycling Article</a>
  </div>
  <a href="/article/?kanumber=KA-30">Loose article (no card parent)</a>
</body></html>
"""


class TestCollectTopLevelArticles:
    def test_extracts_articles_with_category_from_parent_card(self):
        with patch("data.crawl.http_get", return_value=_TOP_LEVEL_HTML):
            refs = collect_top_level_articles(["Noise", "Sanitation"])
        by_ka = {r.ka_number: r for r in refs}
        assert by_ka["KA-10"].category == "Noise"
        assert by_ka["KA-20"].category == "Sanitation"
        # Loose article has no card parent → "Unknown".
        assert by_ka["KA-30"].category == "Unknown"

    def test_http_error_returns_empty_list(self):
        import requests
        with patch("data.crawl.http_get", side_effect=requests.HTTPError("500")):
            assert collect_top_level_articles(["Noise"]) == []

    def test_dedupes_by_url(self):
        html = """
        <html><body>
          <a href="/article/?kanumber=KA-1">first</a>
          <a href="/article/?kanumber=KA-1">second</a>
        </body></html>
        """
        with patch("data.crawl.http_get", return_value=html):
            refs = collect_top_level_articles([])
        assert len(refs) == 1


# ── ArticleRef shape sanity ───────────────────────────────────────────


def test_article_ref_is_dataclass_like():
    ref = ArticleRef(
        url="https://portal.311.nyc.gov/article/?kanumber=KA-1",
        ka_number="KA-1",
        category="Noise",
        subcategories=["Loud Music"],
        title="Some Title",
        parent_ka=None,
    )
    assert ref.ka_number == "KA-1"
    assert ref.parent_ka is None
    assert ref.subcategories == ["Loud Music"]