"""Pure unit tests for data/crawl.py extraction helpers.

No DB, no network. These cover the most heavily rewritten logic in
the parent/child refactor.
"""

from __future__ import annotations

import pytest
from bs4 import BeautifulSoup

from data.crawl import (
    ArticleRef,
    BASE_URL,
    _make_ref_for_ka,
    extract_article_text,
    extract_kalinks,
    records_for_ref,
    slugify,
    split_content,
    strip_think_tags,
)


# ── strip_think_tags ──────────────────────────────────────────────────


class TestStripThinkTags:
    def test_removes_balanced_block(self):
        text = "before <think>secret reasoning</think> after"
        assert strip_think_tags(text) == "before  after"

    def test_case_insensitive(self):
        text = "before <THINK>reasoning</THINK> after"
        assert strip_think_tags(text) == "before  after"

    def test_multiline_block(self):
        text = "intro\n<think>line1\nline2\nline3</think>\nrest"
        assert strip_think_tags(text) == "intro\n\nrest"

    def test_orphan_close_tag(self):
        # The KA-02964-style corruption from the old nemotron pipeline.
        assert strip_think_tags("visible text</think>") == "visible text"

    def test_orphan_open_tag(self):
        assert strip_think_tags("<think>visible text") == "visible text"

    def test_strips_whitespace(self):
        assert strip_think_tags("  <think>x</think>  hi  ") == "hi"

    def test_leaves_non_think_text_untouched(self):
        assert strip_think_tags("plain text only") == "plain text only"

    def test_multiple_blocks(self):
        text = "a<think>1</think>b<think>2</think>c"
        assert strip_think_tags(text) == "abc"


# ── slugify ───────────────────────────────────────────────────────────


class TestSlugify:
    def test_lowercases(self):
        assert slugify("MixedCase") == "mixedcase"

    def test_replaces_non_alphanumeric_with_dash(self):
        assert slugify("How to: File a Complaint") == "how-to-file-a-complaint"

    def test_collapses_runs(self):
        assert slugify("A   B/C") == "a-b-c"

    def test_strips_leading_trailing_dashes(self):
        assert slugify("--hi--") == "hi"

    def test_empty_falls_back_to_section(self):
        assert slugify("") == "section"

    def test_whitespace_only_falls_back_to_section(self):
        assert slugify("   ") == "section"

    def test_punctuation_only_falls_back_to_section(self):
        assert slugify("!!!???") == "section"

    def test_preserves_digits(self):
        assert slugify("Step 2: Do Something") == "step-2-do-something"

    # ── Unicode behavior (pin current — non-ASCII chars are dropped, not
    # transliterated). If slugify ever adopts unicodedata transliteration,
    # these expected values should change to "cafe-hours" etc. ──────────

    @pytest.mark.parametrize(
        "text,expected",
        [
            ("Café Hours", "caf-hours"),       # é dropped → "caf"
            ("Über Wachen", "ber-wachen"),     # Ü dropped → "ber"
            ("Step 2: Do Something ✨", "step-2-do-something"),  # emoji dropped
            ("Naïve Résumé", "na-ve-r-sum"),     # accents dropped (ï, é), hyphens at gaps
        ],
    )
    def test_unicode_non_ascii_chars_dropped(self, text, expected):
        assert slugify(text) == expected

    def test_chinese_chars_dropped(self):
        # CJK chars are non-alphanumeric per \w in ASCII mode → dropped.
        assert slugify("步骤 1") == "1"

    def test_pure_accented_word_keeps_ascii_letters(self):
        # "über" → ü dropped, b and r survive → "ber"
        assert slugify("über") == "ber"

    def test_all_non_ascii_no_ascii_letters_falls_back_to_section(self):
        # No ASCII alphanumerics at all → "section".
        assert slugify("步骤") == "section"


# ── split_content ─────────────────────────────────────────────────────


def _soup(html_fragment: str) -> BeautifulSoup:
    # Wrap in a div so we can select .ka-content as the parent.
    return BeautifulSoup(f'<div class="ka-content">{html_fragment}</div>', "html.parser")


class TestSplitContent:
    def test_no_accordion_returns_whole_text_no_children(self):
        soup = _soup("<p>Just a paragraph.</p><p>Second.</p>")
        content_el = soup.select_one(".ka-content")
        summary, children = split_content(content_el)
        assert "Just a paragraph." in summary
        assert "Second." in summary
        assert children == []

    def test_accordion_cards_summary_plus_titled_children(self):
        html = """
        <div class="accordion">
          <div class="card">
            <div class="card-body">Summary text here.</div>
          </div>
          <div class="card">
            <div class="card-header"><h4>Eligibility</h4></div>
            <div class="card-body">You must be a resident.</div>
          </div>
          <div class="card">
            <div class="card-header"><h4>How to Apply</h4></div>
            <div class="card-body">Visit the office.</div>
          </div>
        </div>
        """
        content_el = _soup(html).select_one(".ka-content")
        summary, children = split_content(content_el)
        assert summary == "Summary text here."
        assert len(children) == 2
        assert children[0] == {"heading": "Eligibility", "text": "You must be a resident."}
        assert children[1] == {"heading": "How to Apply", "text": "Visit the office."}

    def test_panel_group_fallback(self):
        html = """
        <div class="panel-group">
          <div class="panel">
            <div class="panel-body">Overview.</div>
          </div>
          <div class="panel">
            <div class="panel-heading"><h3>Fees</h3></div>
            <div class="panel-body">Free of charge.</div>
          </div>
        </div>
        """
        content_el = _soup(html).select_one(".ka-content")
        summary, children = split_content(content_el)
        assert summary == "Overview."
        assert len(children) == 1
        assert children[0]["heading"] == "Fees"
        assert children[0]["text"] == "Free of charge."

    def test_empty_body_card_skipped(self):
        html = """
        <div class="accordion">
          <div class="card"><div class="card-body">Keep.</div></div>
          <div class="card">
            <div class="card-header"><h4>Empty</h4></div>
            <div class="card-body"></div>
          </div>
        </div>
        """
        content_el = _soup(html).select_one(".ka-content")
        summary, children = split_content(content_el)
        assert summary == "Keep."
        assert children == []

    def test_multiple_summary_cards_joined(self):
        html = """
        <div class="accordion">
          <div class="card"><div class="card-body">First summary.</div></div>
          <div class="card"><div class="card-body">Second summary.</div></div>
          <div class="card">
            <div class="card-header"><h4>Titled</h4></div>
            <div class="card-body">Body.</div>
          </div>
        </div>
        """
        content_el = _soup(html).select_one(".ka-content")
        summary, children = split_content(content_el)
        assert summary == "First summary.\n\nSecond summary."
        assert len(children) == 1

    def test_heading_h2_h3_h4_all_matched(self):
        for tag in ("h2", "h3", "h4"):
            html = f"""
            <div class="accordion">
              <div class="card"><div class="card-body">Sum.</div></div>
              <div class="card">
                <div class="card-header"><{tag}>Heading via {tag}</{tag}></div>
                <div class="card-body">Body.</div>
              </div>
            </div>
            """
            content_el = _soup(html).select_one(".ka-content")
            _, children = split_content(content_el)
            assert len(children) == 1
            assert children[0]["heading"] == f"Heading via {tag}"

    def test_panel_expand_body_selector(self):
        # The third body fallback in split_content: .panel-expand.
        html = """
        <div class="accordion">
          <div class="card"><div class="card-body">Sum.</div></div>
          <div class="card">
            <div class="card-header"><h4>Expand Section</h4></div>
            <div class="panel-expand">Body from panel-expand.</div>
          </div>
        </div>
        """
        content_el = _soup(html).select_one(".ka-content")
        summary, children = split_content(content_el)
        assert summary == "Sum."
        assert len(children) == 1
        assert children[0]["heading"] == "Expand Section"
        assert children[0]["text"] == "Body from panel-expand."

    def test_card_with_no_body_and_no_header_skipped(self):
        # Neither .card-body nor a heading → card contributes nothing.
        html = """
        <div class="accordion">
          <div class="card"><div class="card-body">Keep.</div></div>
          <div class="card"><div class="unrelated">Ignored</div></div>
        </div>
        """
        content_el = _soup(html).select_one(".ka-content")
        summary, children = split_content(content_el)
        # The empty card falls back to `or card` for body, but get_text on
        # the whole card yields nothing useful → "Keep." only, no children.
        assert "Keep." in summary
        assert children == []


# ── extract_kalinks ───────────────────────────────────────────────────


class TestExtractKalinks:
    def _content(self, html: str):
        return BeautifulSoup(f'<div class="ka-content">{html}</div>', "html.parser").select_one(
            ".ka-content"
        )

    def test_extracts_kanumber_query_param(self):
        el = self._content('<a href="/article/?kanumber=KA-1234">link</a>')
        assert extract_kalinks(el) == {"KA-1234"}

    def test_excludes_mailto(self):
        el = self._content('<a href="mailto:help@nyc.gov">help</a>')
        assert extract_kalinks(el) == set()

    def test_excludes_external_host(self):
        el = self._content('<a href="https://example.com/article/?kanumber=KA-9999">x</a>')
        assert extract_kalinks(el) == set()

    def test_allows_portal_host(self):
        el = self._content(
            '<a href="https://portal.311.nyc.gov/article/?kanumber=KA-5555">x</a>'
        )
        assert extract_kalinks(el) == {"KA-5555"}

    def test_returns_set(self):
        el = self._content(
            '<a href="?kanumber=KA-1">a</a><a href="?kanumber=KA-2">b</a>'
        )
        result = extract_kalinks(el)
        assert isinstance(result, set)
        assert result == {"KA-1", "KA-2"}

    def test_dedupes(self):
        el = self._content(
            '<a href="?kanumber=KA-1">a</a><a href="?kanumber=KA-1">b</a>'
        )
        assert extract_kalinks(el) == {"KA-1"}

    def test_ignores_anchor_without_ka(self):
        el = self._content('<a href="/some-other-page">no ka</a>')
        assert extract_kalinks(el) == set()

    def test_protocol_relative_portal_url_allowed(self):
        # "//portal.311.nyc.gov/..." starts with "//" not "http", so the
        # external-host guard (`startswith("http")`) doesn't reject it.
        # parse_ka_number extracts the KA regardless of host.
        el = self._content('<a href="//portal.311.nyc.gov/article/?kanumber=KA-7777">x</a>')
        assert extract_kalinks(el) == {"KA-7777"}

    def test_fragment_only_href_with_ka_extracted(self):
        # "#KA-123" — no kanumber query param, so parse_ka_number returns None.
        el = self._content('<a href="#KA-123">anchor</a>')
        assert extract_kalinks(el) == set()

    def test_relative_url_with_ka_and_other_params(self):
        el = self._content('<a href="/article/?kanumber=KA-9&lang=en">x</a>')
        assert extract_kalinks(el) == {"KA-9"}

    def test_anchor_without_href_ignored(self):
        # <a> with no href attribute at all.
        el = self._content("<a>just text</a>")
        assert extract_kalinks(el) == set()

    def test_empty_href_ignored(self):
        el = self._content('<a href="">empty</a>')
        assert extract_kalinks(el) == set()


# ── extract_article_text ──────────────────────────────────────────────


class TestExtractArticleText:
    def test_returns_full_tuple(self):
        html = """
        <html><body>
          <h1 class="entry-title">Noise Complaint</h1>
          <div class="ka-content">
            <div class="accordion">
              <div class="card"><div class="card-body">Summary.</div></div>
              <div class="card">
                <div class="card-header"><h4>After Hours</h4></div>
                <div class="card-body">Call 311.</div>
              </div>
            </div>
            <a href="?kanumber=KA-99">related</a>
          </div>
        </body></html>
        """
        title, summary, children, kalinks = extract_article_text(html)
        assert title == "Noise Complaint"
        assert summary == "Summary."
        assert len(children) == 1
        assert children[0]["heading"] == "After Hours"
        assert kalinks == {"KA-99"}

    def test_title_from_page_title_fallback(self):
        html = """
        <html><body>
          <h1 class="page-title">Alt Title</h1>
          <div class="ka-content"><p>Body.</p></div>
        </body></html>
        """
        title, _, _, _ = extract_article_text(html)
        assert title == "Alt Title"

    def test_missing_ka_content_raises(self):
        html = "<html><body><h1>No content</h1></body></html>"
        try:
            extract_article_text(html)
            assert False, "expected RuntimeError"
        except RuntimeError as e:
            assert ".ka-content" in str(e)

    def test_strips_think_tags_from_summary(self):
        # Use escaped entities so the tags survive as literal text in the
        # extracted summary (this mirrors the safety-net scenario: old DB
        # rows re-embedded verbatim). BeautifulSoup would otherwise parse
        # unescaped  as an unknown element and include its text
        # content via get_text(), leaving nothing for strip_think_tags.
        html = """
        <html><body>
          <div class="ka-content"><p>intro &lt;think&gt;secret&lt;/think&gt; visible</p></div>
        </body></html>
        """
        _, summary, _, _ = extract_article_text(html)
        assert "secret" not in summary
        assert "visible" in summary
        assert "intro" in summary

    def test_strips_think_tags_from_child_text(self):
        # The repair script's whole point is purging  pollution.
        # Children must be cleaned too, not just the summary — otherwise
        # re-embedded child records keep the corruption.
        html = """
        <html><body>
          <h1 class="entry-title">Parent</h1>
          <div class="ka-content">
            <div class="accordion">
              <div class="card"><div class="card-body">Clean summary.</div></div>
              <div class="card">
                <div class="card-header"><h4>Sub</h4></div>
                <div class="card-body">intro &lt;think&gt;secret reasoning&lt;/think&gt; visible child text</div>
              </div>
            </div>
          </div>
        </body></html>
        """
        _, summary, children, _ = extract_article_text(html)
        assert summary == "Clean summary."
        assert len(children) == 1
        assert "secret reasoning" not in children[0]["text"]
        assert "visible child text" in children[0]["text"]
        assert "intro" in children[0]["text"]


# ── records_for_ref ───────────────────────────────────────────────────


def _ref(ka: str = "KA-001", title: str = "Parent", category: str = "Noise") -> ArticleRef:
    return ArticleRef(
        url=f"{BASE_URL}/article/?kanumber={ka}",
        ka_number=ka,
        category=category,
        subcategories=["Loud Music"],
        title=title,
        parent_ka=None,
    )


class TestRecordsForRef:
    def test_parent_record_only_when_no_children(self):
        html = """
        <html><body>
          <h1 class="entry-title">Solo Article</h1>
          <div class="ka-content"><p>Just a summary.</p></div>
        </body></html>
        """
        records, kalinks = records_for_ref(_ref(), html)
        assert len(records) == 1
        parent = records[0]
        assert parent.ref.parent_ka is None
        assert parent.title == "Solo Article"
        assert parent.help_text == "Just a summary."
        assert parent.embed_text == "Just a summary."
        assert parent.slug is None
        assert kalinks == set()

    def test_emits_parent_plus_one_child_per_card(self):
        html = """
        <html><body>
          <h1 class="entry-title">Parent</h1>
          <div class="ka-content">
            <div class="accordion">
              <div class="card"><div class="card-body">Summary.</div></div>
              <div class="card">
                <div class="card-header"><h4>Eligibility</h4></div>
                <div class="card-body">Must reside.</div>
              </div>
              <div class="card">
                <div class="card-header"><h4>How to Apply</h4></div>
                <div class="card-body">Apply online.</div>
              </div>
            </div>
          </div>
        </body></html>
        """
        records, _ = records_for_ref(_ref(ka="KA-100"), html)
        assert len(records) == 3
        # Parent
        assert records[0].ref.parent_ka is None
        assert records[0].ref.ka_number == "KA-100"
        assert records[0].help_text == "Summary."
        # Children
        c1, c2 = records[1], records[2]
        assert c1.ref.ka_number == "KA-100-eligibility"
        assert c1.ref.url == f"{BASE_URL}/article/?kanumber=KA-100#eligibility"
        assert c1.ref.parent_ka == "KA-100"
        assert c1.slug == "eligibility"
        assert c1.title == "Eligibility"
        assert c1.help_text == "Must reside."
        assert c2.ref.ka_number == "KA-100-how-to-apply"
        assert c2.slug == "how-to-apply"

    def test_child_embed_text_includes_parent_title_and_heading(self):
        html = """
        <html><body>
          <h1 class="entry-title">Noise</h1>
          <div class="ka-content">
            <div class="accordion">
              <div class="card"><div class="card-body">Sum.</div></div>
              <div class="card">
                <div class="card-header"><h4>After Hours</h4></div>
                <div class="card-body">Call 311.</div>
              </div>
            </div>
          </div>
        </body></html>
        """
        records, _ = records_for_ref(_ref(ka="KA-7"), html)
        child = records[1]
        assert child.embed_text == "Noise — After Hours\nCall 311."

    def test_child_embed_text_falls_back_to_ref_title(self):
        # No <h1> in the HTML; should use ref.title.
        html = """
        <html><body>
          <div class="ka-content">
            <div class="accordion">
              <div class="card"><div class="card-body">Sum.</div></div>
              <div class="card">
                <div class="card-header"><h4>Sub</h4></div>
                <div class="card-body">Body.</div>
              </div>
            </div>
          </div>
        </body></html>
        """
        records, _ = records_for_ref(_ref(ka="KA-8", title="RefTitle"), html)
        assert records[1].embed_text == "RefTitle — Sub\nBody."

    def test_duplicate_headings_get_suffixed_slugs(self):
        html = """
        <html><body>
          <h1 class="entry-title">Dup</h1>
          <div class="ka-content">
            <div class="accordion">
              <div class="card"><div class="card-body">Sum.</div></div>
              <div class="card">
                <div class="card-header"><h4>Steps</h4></div>
                <div class="card-body">First.</div>
              </div>
              <div class="card">
                <div class="card-header"><h4>Steps</h4></div>
                <div class="card-body">Second.</div>
              </div>
              <div class="card">
                <div class="card-header"><h4>Steps</h4></div>
                <div class="card-body">Third.</div>
              </div>
            </div>
          </div>
        </body></html>
        """
        records, _ = records_for_ref(_ref(ka="KA-9"), html)
        slugs = [r.slug for r in records if r.slug]
        assert slugs == ["steps", "steps-2", "steps-3"]
        kas = [r.ref.ka_number for r in records if r.ref.parent_ka]
        assert kas == ["KA-9-steps", "KA-9-steps-2", "KA-9-steps-3"]

    def test_child_inherits_parent_category_and_subcategories(self):
        html = """
        <html><body>
          <h1 class="entry-title">P</h1>
          <div class="ka-content">
            <div class="accordion">
              <div class="card"><div class="card-body">Sum.</div></div>
              <div class="card">
                <div class="card-header"><h4>Sub</h4></div>
                <div class="card-body">Body.</div>
              </div>
            </div>
          </div>
        </body></html>
        """
        records, _ = records_for_ref(_ref(ka="KA-10", category="Sanitation"), html)
        child = records[1]
        assert child.ref.category == "Sanitation"
        assert child.ref.subcategories == ["Loud Music"]

    def test_parent_embed_text_falls_back_through_chain(self):
        # No summary, no h1 title, falls back to ref.title.
        html = """
        <html><body>
          <div class="ka-content">
            <div class="accordion">
              <div class="card"><div class="card-body"></div></div>
            </div>
          </div>
        </body></html>
        """
        records, _ = records_for_ref(_ref(ka="KA-11", title="Fallback Title"), html)
        # Empty summary and empty children -> parent embed_text falls back to title.
        # Note: split_content returns ("", []) when all cards have empty body.
        assert records[0].embed_text == "Fallback Title"

    def test_kalinks_passed_through(self):
        html = """
        <html><body>
          <h1 class="entry-title">P</h1>
          <div class="ka-content">
            <p>Summary.</p>
            <a href="?kanumber=KA-200">related</a>
            <a href="?kanumber=KA-300">other</a>
          </div>
        </body></html>
        """
        _, kalinks = records_for_ref(_ref(), html)
        assert kalinks == {"KA-200", "KA-300"}


# ── _make_ref_for_ka ──────────────────────────────────────────────────


class TestMakeRefForKa:
    def test_builds_ref_with_base_url(self):
        ref = _make_ref_for_ka("KA-42", "Noise", ["Loud Music"])
        assert ref.ka_number == "KA-42"
        assert ref.url == f"{BASE_URL}/article/?kanumber=KA-42"
        assert ref.category == "Noise"
        assert ref.subcategories == ["Loud Music"]
        assert ref.parent_ka is None
        assert ref.title is None

    def test_category_defaults_to_unknown_when_none(self):
        ref = _make_ref_for_ka("KA-42", None, [])
        assert ref.category == "Unknown"