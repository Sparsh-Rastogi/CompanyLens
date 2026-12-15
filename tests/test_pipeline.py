"""Unit and integration tests for the CompanyLens pipeline."""

from __future__ import annotations

import asyncio
from datetime import date
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic import ValidationError

import config
import llm
import main
import renderer
import scraper
import search
from agents import assembler
from schema import (
    Business,
    Claim,
    Competitor,
    Entity,
    Financials,
    NewsItem,
    Person,
    Product,
    Profile,
    Report,
    Source,
)


def _src(url: str = "https://example.com/article", title: str = "Example") -> Source:
    return Source(url=url, title=title, accessed="2026-12-15")


class SchemaTests(unittest.TestCase):
    def test_claim_requires_at_least_one_source(self) -> None:
        with self.assertRaises(ValidationError):
            Claim(value="Founded in 2014", sources=[])

    def test_valid_claim_passes(self) -> None:
        claim = Claim(value="2014", sources=[_src()])
        self.assertEqual(claim.value, "2014")


class LlmSanitizationTests(unittest.TestCase):
    def test_sanitize_drops_hallucinated_urls_and_empty_claims(self) -> None:
        allowed = {"https://razorpay.com/about", "https://en.wikipedia.org/wiki/Razorpay"}
        raw = {
            "founded": {
                "value": "2014",
                "sources": [
                    {"url": "https://razorpay.com/about/", "title": "About", "accessed": "2026-12-15"}
                ],
            },
            "ceo": {
                "value": "Fake CEO",
                "sources": [
                    {"url": "https://hallucinated.example.org/ceo", "title": "Fake", "accessed": "2026-12-15"}
                ],
            },
            "founders": [
                {
                    "name": "Harshil Mathur",
                    "role": "Co-founder & CEO",
                    "sources": [
                        {"url": "https://en.wikipedia.org/wiki/Razorpay", "title": "Wiki", "accessed": "2026-12-15"}
                    ],
                },
                {
                    "name": "Ghost Person",
                    "role": "Co-founder",
                    "sources": [
                        {"url": "https://bad.url.invalid", "title": "Bad", "accessed": "2026-12-15"}
                    ],
                },
            ],
            "leadership_team": [],
        }

        cleaned = llm.sanitize_payload(raw, allowed_urls=allowed)
        profile = Profile.model_validate(cleaned)
        self.assertIsNotNone(profile.founded)
        self.assertEqual(str(profile.founded.sources[0].url), "https://razorpay.com/about")
        self.assertIsNone(profile.ceo)
        self.assertEqual(len(profile.founders), 1)
        self.assertEqual(profile.founders[0].name, "Harshil Mathur")

    def test_ask_retries_on_invalid_json_and_succeeds(self) -> None:
        replies = [
            "not valid json {",
            json.dumps(
                {
                    "name": "Razorpay",
                    "website": "https://razorpay.com",
                    "ticker": None,
                    "description": "Indian B2B payment gateway and fintech platform.",
                }
            ),
        ]

        async def _fake_call(*args, **kwargs) -> str:
            return replies.pop(0)

        with patch("llm._call_groq_with_backoff", side_effect=_fake_call):
            entity = asyncio.run(
                llm.ask(
                    system="Resolve",
                    prompt="Razorpay",
                    schema=Entity,
                    allowed_urls=None,
                )
            )
        self.assertEqual(entity.name, "Razorpay")
        self.assertIsNone(entity.ticker)


class SearchTests(unittest.TestCase):
    def test_search_uses_cache_and_truncates_snippets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orig_cache = config.CACHE_DIR
            orig_key = config.TAVILY_API_KEY
            try:
                config.CACHE_DIR = Path(tmp)
                config.TAVILY_API_KEY = ""
                long_snippet = "A" * 800
                fake_results = [
                    {
                        "title": "Test Title",
                        "url": "https://example.com/1",
                        "snippet": search._truncate(long_snippet),
                        "accessed": "2026-12-15",
                    }
                ]
                with patch("search._search_ddgs", return_value=fake_results) as mock_ddgs:
                    first = search.search("test query", max_results=3)
                    second = search.search("test query", max_results=3)

                self.assertEqual(mock_ddgs.call_count, 1)
                self.assertEqual(first, second)
                self.assertLessEqual(len(first[0]["snippet"]), config.MAX_SNIPPET_CHARS)
            finally:
                config.CACHE_DIR = orig_cache
                config.TAVILY_API_KEY = orig_key

    def test_format_results_includes_page_content(self) -> None:
        formatted = search.format_results_for_prompt(
            [
                {
                    "title": "Razorpay - Wikipedia",
                    "url": "https://en.wikipedia.org/wiki/Razorpay",
                    "snippet": "Indian fintech company.",
                    "page_text": "Infobox: Founded: 2014 | Founders: Harshil Mathur, Shashank Kumar",
                    "accessed": "2026-12-15",
                }
            ]
        )
        self.assertIn("Page Content:", formatted)
        self.assertIn("Harshil Mathur", formatted)


class ScraperTests(unittest.TestCase):
    def test_extract_readable_text_reads_infobox_and_paragraphs(self) -> None:
        html = """
        <html>
          <head>
            <meta name="description" content="Razorpay is an Indian fintech." />
            <script>console.log("ignore me");</script>
          </head>
          <body>
            <nav>Menu Home About</nav>
            <table class="infobox">
              <tr><th>Founded</th><td>2014</td></tr>
              <tr><th>Key people</th><td>Harshil Mathur (CEO), Shashank Kumar (CTO)</td></tr>
            </table>
            <main>
              <p>Razorpay provides payment gateway APIs for businesses in India and Southeast Asia.</p>
            </main>
          </body>
        </html>
        """
        text = scraper.extract_readable_text(html)
        self.assertIn("Founded: 2014", text)
        self.assertIn("Harshil Mathur (CEO)", text)
        self.assertIn("payment gateway APIs", text)
        self.assertNotIn("ignore me", text)
        self.assertNotIn("Menu Home About", text)

    def test_fetch_page_text_uses_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orig_cache = config.CACHE_DIR
            try:
                config.CACHE_DIR = Path(tmp)
                sample_html = "<html><body><main><p>Founded in 2014 in Bengaluru by Harshil Mathur.</p></main></body></html>"
                with patch("scraper._fetch_html", return_value=sample_html) as mock_fetch:
                    first = scraper.fetch_page_text("https://example.com/about")
                    second = scraper.fetch_page_text("https://example.com/about")
                self.assertEqual(mock_fetch.call_count, 1)
                self.assertEqual(first, second)
                self.assertIn("Harshil Mathur", first)
            finally:
                config.CACHE_DIR = orig_cache


class AssemblerTests(unittest.TestCase):
    def test_rule_checks_detect_ceo_conflict_and_retry_once(self) -> None:
        entity = Entity(
            name="Acme Corp",
            website="https://acme.example.com",
            ticker=None,
            description="Example company.",
        )
        profile_bad = Profile(
            founded=Claim(value="2015", sources=[_src()]),
            ceo=Claim(value="Alice Smith", sources=[_src()]),
            leadership_team=[
                Person(name="Bob Jones", role="Chief Executive Officer", sources=[_src()])
            ],
        )
        profile_fixed = Profile(
            founded=Claim(value="2015", sources=[_src()]),
            ceo=Claim(value="Bob Jones", sources=[_src()]),
            leadership_team=[
                Person(name="Bob Jones", role="Chief Executive Officer", sources=[_src()])
            ],
        )
        biz = Business(
            summary=Claim(value="Builds widgets.", sources=[_src()]),
            products=[Product(name="Widget", description="Core widget", sources=[_src()])],
            industries=["Manufacturing"],
            competitors=[
                Competitor(
                    name="RivalCo",
                    how_they_differ="RivalCo focuses on hardware; Acme on software.",
                    sources=[_src()],
                )
            ],
        )
        future_news = [
            NewsItem(
                date="2099-01-01",
                headline="Future event",
                summary="Should be dropped",
                category="other",
                sources=[_src()],
            ),
            NewsItem(
                date="2026-05-01",
                headline="Valid event",
                summary="Real update",
                category="product",
                sources=[_src()],
            ),
        ]
        fin = Financials(is_public=False, as_of="2026-12-15")

        with patch("agents.profile.run", new=AsyncMock(return_value=profile_fixed)) as mock_retry:
            report = asyncio.run(
                assembler.run(
                    entity,
                    [profile_bad, biz, future_news, fin],
                    enable_llm_critic=False,
                )
            )

        self.assertEqual(mock_retry.await_count, 1)
        self.assertEqual(report.profile.ceo.value, "Bob Jones")
        self.assertEqual(len(report.news), 1)
        self.assertEqual(report.news[0].headline, "Valid event")
        self.assertTrue(any("future" in w.lower() for w in report.warnings))

    def test_failed_agent_is_gracefully_handled(self) -> None:
        entity = Entity(name="TinyCo", description="Small startup.")
        report = asyncio.run(
            assembler.run(
                entity,
                [RuntimeError("network down"), None, [], None],
                enable_llm_critic=False,
            )
        )
        self.assertIsNone(report.profile)
        self.assertTrue(any("Profile research unavailable" in w for w in report.warnings))


class RendererAndEndToEndTests(unittest.TestCase):
    def test_renderer_writes_site_and_landing_page(self) -> None:
        entity = Entity(
            name="Atlassian",
            website="https://www.atlassian.com",
            ticker="TEAM",
            description="Team collaboration and productivity software.",
        )
        report = Report(
            entity=entity,
            profile=Profile(
                founded=Claim(value="2002", sources=[_src("https://www.atlassian.com/company")]),
                ceo=Claim(value="Mike Cannon-Brookes", sources=[_src()]),
            ),
            business=Business(
                summary=Claim(value="Builds team collaboration software.", sources=[_src()]),
                products=[Product(name="Jira", description="Issue tracking", sources=[_src()])],
                industries=["Enterprise Software"],
                competitors=[
                    Competitor(
                        name="Asana",
                        how_they_differ="Asana focuses on marketing/general work; Jira on software engineering.",
                        sources=[_src()],
                    )
                ],
            ),
            news=[
                NewsItem(
                    date="2026-10-01",
                    headline="Atlassian expands AI features",
                    summary="New Rovo updates launched.",
                    category="product",
                    sources=[_src()],
                )
            ],
            financials=Financials(
                is_public=True,
                exchange="NMS",
                ticker="TEAM",
                currency="USD",
                price=220.5,
                market_cap=58_000_000_000.0,
                price_history=[
                    {"date": "2026-01-01", "close": 200.0},
                    {"date": "2026-06-01", "close": 220.5},
                ],
                sources=[_src("https://finance.yahoo.com/quote/TEAM", "Yahoo Finance")],
                as_of="2026-12-15 12:00 UTC",
            ),
            generated_on=date.today().isoformat(),
            warnings=[],
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            index_path = renderer.write(report, output_root=out_root)
            self.assertTrue(index_path.exists())
            self.assertTrue((out_root / "atlassian" / "style.css").exists())
            self.assertTrue((out_root / "atlassian" / "app.js").exists())
            data_js = (out_root / "atlassian" / "data.js").read_text(encoding="utf-8")
            self.assertTrue(data_js.startswith("window.COMPANY = "))
            self.assertIn('"TEAM"', data_js)
            landing = (out_root / "index.html").read_text(encoding="utf-8")
            self.assertIn("Atlassian", landing)
            self.assertIn("atlassian/index.html", landing)

    def test_main_run_end_to_end_mocked(self) -> None:
        entity = Entity(
            name="Razorpay",
            website="https://razorpay.com",
            ticker=None,
            description="Indian payments and business banking platform.",
        )
        prof = Profile(founded=Claim(value="2014", sources=[_src("https://razorpay.com/about")]))
        biz = Business(summary=Claim(value="Provides B2B payment APIs.", sources=[_src("https://razorpay.com")]))
        news_items = [
            NewsItem(
                date="2026-11-01",
                headline="Razorpay launches new product",
                summary="Expanded cross-border payments.",
                category="product",
                sources=[_src("https://news.example.com/rp")],
            )
        ]
        fin = Financials(
            is_public=False,
            valuation=Claim(value="$7.5B", sources=[_src("https://news.example.com/val")]),
            as_of="2026-12-15 UTC",
        )

        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch("agents.resolver.run", new=AsyncMock(return_value=entity)),
                patch("agents.profile.run", new=AsyncMock(return_value=prof)),
                patch("agents.business.run", new=AsyncMock(return_value=biz)),
                patch("agents.news.run", new=AsyncMock(return_value=news_items)),
                patch("agents.financials.run", new=AsyncMock(return_value=fin)),
                patch("agents.assembler._run_llm_critic", new=AsyncMock()),
            ):
                out_index = asyncio.run(main.run("Razorpay", output_root=Path(tmp)))
                self.assertTrue(out_index.exists())
                self.assertEqual(out_index.parent.name, "razorpay")


if __name__ == "__main__":
    unittest.main()
