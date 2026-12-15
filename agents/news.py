"""Agent III: News & Updates (domain-dedicated passes for product launches, deals, and leadership/legal)."""

from __future__ import annotations

import asyncio
from datetime import date
import re
from typing import Dict, List, Optional, Tuple

import config
import llm
from schema import Entity, NewsCollection, NewsItem
import search

DOMAIN_SYSTEM_PROMPT = """
You are Agent III (News & Updates) in a company research pipeline.
Extract 3 to 5 notable recent news items (roughly the last 12 months) specifically matching
the assigned news focus domain from the provided search results.

Rules for each NewsItem in "items":
- date: ISO date string (YYYY-MM-DD) or YYYY-MM if only month is known. Never invent a future date.
- headline: Clear, factual headline.
- summary: 1-2 sentence factual summary of the event.
- category: Must be one of: "deal", "product", "leadership", "restructuring", "legal", "other".
- sources: At least 1 exact source from the search results.

Sort items newest-first by date.
""".strip()


async def _run_domain_news(
    entity: Entity,
    domain_label: str,
    focus_instruction: str,
    queries: List[str],
    conflict_note: Optional[str],
    semaphore: Optional[asyncio.Semaphore],
    include_web: bool = False,
) -> List[NewsItem]:
    results = await search.search_many(
        queries,
        max_results=config.MAX_SEARCH_RESULTS,
        topic="news",
        timelimit="y",
        enrich_pages=True,
        max_scrape_pages=3,
    )
    if include_web or not results:
        web_results = await search.search_many(
            queries,
            max_results=config.MAX_SEARCH_RESULTS,
            topic="general",
            timelimit="y",
            enrich_pages=True,
            max_scrape_pages=3,
        )
        seen = {r["url"] for r in results}
        for wr in web_results:
            if wr["url"] not in seen:
                seen.add(wr["url"])
                results.append(wr)
    if not results:
        return []

    allowed_urls = search.collect_urls(results)
    title_by_url = {r["url"]: r["title"] for r in results}
    conflict_block = f"\nCRITIC NOTE:\n{conflict_note}\n" if conflict_note else ""
    prompt = (
        f"Today's date: {date.today().isoformat()}\n"
        f"Company: {entity.name}\n"
        f"Domain focus ({domain_label}): {focus_instruction}\n"
        f"{conflict_block}\n"
        f"Search results:\n{search.format_results_for_prompt(results)}\n\n"
        "Extract matching news items into NewsCollection JSON ({\"items\": [...]})."
    )
    collection = await llm.ask(
        system=DOMAIN_SYSTEM_PROMPT,
        prompt=prompt,
        schema=NewsCollection,
        allowed_urls=allowed_urls,
        model=config.EXTRACTION_MODEL,
        semaphore=None,
        title_by_url=title_by_url,
    )
    return collection.items


def _dedupe_news(items: List[NewsItem]) -> List[NewsItem]:
    seen_keys = set()
    deduped: List[NewsItem] = []
    for item in items:
        norm_title = re.sub(r"[^a-z0-9]+", " ", item.headline.lower()).strip()
        first_url = str(item.sources[0].url) if item.sources else ""
        if norm_title in seen_keys or (first_url and first_url in seen_keys):
            continue
        if norm_title:
            seen_keys.add(norm_title)
        if first_url:
            seen_keys.add(first_url)
        deduped.append(item)
    return deduped


async def run(
    entity: Entity,
    conflict_note: Optional[str] = None,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> List[NewsItem]:
    """Research recent news across dedicated product, deal, and governance/legal domains."""
    current_year = date.today().year
    domains: List[Tuple[str, str, List[str]]] = [
        (
            "Product Releases & Tech Launches",
            "Focus strictly on new product launches, feature releases, AI tools, and platform updates (category: 'product').",
            [f"{entity.name} product launch release {current_year}"],
        ),
        (
            "Deals, Funding, Partnerships & IPO",
            "Focus strictly on acquisitions, strategic partnerships, funding rounds, and IPO/expansion deals (category: 'deal').",
            [f"{entity.name} acquisition partnership funding IPO {current_year}"],
        ),
        (
            "Leadership, Restructuring & Legal/Regulatory",
            "Focus strictly on executive hires/departures, layoffs/restructuring, and legal/regulatory actions (categories: 'leadership', 'restructuring', 'legal').",
            [f"{entity.name} CEO leadership legal regulatory layoffs {current_year}"],
        ),
    ]

    batches = await asyncio.gather(
        *[
            _run_domain_news(
                entity,
                label,
                instruction,
                queries,
                conflict_note,
                semaphore,
                include_web=(idx == 0),
            )
            for idx, (label, instruction, queries) in enumerate(domains)
        ],
        return_exceptions=True,
    )

    all_items: List[NewsItem] = []
    for batch in batches:
        if isinstance(batch, list):
            all_items.extend(batch)

    merged = _dedupe_news(all_items)
    merged.sort(key=lambda item: item.date, reverse=True)
    return merged[:12]
