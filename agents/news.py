"""Agent III: News & Updates."""

from __future__ import annotations

import asyncio
from datetime import date
from typing import List, Optional

import config
import llm
from schema import Entity, NewsCollection, NewsItem
import search

SYSTEM_PROMPT = """
You are Agent III (News & Updates) in a company research pipeline.
Extract 5 to 10 notable recent news items (roughly the last 12 months) from the search results:
acquisitions, partnerships, funding, product launches, leadership changes, restructuring/layoffs, or legal events.

Rules for each NewsItem in "items":
- date: ISO date string (YYYY-MM-DD) or YYYY-MM if only month is known. Never invent a future date.
- headline: Clear, factual headline.
- summary: 1-2 sentence factual summary of the event.
- category: Must be one of: "deal", "product", "leadership", "restructuring", "legal", "other".
- sources: At least 1 exact source from the search results.

Sort items newest-first by date.
""".strip()


async def run(
    entity: Entity,
    conflict_note: Optional[str] = None,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> List[NewsItem]:
    """Research recent news and events for the company."""
    current_year = date.today().year
    queries = [
        f"{entity.name} acquisition partnership funding",
        f"{entity.name} news {current_year}",
        f"{entity.name} layoffs restructuring leadership legal",
    ]
    results = await search.search_many(
        queries,
        max_results=config.MAX_SEARCH_RESULTS,
        topic="news",
        timelimit="y",
        enrich_pages=True,
        max_scrape_pages=3,
    )
    if not results:
        results = await search.search_many(
            [f"{entity.name} latest news {current_year}"],
            max_results=config.MAX_SEARCH_RESULTS,
            enrich_pages=True,
            max_scrape_pages=3,
        )
    if not results:
        return []

    allowed_urls = search.collect_urls(results)
    title_by_url = {r["url"]: r["title"] for r in results}

    conflict_block = ""
    if conflict_note:
        conflict_block = (
            f"\nCRITIC REVIEW NOTE (resolve carefully using the search results):\n{conflict_note}\n"
        )

    prompt = (
        f"Today's date: {date.today().isoformat()}\n"
        f"Company: {entity.name}\n"
        f"Description: {entity.description}\n"
        f"{conflict_block}\n"
        f"Search results:\n{search.format_results_for_prompt(results)}\n\n"
        "Extract recent news items into the NewsCollection JSON object ({\"items\": [...]})."
    )
    collection = await llm.ask(
        system=SYSTEM_PROMPT,
        prompt=prompt,
        schema=NewsCollection,
        allowed_urls=allowed_urls,
        model=config.SMART_MODEL,
        semaphore=semaphore,
        title_by_url=title_by_url,
    )

    # Ensure newest-first ordering
    items = sorted(collection.items, key=lambda item: item.date, reverse=True)
    return items[:10]
