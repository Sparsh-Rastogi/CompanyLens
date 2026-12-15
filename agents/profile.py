"""Agent I: Profile & History."""

from __future__ import annotations

import asyncio
from typing import Optional

import config
import llm
from schema import Entity, Profile
import search

SYSTEM_PROMPT = """
You are Agent I (Profile & History) in a company research pipeline.
Extract factual company profile and history details from the provided search results:
- founded: Founding year or date (e.g. "2014" or "May 2014").
- origin_story: 2-4 sentences on how/why the company was started.
- headquarters: City, state/region, country.
- ceo: Current CEO's full name.
- founders: List of founders with name, role (e.g. "Co-founder & CEO"), and sources.
- leadership_team: Key executives (CTO, CFO, COO, President, Chair, etc.) with name, role, and sources.
- parent_company: Parent company name ONLY if it is a subsidiary/owned by another company, else null.
- employee_count: Approximate headcount with timeframe/context if stated.

Prefer official company pages, Wikipedia, and reputable news sources when multiple sources exist.
""".strip()


async def run(
    entity: Entity,
    conflict_note: Optional[str] = None,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Profile:
    """Research founding history, headquarters, leadership, and size."""
    queries = [
        f"{entity.name} founders CEO leadership",
        f"{entity.name} founded headquarters history",
        f"{entity.name} wikipedia parent company employees",
    ]
    results = await search.search_many(
        queries,
        max_results=config.MAX_SEARCH_RESULTS,
        enrich_pages=True,
        max_scrape_pages=config.MAX_SCRAPE_PAGES_PER_AGENT,
        wikipedia_company=entity.name,
    )
    if not results:
        return Profile()

    allowed_urls = search.collect_urls(results)
    title_by_url = {r["url"]: r["title"] for r in results}

    conflict_block = ""
    if conflict_note:
        conflict_block = (
            f"\nCRITIC REVIEW NOTE (resolve carefully using the search results):\n{conflict_note}\n"
        )

    prompt = (
        f"Company: {entity.name}\n"
        f"Description: {entity.description}\n"
        f"Website: {entity.website or 'unknown'}\n"
        f"{conflict_block}\n"
        f"Search results:\n{search.format_results_for_prompt(results)}\n\n"
        "Extract the Profile JSON object."
    )
    return await llm.ask(
        system=SYSTEM_PROMPT,
        prompt=prompt,
        schema=Profile,
        allowed_urls=allowed_urls,
        model=config.SMART_MODEL,
        semaphore=semaphore,
        title_by_url=title_by_url,
    )
