"""Agent I: Profile & History (two focused passes: company facts + leadership)."""

from __future__ import annotations

import asyncio
from typing import Optional

import config
import llm
from schema import (
    Entity,
    Profile,
    ProfileFactsExtraction,
    ProfileLeadershipExtraction,
)
import search

FACTS_SYSTEM_PROMPT = """
You are Agent I-A (Profile Facts) in a company research pipeline.
Extract ONLY factual company profile details from the provided search results:
- founded: Founding year or date (e.g. "2014").
- origin_story: 2-4 sentences on how/why the company was started.
- headquarters: City, state/region, country.
- parent_company: Parent company name ONLY if it is a subsidiary/owned by another company, else null.
- employee_count: Approximate headcount with timeframe/context if stated.

Prefer official company pages, Wikipedia, and reputable news/data sources.
""".strip()

LEADERSHIP_SYSTEM_PROMPT = """
You are Agent I-B (Profile Leadership) in a company research pipeline.
Extract ONLY leadership and founder facts supported by the provided search results:
- ceo: Current CEO's full name.
- founders: List of founders with name, role (e.g. "Co-founder & CEO"), and sources.
- leadership_team: Top 5 to 8 key current executives (CEO, CFO, COO, CTO, President, Chair). Every entry MUST include non-empty "name", "role", and "sources".
""".strip()


async def _run_facts(
    entity: Entity,
    conflict_note: Optional[str],
    semaphore: Optional[asyncio.Semaphore],
) -> ProfileFactsExtraction:
    queries = [
        f"{entity.name} founded history origin story",
        f"{entity.name} headquarters parent company employee count",
    ]
    results = await search.search_many(
        queries,
        max_results=config.MAX_SEARCH_RESULTS,
        enrich_pages=True,
        max_scrape_pages=config.MAX_SCRAPE_PAGES_PER_AGENT,
        wikipedia_company=entity.name,
    )
    if not results:
        return ProfileFactsExtraction()

    allowed_urls = search.collect_urls(results)
    title_by_url = {r["url"]: r["title"] for r in results}
    conflict_block = f"\nCRITIC NOTE:\n{conflict_note}\n" if conflict_note else ""
    prompt = (
        f"Company: {entity.name}\n"
        f"Description: {entity.description}\n"
        f"Website: {entity.website or 'unknown'}\n"
        f"{conflict_block}\n"
        f"Search results:\n{search.format_results_for_prompt(results)}\n\n"
        "Extract ProfileFactsExtraction JSON."
    )
    return await llm.ask(
        system=FACTS_SYSTEM_PROMPT,
        prompt=prompt,
        schema=ProfileFactsExtraction,
        allowed_urls=allowed_urls,
        model=config.FAST_MODEL,
        semaphore=None,
        title_by_url=title_by_url,
    )


async def _run_leadership(
    entity: Entity,
    conflict_note: Optional[str],
    semaphore: Optional[asyncio.Semaphore],
) -> ProfileLeadershipExtraction:
    queries = [
        f"{entity.name} founders CEO",
        f"{entity.name} executive leadership team CTO CFO COO",
    ]
    results = await search.search_many(
        queries,
        max_results=config.MAX_SEARCH_RESULTS,
        enrich_pages=True,
        max_scrape_pages=config.MAX_SCRAPE_PAGES_PER_AGENT,
    )
    if not results:
        return ProfileLeadershipExtraction()

    allowed_urls = search.collect_urls(results)
    title_by_url = {r["url"]: r["title"] for r in results}
    conflict_block = f"\nCRITIC NOTE:\n{conflict_note}\n" if conflict_note else ""
    prompt = (
        f"Company: {entity.name}\n"
        f"Description: {entity.description}\n"
        f"{conflict_block}\n"
        f"Search results:\n{search.format_results_for_prompt(results)}\n\n"
        "Extract ProfileLeadershipExtraction JSON."
    )
    return await llm.ask(
        system=LEADERSHIP_SYSTEM_PROMPT,
        prompt=prompt,
        schema=ProfileLeadershipExtraction,
        allowed_urls=allowed_urls,
        model=config.EXTRACTION_MODEL,
        semaphore=None,
        title_by_url=title_by_url,
    )


async def run(
    entity: Entity,
    conflict_note: Optional[str] = None,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Profile:
    """Research founding history, headquarters, size, founders, and leadership."""
    facts_res, lead_res = await asyncio.gather(
        _run_facts(entity, conflict_note, semaphore),
        _run_leadership(entity, conflict_note, semaphore),
        return_exceptions=True,
    )

    facts = facts_res if isinstance(facts_res, ProfileFactsExtraction) else ProfileFactsExtraction()
    lead = lead_res if isinstance(lead_res, ProfileLeadershipExtraction) else ProfileLeadershipExtraction()

    return Profile(
        founded=facts.founded,
        origin_story=facts.origin_story,
        headquarters=facts.headquarters,
        ceo=lead.ceo,
        founders=lead.founders,
        leadership_team=lead.leadership_team,
        parent_company=facts.parent_company,
        employee_count=facts.employee_count,
    )
