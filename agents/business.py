"""Agent II: Business & Competitors."""

from __future__ import annotations

import asyncio
from typing import Optional

import config
import llm
from schema import Business, Entity
import search

SYSTEM_PROMPT = """
You are Agent II (Business & Competitors) in a company research pipeline.
Extract concrete, specific facts about what the company builds, who it serves, how it
makes money, and who it competes with:
- summary: Clear 2-3 sentence overview of what the company actually does.
- products: Named products, platforms, or services with concrete descriptions (e.g. for Atlassian: Jira, Confluence, Bitbucket).
- industries: List of 3-6 industries/sectors/customer segments served (short strings, e.g. ["Fintech", "Online Payments", "B2B SaaS"]).
- business_model: How the company generates revenue (SaaS subscriptions, transaction fees, ads, hardware sales, etc.).
- competitors: 3 to 5 key competitors found in the search results or scraped comparison pages. For each competitor, explain specifically HOW they differ
  from the target company (e.g. "Paytm focuses on consumer wallet & UPI; Razorpay focuses on B2B payment gateway APIs").

Be concrete and specific. Avoid vague buzzwords without examples.
""".strip()


async def run(
    entity: Entity,
    conflict_note: Optional[str] = None,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Business:
    """Research products, industries, business model, and competitors."""
    queries = [
        f"{entity.name} products services platform",
        f"{entity.name} business model revenue how it makes money",
        f"{entity.name} top competitors alternatives vs",
    ]
    results = await search.search_many(
        queries,
        max_results=config.MAX_SEARCH_RESULTS,
        enrich_pages=True,
        max_scrape_pages=config.MAX_SCRAPE_PAGES_PER_AGENT,
        wikipedia_company=entity.name,
    )
    if not results:
        return Business()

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
        "Extract the Business JSON object."
    )
    return await llm.ask(
        system=SYSTEM_PROMPT,
        prompt=prompt,
        schema=Business,
        allowed_urls=allowed_urls,
        model=config.SMART_MODEL,
        semaphore=semaphore,
        title_by_url=title_by_url,
    )
