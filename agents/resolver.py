"""Agent 0: Entity Resolver.

Turns an arbitrary company name (even ambiguous ones like "Meta" or "Mercury")
into one specific Entity with canonical name, website, optional ticker, and description.
"""

from __future__ import annotations

import asyncio
from typing import Optional

import config
import llm
from schema import Entity
import search

SYSTEM_PROMPT = """
You are Agent 0 (Entity Resolver) in a company research pipeline.
Given search results for a user-provided company query, identify the single most
likely real company the user means.

Rules for Entity fields:
- name: Official or commonly known company name.
- website: Official homepage URL (https://...) if clearly present in results, else null.
- ticker: Primary stock ticker symbol (e.g. "META", "TEAM", "TATAMOTORS.NS") ONLY if the
  company is publicly traded according to the search results. Use null for private companies
  or subsidiaries without their own stock listing.
- description: Concise one-line description (<= 25 words) to confirm the right company.
""".strip()


async def run(
    company_name: str,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Entity:
    """Resolve a user-supplied company name into a canonical Entity."""
    queries = [
        f"{company_name} company official website",
        f"{company_name} stock ticker public or private",
    ]
    results = await search.search_many(queries, max_results=config.MAX_SEARCH_RESULTS)
    if not results:
        return Entity(
            name=company_name.strip(),
            website=None,
            ticker=None,
            description=f"Company matching '{company_name.strip()}' (no search results returned).",
        )

    prompt = (
        f"Target company query: {company_name.strip()}\n\n"
        f"Search results:\n{search.format_results_for_prompt(results)}\n\n"
        "Pick the single best matching company and return an Entity JSON object."
    )
    entity = await llm.ask(
        system=SYSTEM_PROMPT,
        prompt=prompt,
        schema=Entity,
        allowed_urls=None,
        model=config.FAST_MODEL,
        semaphore=semaphore,
    )

    # Clean up common non-ticker placeholders
    if entity.ticker:
        cleaned_ticker = entity.ticker.strip().upper()
        if cleaned_ticker in {"", "NONE", "NULL", "N/A", "NA", "PRIVATE", "UNKNOWN"}:
            entity.ticker = None
        else:
            entity.ticker = cleaned_ticker

    return entity
