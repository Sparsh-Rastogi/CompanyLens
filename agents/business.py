"""Agent II: Business & Competitors (three dedicated passes: overview, products/launches, competitors)."""

from __future__ import annotations

import asyncio
from typing import Optional

import config
import llm
from schema import (
    Business,
    BusinessOverviewExtraction,
    CompetitorsExtraction,
    Entity,
    ProductsExtraction,
)
import search

OVERVIEW_SYSTEM_PROMPT = """
You are Agent II-A (Business Overview & Model) in a company research pipeline.
Extract ONLY facts supported by the provided search results:
- summary: Clear 2-3 sentence overview of what the company does.
- business_model: How the company generates revenue (SaaS, transaction fees, lending, ads, etc.).
- industries: List of 3-6 concise industry/sector strings served (e.g. ["Fintech", "Online Payments", "E-commerce"]).
""".strip()

PRODUCTS_SYSTEM_PROMPT = """
You are Agent II-B (Products & New Launches) in a company research pipeline.
Extract a thorough list of the company's named products, platforms, developer tools, AI offerings, and recent product launches from the search results.
- Include both flagship core products AND notable newer/specialized products (e.g. AI platforms, developer suites, banking/POS tools) whenever mentioned in the search results.
- Each Product must have a specific name, concrete description, and valid source(s).
""".strip()

COMPETITORS_SYSTEM_PROMPT = """
You are Agent II-C (Competitors & Differentiation) in a company research pipeline.
Extract 4 to 6 key competitors supported by the provided search results.
For each competitor, write a specific, concrete explanation in "how_they_differ"
(e.g. "PayU offers enterprise payment processing across emerging markets; Razorpay emphasizes developer-friendly APIs, UPI, and neobanking via RazorpayX").
""".strip()


async def _run_overview(
    entity: Entity,
    conflict_note: Optional[str],
    semaphore: Optional[asyncio.Semaphore],
) -> BusinessOverviewExtraction:
    queries = [
        f"{entity.name} business model revenue streams",
        f"{entity.name} overview industries served",
    ]
    results = await search.search_many(
        queries,
        max_results=config.MAX_SEARCH_RESULTS,
        enrich_pages=True,
        max_scrape_pages=config.MAX_SCRAPE_PAGES_PER_AGENT,
        wikipedia_company=entity.name,
    )
    if not results:
        return BusinessOverviewExtraction()

    allowed_urls = search.collect_urls(results)
    title_by_url = {r["url"]: r["title"] for r in results}
    conflict_block = f"\nCRITIC NOTE:\n{conflict_note}\n" if conflict_note else ""
    prompt = (
        f"Company: {entity.name}\n"
        f"Description: {entity.description}\n"
        f"{conflict_block}\n"
        f"Search results:\n{search.format_results_for_prompt(results)}\n\n"
        "Extract BusinessOverviewExtraction JSON."
    )
    return await llm.ask(
        system=OVERVIEW_SYSTEM_PROMPT,
        prompt=prompt,
        schema=BusinessOverviewExtraction,
        allowed_urls=allowed_urls,
        model=config.FAST_MODEL,
        semaphore=None,
        title_by_url=title_by_url,
    )


async def _run_products(
    entity: Entity,
    semaphore: Optional[asyncio.Semaphore],
) -> ProductsExtraction:
    queries = [
        f"{entity.name} products suite platform services",
        f"{entity.name} new product launch features AI tools",
    ]
    results = await search.search_many(
        queries,
        max_results=config.MAX_SEARCH_RESULTS,
        enrich_pages=True,
        max_scrape_pages=config.MAX_SCRAPE_PAGES_PER_AGENT,
    )
    if not results:
        return ProductsExtraction()

    allowed_urls = search.collect_urls(results)
    title_by_url = {r["url"]: r["title"] for r in results}
    prompt = (
        f"Company: {entity.name}\n"
        f"Website: {entity.website or 'unknown'}\n\n"
        f"Search results:\n{search.format_results_for_prompt(results)}\n\n"
        "Extract all notable products and launches into ProductsExtraction JSON."
    )
    return await llm.ask(
        system=PRODUCTS_SYSTEM_PROMPT,
        prompt=prompt,
        schema=ProductsExtraction,
        allowed_urls=allowed_urls,
        model=config.SMART_MODEL,
        semaphore=None,
        title_by_url=title_by_url,
    )


async def _run_competitors(
    entity: Entity,
    semaphore: Optional[asyncio.Semaphore],
) -> CompetitorsExtraction:
    queries = [
        f"{entity.name} top competitors alternatives",
        f"{entity.name} vs competitors comparison",
    ]
    results = await search.search_many(
        queries,
        max_results=config.MAX_SEARCH_RESULTS,
        enrich_pages=True,
        max_scrape_pages=config.MAX_SCRAPE_PAGES_PER_AGENT,
    )
    if not results:
        return CompetitorsExtraction()

    allowed_urls = search.collect_urls(results)
    title_by_url = {r["url"]: r["title"] for r in results}
    prompt = (
        f"Company: {entity.name}\n"
        f"Description: {entity.description}\n\n"
        f"Search results:\n{search.format_results_for_prompt(results)}\n\n"
        "Extract key competitors with concrete differences into CompetitorsExtraction JSON."
    )
    return await llm.ask(
        system=COMPETITORS_SYSTEM_PROMPT,
        prompt=prompt,
        schema=CompetitorsExtraction,
        allowed_urls=allowed_urls,
        model=config.SMART_MODEL,
        semaphore=None,
        title_by_url=title_by_url,
    )


async def run(
    entity: Entity,
    conflict_note: Optional[str] = None,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Business:
    """Research business overview, products/launches, and competitors."""
    overview_res, products_res, comp_res = await asyncio.gather(
        _run_overview(entity, conflict_note, semaphore),
        _run_products(entity, semaphore),
        _run_competitors(entity, semaphore),
        return_exceptions=True,
    )

    overview = overview_res if isinstance(overview_res, BusinessOverviewExtraction) else BusinessOverviewExtraction()
    products = products_res if isinstance(products_res, ProductsExtraction) else ProductsExtraction()
    competitors = comp_res if isinstance(comp_res, CompetitorsExtraction) else CompetitorsExtraction()

    return Business(
        summary=overview.summary,
        products=products.products,
        industries=overview.industries,
        business_model=overview.business_model,
        competitors=competitors.competitors,
    )
