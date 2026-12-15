"""Agent IV: Financials.

- Public company: pulls price, market cap, revenue, exchange, and price history from yfinance,
  plus focused search for IPO details and revenue fallback.
- Private company: runs dedicated passes for funding/valuation and revenue/IPO filings.
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional

import config
import llm
from schema import (
    Claim,
    Entity,
    Financials,
    FundingExtraction,
    RevenueIpoExtraction,
    Source,
)
import search

FUNDING_SYSTEM_PROMPT = """
You are Agent IV-A (Funding & Valuation) in a company research pipeline.
Extract ONLY funding rounds and valuation facts supported by the provided search results:
- funding_rounds: List of funding rounds as Claims (e.g. "Series F: $375M led by Lone Pine Capital in Dec 2021").
- valuation: Latest known valuation with date/context (e.g. "$7.5B in Dec 2021").
Return null / [] if unavailable.
""".strip()

REVENUE_IPO_SYSTEM_PROMPT = """
You are Agent IV-B (Revenue & IPO) in a company research pipeline.
Extract ONLY revenue and IPO facts supported by the provided search results:
- revenue_latest: Latest reported annual or half-year revenue with period/year.
- ipo: IPO date, offering price/size, exchange, or active IPO filing status if present.
Return null if unavailable.
""".strip()


def _format_money(amount: float, currency: Optional[str]) -> str:
    prefix = f"{currency} " if currency else ""
    abs_val = abs(amount)
    if abs_val >= 1e12:
        return f"{prefix}{amount / 1e12:.2f}T"
    if abs_val >= 1e9:
        return f"{prefix}{amount / 1e9:.2f}B"
    if abs_val >= 1e6:
        return f"{prefix}{amount / 1e6:.2f}M"
    return f"{prefix}{amount:,.0f}"


def _fetch_yfinance_data(ticker: str) -> Dict[str, Any]:
    """Fetch public market numbers synchronously (run inside asyncio.to_thread)."""
    import yfinance as yf

    t = yf.Ticker(ticker)
    info: Dict[str, Any] = {}
    try:
        info = t.info or {}
    except Exception:
        info = {}

    fast_info = {}
    try:
        fi = t.fast_info
        if fi is not None:
            fast_info = {
                "last_price": getattr(fi, "last_price", None),
                "market_cap": getattr(fi, "market_cap", None),
                "currency": getattr(fi, "currency", None),
                "exchange": getattr(fi, "exchange", None),
            }
    except Exception:
        fast_info = {}

    price = info.get("currentPrice") or info.get("regularMarketPrice") or fast_info.get("last_price")
    market_cap = info.get("marketCap") or fast_info.get("market_cap")
    currency = info.get("currency") or fast_info.get("currency")
    exchange = info.get("exchange") or info.get("fullExchangeName") or fast_info.get("exchange")
    total_revenue = info.get("totalRevenue")

    price_history: List[Dict[str, object]] = []
    try:
        hist = t.history(period="1y", interval="1wk")
        if hist is not None and not hist.empty:
            for idx, row in hist.iterrows():
                close_val = row.get("Close")
                if close_val is None:
                    continue
                try:
                    close_float = round(float(close_val), 2)
                except (TypeError, ValueError):
                    continue
                dt_str = idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)[:10]
                price_history.append({"date": dt_str, "close": close_float})
    except Exception:
        price_history = []

    has_market_data = any([price is not None, market_cap is not None, len(price_history) > 0])

    return {
        "has_market_data": has_market_data,
        "exchange": str(exchange) if exchange else None,
        "currency": str(currency) if currency else None,
        "price": round(float(price), 2) if price is not None else None,
        "market_cap": float(market_cap) if market_cap is not None else None,
        "total_revenue": float(total_revenue) if total_revenue is not None else None,
        "price_history": price_history,
    }


def _dedupe_sources(sources: List[Source]) -> List[Source]:
    seen = set()
    out: List[Source] = []
    for src in sources:
        url_str = str(src.url)
        if url_str not in seen:
            seen.add(url_str)
            out.append(src)
    return out


async def _run_funding(
    entity: Entity,
    conflict_note: Optional[str],
    semaphore: Optional[asyncio.Semaphore],
) -> FundingExtraction:
    queries = [
        f"{entity.name} funding rounds investors Series",
        f"{entity.name} valuation latest round",
    ]
    results = await search.search_many(
        queries,
        max_results=config.MAX_SEARCH_RESULTS,
        enrich_pages=True,
        max_scrape_pages=3,
    )
    if not results:
        return FundingExtraction()

    allowed_urls = search.collect_urls(results)
    title_by_url = {r["url"]: r["title"] for r in results}
    conflict_block = f"\nCRITIC NOTE:\n{conflict_note}\n" if conflict_note else ""
    prompt = (
        f"Company: {entity.name}\n"
        f"{conflict_block}\n"
        f"Search results:\n{search.format_results_for_prompt(results)}\n\n"
        "Extract FundingExtraction JSON."
    )
    return await llm.ask(
        system=FUNDING_SYSTEM_PROMPT,
        prompt=prompt,
        schema=FundingExtraction,
        allowed_urls=allowed_urls,
        model=config.EXTRACTION_MODEL,
        semaphore=None,
        title_by_url=title_by_url,
    )


async def _run_revenue_ipo(
    entity: Entity,
    is_public: bool,
    conflict_note: Optional[str],
    semaphore: Optional[asyncio.Semaphore],
) -> RevenueIpoExtraction:
    if is_public and entity.ticker:
        queries = [
            f"{entity.name} {entity.ticker} IPO date price exchange",
            f"{entity.name} latest annual revenue",
        ]
    else:
        queries = [
            f"{entity.name} latest annual revenue financial results",
            f"{entity.name} IPO filing DRHP date",
        ]
    results = await search.search_many(
        queries,
        max_results=config.MAX_SEARCH_RESULTS,
        enrich_pages=True,
        max_scrape_pages=2,
    )
    if not results:
        return RevenueIpoExtraction()

    allowed_urls = search.collect_urls(results)
    title_by_url = {r["url"]: r["title"] for r in results}
    conflict_block = f"\nCRITIC NOTE:\n{conflict_note}\n" if conflict_note else ""
    prompt = (
        f"Company: {entity.name}\n"
        f"Ticker: {entity.ticker or 'None (private)'}\n"
        f"{conflict_block}\n"
        f"Search results:\n{search.format_results_for_prompt(results)}\n\n"
        "Extract RevenueIpoExtraction JSON."
    )
    return await llm.ask(
        system=REVENUE_IPO_SYSTEM_PROMPT,
        prompt=prompt,
        schema=RevenueIpoExtraction,
        allowed_urls=allowed_urls,
        model=config.FAST_MODEL,
        semaphore=None,
        title_by_url=title_by_url,
    )


async def run(
    entity: Entity,
    conflict_note: Optional[str] = None,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Financials:
    """Gather public stock metrics via yfinance or private funding/valuation via dedicated searches."""
    today_iso = date.today().isoformat()
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    yf_data: Dict[str, Any] = {"has_market_data": False}
    if entity.ticker:
        try:
            yf_data = await asyncio.to_thread(_fetch_yfinance_data, entity.ticker)
        except Exception:
            yf_data = {"has_market_data": False}

    is_public = bool(entity.ticker and yf_data.get("has_market_data"))

    if is_public:
        rev_res = await _run_revenue_ipo(entity, True, conflict_note, semaphore)
        funding = FundingExtraction()
    else:
        funding_res, rev_res_raw = await asyncio.gather(
            _run_funding(entity, conflict_note, semaphore),
            _run_revenue_ipo(entity, False, conflict_note, semaphore),
            return_exceptions=True,
        )
        funding = funding_res if isinstance(funding_res, FundingExtraction) else FundingExtraction()
        rev_res = rev_res_raw if isinstance(rev_res_raw, RevenueIpoExtraction) else RevenueIpoExtraction()

    all_sources: List[Source] = []
    revenue_claim = rev_res.revenue_latest

    if is_public and entity.ticker:
        yf_url = f"https://finance.yahoo.com/quote/{entity.ticker}"
        yf_source = Source(
            url=yf_url,
            title=f"Yahoo Finance - {entity.ticker}",
            accessed=today_iso,
        )
        all_sources.append(yf_source)
        if yf_data.get("total_revenue") is not None:
            revenue_claim = Claim(
                value=_format_money(
                    float(yf_data["total_revenue"]),
                    yf_data.get("currency"),
                ),
                sources=[yf_source],
            )

    for claim in [revenue_claim, rev_res.ipo, funding.valuation, *funding.funding_rounds]:
        if claim is not None:
            all_sources.extend(claim.sources)

    return Financials(
        is_public=is_public,
        exchange=yf_data.get("exchange") if is_public else None,
        ticker=entity.ticker if is_public else None,
        currency=yf_data.get("currency") if is_public else None,
        price=yf_data.get("price") if is_public else None,
        market_cap=yf_data.get("market_cap") if is_public else None,
        revenue_latest=revenue_claim,
        ipo=rev_res.ipo,
        funding_rounds=funding.funding_rounds,
        valuation=funding.valuation,
        price_history=yf_data.get("price_history", []) if is_public else [],
        sources=_dedupe_sources(all_sources),
        as_of=now_iso,
    )
