"""Agent V: Assembler & Critic.

Merges outputs from Agents 0-IV into a validated Report, enforces 'no source, no claim',
runs rule-based and LLM consistency checks, retries a conflicting agent once, and
records unresolved conflicts or missing sections in warnings.
"""

from __future__ import annotations

import asyncio
from datetime import date
import json
import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import config
import llm
import progress
from agents import business as business_agent
from agents import financials as financials_agent
from agents import news as news_agent
from agents import profile as profile_agent
from schema import (
    Business,
    Claim,
    CriticReview,
    Entity,
    Financials,
    NewsItem,
    Profile,
    Report,
)

CRITIC_SYSTEM_PROMPT = """
You are Agent V (Critic) in a company research pipeline.
Review the merged company report sections for factual contradictions across sections:
- Conflicting CEO names between Profile and News or Leadership Team
- Conflicting founding years between Profile.founded and origin_story/summary
- Conflicting public/private status or stock ticker between Entity and Financials
- Dates in the future relative to today's date

Important:
- Do NOT warn about missing ticker or public status when a company is private (is_public=false and ticker=null is expected for private companies).

Return JSON matching CriticReview:
- conflicts: list of {"agent": "profile"|"business"|"news"|"financials", "reason": "<specific conflict>"}
  Only include an entry if a clear contradiction exists or a core field (like CEO/founders or competitors) is completely missing and re-running could help.
- warnings: short human-readable warning strings for genuine caveats or missing data.
Do NOT invent facts. Keep conflicts empty [] if sections are consistent.
""".strip()

_YEAR_RE = re.compile(r"\b(18\d{2}|19\d{2}|20\d{2})\b")
_ISO_DATE_RE = re.compile(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?")


def _filter_valid_claim(claim: Optional[Claim]) -> Optional[Claim]:
    if claim is None:
        return None
    if not claim.sources or not claim.value.strip():
        return None
    return claim


def enforce_source_requirements(report: Report) -> Report:
    """Strictly verify every Claim / sourced item in the Report has >= 1 source."""
    if report.profile is not None:
        p = report.profile
        report.profile = Profile(
            founded=_filter_valid_claim(p.founded),
            origin_story=_filter_valid_claim(p.origin_story),
            headquarters=_filter_valid_claim(p.headquarters),
            ceo=_filter_valid_claim(p.ceo),
            founders=[f for f in p.founders if f.sources],
            leadership_team=[m for m in p.leadership_team if m.sources],
            parent_company=_filter_valid_claim(p.parent_company),
            employee_count=_filter_valid_claim(p.employee_count),
        )

    if report.business is not None:
        b = report.business
        report.business = Business(
            summary=_filter_valid_claim(b.summary),
            products=[prod for prod in b.products if prod.sources],
            industries=[ind.strip() for ind in b.industries if ind and ind.strip()],
            business_model=_filter_valid_claim(b.business_model),
            competitors=[comp for comp in b.competitors if comp.sources],
        )

    report.news = [item for item in report.news if item.sources]

    if report.financials is not None:
        f = report.financials
        report.financials = Financials(
            is_public=f.is_public,
            exchange=f.exchange,
            ticker=f.ticker,
            currency=f.currency,
            price=f.price,
            market_cap=f.market_cap,
            revenue_latest=_filter_valid_claim(f.revenue_latest),
            ipo=_filter_valid_claim(f.ipo),
            funding_rounds=[c for c in f.funding_rounds if c.sources],
            valuation=_filter_valid_claim(f.valuation),
            price_history=f.price_history,
            sources=f.sources,
            as_of=f.as_of,
        )

    return report


def _extract_years(text: Optional[str]) -> List[int]:
    if not text:
        return []
    return [int(y) for y in _YEAR_RE.findall(text)]


def _normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", name.lower()).strip()


def run_rule_checks(report: Report, today: Optional[date] = None) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Run deterministic consistency checks.

    Returns:
        conflicts: list of (responsible_agent_name, conflict_description)
        advisory_warnings: non-retryable warnings (e.g. future dates, missing fields)
    """
    current_day = today or date.today()
    today_iso = current_day.isoformat()
    conflicts: List[Tuple[str, str]] = []
    advisory_warnings: List[str] = []

    profile = report.profile
    business = report.business
    financials = report.financials

    # 1. CEO consistency & completeness check
    if profile and profile.ceo is None and not profile.founders:
        conflicts.append(
            (
                "profile",
                "CEO and founders are missing from Profile; re-run profile research focusing on CEO and founders.",
            )
        )

    if profile and profile.ceo:
        ceo_name = _normalize_name(profile.ceo.value)
        for member in profile.leadership_team:
            role_lower = member.role.lower()
            if "ceo" in role_lower or "chief executive officer" in role_lower:
                if "former" in role_lower or "ex-" in role_lower:
                    continue
                member_norm = _normalize_name(member.name)
                if member_norm and ceo_name and member_norm not in ceo_name and ceo_name not in member_norm:
                    conflicts.append(
                        (
                            "profile",
                            f"Profile.ceo is '{profile.ceo.value}', but leadership_team lists "
                            f"'{member.name}' as '{member.role}'.",
                        )
                    )
                    break

        for item in report.news:
            text = f"{item.headline} {item.summary}"
            lower_text = text.lower()
            if item.category == "leadership" or "ceo" in lower_text or "chief executive" in lower_text:
                if any(kw in lower_text for kw in ("appoint", "named ceo", "new ceo", "steps down", "succeeds", "replaces")):
                    # Check if the reported CEO name appears in that leadership news item
                    ceo_tokens = [tok for tok in ceo_name.split() if len(tok) > 2]
                    if ceo_tokens and not any(tok in lower_text for tok in ceo_tokens):
                        conflicts.append(
                            (
                                "profile",
                                f"Profile.ceo is '{profile.ceo.value}', which may conflict with recent "
                                f"leadership news ({item.date}): '{item.headline}'.",
                            )
                        )
                        break

    # 2. Founding year consistency check
    if profile and profile.founded:
        founded_years = _extract_years(profile.founded.value)
        if founded_years:
            founded_year = founded_years[0]
            if founded_year > current_day.year:
                advisory_warnings.append(
                    f"Profile founding year ({founded_year}) is in the future."
                )
            if profile.origin_story:
                # Look specifically for "founded in YYYY" or "established in YYYY"
                m = re.search(
                    r"\b(?:founded|established|started|incorporated|launched)\s+(?:in\s+)?((?:18|19|20)\d{2})\b",
                    profile.origin_story.value,
                    flags=re.IGNORECASE,
                )
                if m:
                    story_year = int(m.group(1))
                    if story_year != founded_year:
                        conflicts.append(
                            (
                                "profile",
                                f"Founding year mismatch: Profile.founded states {founded_year}, "
                                f"but origin_story mentions {story_year}.",
                            )
                        )
            if business and business.summary:
                m_biz = re.search(
                    r"\b(?:founded|established|started|incorporated)\s+(?:in\s+)?((?:18|19|20)\d{2})\b",
                    business.summary.value,
                    flags=re.IGNORECASE,
                )
                if m_biz and int(m_biz.group(1)) != founded_year:
                    conflicts.append(
                        (
                            "profile",
                            f"Founding year mismatch: Profile.founded states {founded_year}, "
                            f"but business summary mentions {m_biz.group(1)}.",
                        )
                    )

    # 3. Ticker / exchange conflict
    if financials is not None:
        if report.entity.ticker and not financials.is_public:
            advisory_warnings.append(
                f"Entity resolver identified ticker '{report.entity.ticker}', "
                "but live public market data could not be confirmed; treated as private/unlisted."
            )
        elif (
            report.entity.ticker
            and financials.ticker
            and report.entity.ticker.upper() != financials.ticker.upper()
        ):
            conflicts.append(
                (
                    "financials",
                    f"Ticker mismatch: Entity has '{report.entity.ticker}', Financials has '{financials.ticker}'.",
                )
            )

    # 4. Future dates in news
    valid_news: List[NewsItem] = []
    for item in report.news:
        m_date = _ISO_DATE_RE.match(item.date.strip())
        if m_date:
            year = int(m_date.group(1))
            month = int(m_date.group(2) or "01")
            day = int(m_date.group(3) or "01")
            norm_iso = f"{year:04d}-{month:02d}-{day:02d}"
            if year > current_day.year or (len(item.date.strip()) >= 10 and norm_iso > today_iso):
                advisory_warnings.append(
                    f"Dropped news item dated in the future ({item.date}): '{item.headline}'."
                )
                continue
        valid_news.append(item)
    report.news = valid_news

    return conflicts, advisory_warnings


async def _run_llm_critic(
    report: Report,
    semaphore: Optional[asyncio.Semaphore],
) -> CriticReview:
    compact = {
        "entity": report.entity.model_dump(mode="json"),
        "profile": {
            "founded": report.profile.founded.value if report.profile and report.profile.founded else None,
            "headquarters": report.profile.headquarters.value if report.profile and report.profile.headquarters else None,
            "ceo": report.profile.ceo.value if report.profile and report.profile.ceo else None,
            "leadership_team": [
                {"name": m.name, "role": m.role}
                for m in (report.profile.leadership_team if report.profile else [])
            ],
            "origin_story": report.profile.origin_story.value if report.profile and report.profile.origin_story else None,
        }
        if report.profile
        else None,
        "business": {
            "summary": report.business.summary.value if report.business and report.business.summary else None,
        }
        if report.business
        else None,
        "news": [{"date": n.date, "headline": n.headline, "category": n.category} for n in report.news],
        "financials": {
            "is_public": report.financials.is_public,
            "ticker": report.financials.ticker,
            "exchange": report.financials.exchange,
        }
        if report.financials
        else None,
    }
    prompt = (
        f"Today's date: {date.today().isoformat()}\n\n"
        f"Merged report summary:\n{json.dumps(compact, indent=2)}\n\n"
        "Check for cross-section conflicts and return CriticReview JSON."
    )
    return await llm.ask(
        system=CRITIC_SYSTEM_PROMPT,
        prompt=prompt,
        schema=CriticReview,
        allowed_urls=None,
        model=config.FAST_MODEL,
        semaphore=semaphore,
    )


async def run(
    entity: Entity,
    results: List[Any],
    semaphore: Optional[asyncio.Semaphore] = None,
    enable_llm_critic: bool = True,
) -> Report:
    """Assemble Agent 0-IV results into a validated Report with critic & 1-retry loop."""
    today_iso = date.today().isoformat()
    warnings: List[str] = []

    agent_names = ["profile", "business", "news", "financials"]
    parsed_sections: Dict[str, Any] = {}
    for name, res in zip(agent_names, results):
        if isinstance(res, Exception):
            warnings.append(f"{name.capitalize()} research unavailable: {res}")
            parsed_sections[name] = [] if name == "news" else None
        else:
            parsed_sections[name] = res

    report = Report(
        entity=entity,
        profile=parsed_sections["profile"],
        business=parsed_sections["business"],
        news=parsed_sections["news"] or [],
        financials=parsed_sections["financials"],
        generated_on=today_iso,
        warnings=warnings,
    )
    report = enforce_source_requirements(report)

    # Consistency checks: rule-based first, LLM second
    conflicts, advisory = run_rule_checks(report)
    warnings.extend(advisory)

    if enable_llm_critic and config.GROQ_API_KEY:
        try:
            progress.log("critic", "Running LLM cross-section consistency review...")
            critic_review = await _run_llm_critic(report, semaphore=None)
            for item in critic_review.conflicts:
                agent_key = (item.get("agent") or "").strip().lower()
                reason = (item.get("reason") or "").strip()
                if agent_key in agent_names and reason:
                    conflicts.append((agent_key, reason))
            for w in critic_review.warnings:
                if w and w not in warnings:
                    warnings.append(w)
        except Exception as exc:
            progress.log("critic", f"LLM critic skipped: {exc}")

    # Retry each conflicting agent at most once
    runners: Dict[str, Callable[..., Any]] = {
        "profile": profile_agent.run,
        "business": business_agent.run,
        "news": news_agent.run,
        "financials": financials_agent.run,
    }
    retried: Set[str] = set()

    for agent_key, reason in conflicts:
        if agent_key in retried or agent_key not in runners:
            continue
        retried.add(agent_key)
        progress.log("critic", f"Retrying {agent_key}: {reason}")
        try:
            updated = await runners[agent_key](
                entity,
                conflict_note=reason,
                semaphore=semaphore,
            )
            if agent_key == "profile":
                report.profile = updated
            elif agent_key == "business":
                report.business = updated
            elif agent_key == "news":
                report.news = updated
            elif agent_key == "financials":
                report.financials = updated
        except Exception as exc:
            warnings.append(f"Critic retry for {agent_key} failed: {exc}")

    report = enforce_source_requirements(report)

    # Re-run deterministic checks after retries; any remaining conflict becomes a warning
    if retried:
        remaining_conflicts, remaining_advisory = run_rule_checks(report)
        for _, reason in remaining_conflicts:
            msg = f"Unresolved conflict: {reason}"
            if msg not in warnings:
                warnings.append(msg)
        for w in remaining_advisory:
            if w not in warnings:
                warnings.append(w)

    # Deduplicate warnings preserving order
    seen_w: Set[str] = set()
    deduped_warnings: List[str] = []
    for w in warnings:
        if w and w not in seen_w:
            seen_w.add(w)
            deduped_warnings.append(w)
    report.warnings = deduped_warnings

    return report
