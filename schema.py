"""Pydantic data contracts shared across all agents, critic, and renderer."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, HttpUrl


class Source(BaseModel):
    url: HttpUrl
    title: str
    accessed: str  # ISO date (YYYY-MM-DD)


class Claim(BaseModel):
    value: str
    sources: List[Source] = Field(min_length=1)


class Entity(BaseModel):
    """Output of Agent 0 (Entity Resolver)."""

    name: str
    website: Optional[str] = None
    ticker: Optional[str] = None  # None for private companies
    description: str  # One-line summary to confirm the right company


class Person(BaseModel):
    name: str
    role: str
    sources: List[Source] = Field(min_length=1)


class Profile(BaseModel):
    """Output of Agent I (Profile & History)."""

    founded: Optional[Claim] = None
    origin_story: Optional[Claim] = None
    headquarters: Optional[Claim] = None
    ceo: Optional[Claim] = None
    founders: List[Person] = Field(default_factory=list)
    leadership_team: List[Person] = Field(default_factory=list)
    parent_company: Optional[Claim] = None
    employee_count: Optional[Claim] = None


class Product(BaseModel):
    name: str
    description: str
    sources: List[Source] = Field(min_length=1)


class Competitor(BaseModel):
    name: str
    how_they_differ: str
    sources: List[Source] = Field(min_length=1)


class Business(BaseModel):
    """Output of Agent II (Business & Competitors)."""

    summary: Optional[Claim] = None
    products: List[Product] = Field(default_factory=list)
    industries: List[str] = Field(default_factory=list)
    business_model: Optional[Claim] = None
    competitors: List[Competitor] = Field(default_factory=list)


NewsCategory = Literal[
    "deal",
    "product",
    "leadership",
    "restructuring",
    "legal",
    "other",
]


class NewsItem(BaseModel):
    """Individual item produced by Agent III (News & Updates)."""

    date: str
    headline: str
    summary: str
    category: NewsCategory = "other"
    sources: List[Source] = Field(min_length=1)


class NewsCollection(BaseModel):
    """JSON-object wrapper for Agent III LLM output."""

    items: List[NewsItem] = Field(default_factory=list)


class Financials(BaseModel):
    """Output of Agent IV (Financials)."""

    is_public: bool = False
    exchange: Optional[str] = None
    ticker: Optional[str] = None
    currency: Optional[str] = None
    price: Optional[float] = None
    market_cap: Optional[float] = None
    revenue_latest: Optional[Claim] = None
    ipo: Optional[Claim] = None
    funding_rounds: List[Claim] = Field(default_factory=list)
    valuation: Optional[Claim] = None
    price_history: List[Dict[str, object]] = Field(default_factory=list)
    sources: List[Source] = Field(default_factory=list)
    as_of: str = ""


class PrivateFinancialsExtraction(BaseModel):
    """JSON extraction schema used by Agent IV for private-company or IPO details."""

    revenue_latest: Optional[Claim] = None
    ipo: Optional[Claim] = None
    funding_rounds: List[Claim] = Field(default_factory=list)
    valuation: Optional[Claim] = None


class ProfileFactsExtraction(BaseModel):
    """Focused extraction schema for company history, HQ, size, and parent."""

    founded: Optional[Claim] = None
    origin_story: Optional[Claim] = None
    headquarters: Optional[Claim] = None
    parent_company: Optional[Claim] = None
    employee_count: Optional[Claim] = None


class ProfileLeadershipExtraction(BaseModel):
    """Focused extraction schema for CEO, founders, and executive team."""

    ceo: Optional[Claim] = None
    founders: List[Person] = Field(default_factory=list)
    leadership_team: List[Person] = Field(default_factory=list)


class BusinessOverviewExtraction(BaseModel):
    """Focused extraction schema for summary, business model, and industries."""

    summary: Optional[Claim] = None
    business_model: Optional[Claim] = None
    industries: List[str] = Field(default_factory=list)


class ProductsExtraction(BaseModel):
    """Focused extraction schema for products and new releases."""

    products: List[Product] = Field(default_factory=list)


class CompetitorsExtraction(BaseModel):
    """Focused extraction schema for competitors and differentiation."""

    competitors: List[Competitor] = Field(default_factory=list)


class FundingExtraction(BaseModel):
    """Focused extraction schema for private funding rounds and valuation."""

    funding_rounds: List[Claim] = Field(default_factory=list)
    valuation: Optional[Claim] = None


class RevenueIpoExtraction(BaseModel):
    """Focused extraction schema for latest revenue and IPO details."""

    revenue_latest: Optional[Claim] = None
    ipo: Optional[Claim] = None


class CriticReview(BaseModel):
    """Optional LLM critic check output used by Agent V."""

    conflicts: List[Dict[str, str]] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class Report(BaseModel):
    """Final merged report assembled by Agent V and rendered to data.js."""

    entity: Entity
    profile: Optional[Profile] = None
    business: Optional[Business] = None
    news: List[NewsItem] = Field(default_factory=list)
    financials: Optional[Financials] = None
    generated_on: str
    warnings: List[str] = Field(default_factory=list)
