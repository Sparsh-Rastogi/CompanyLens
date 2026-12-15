"""Central configuration for CompanyLens.

Model names, concurrency limits, timeouts, and filesystem paths live here so
retired Groq models or tuning tweaks never require hunting through agents.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# API Keys
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "").strip()

# Groq model names (https://console.groq.com/docs/models)
# Requirements: JSON mode support and >= ~32K context window.
FAST_MODEL: str = os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b")
SMART_MODEL: str = os.getenv("GROQ_SMART_MODEL", "openai/gpt-oss-120b")

# Rate-limit & concurrency settings for Groq free tier
MAX_CONCURRENT_LLM_CALLS: int = int(os.getenv("MAX_CONCURRENT_LLM_CALLS", "2"))
LLM_MIN_DELAY_SECONDS: float = float(os.getenv("LLM_MIN_DELAY_SECONDS", "1.0"))
LLM_MAX_RETRIES: int = int(os.getenv("LLM_MAX_RETRIES", "5"))
LLM_INITIAL_BACKOFF_SECONDS: float = float(os.getenv("LLM_INITIAL_BACKOFF_SECONDS", "5.0"))
LLM_TEMPERATURE: float = 0.1

# Search, scraping & cache settings
MAX_SEARCH_RESULTS: int = int(os.getenv("MAX_SEARCH_RESULTS", "5"))
MAX_CONCURRENT_SEARCHES: int = int(os.getenv("MAX_CONCURRENT_SEARCHES", "2"))
MAX_SNIPPET_CHARS: int = int(os.getenv("MAX_SNIPPET_CHARS", "400"))
MAX_PAGE_CHARS: int = int(os.getenv("MAX_PAGE_CHARS", "1500"))
MAX_SCRAPE_PAGES_PER_AGENT: int = int(os.getenv("MAX_SCRAPE_PAGES_PER_AGENT", "4"))
MAX_PROMPT_SEARCH_CHARS: int = int(os.getenv("MAX_PROMPT_SEARCH_CHARS", "9500"))
SCRAPE_TIMEOUT_SECONDS: float = float(os.getenv("SCRAPE_TIMEOUT_SECONDS", "10.0"))
CACHE_TTL_HOURS: int = int(os.getenv("CACHE_TTL_HOURS", "24"))

# Directories
CACHE_DIR: Path = BASE_DIR / "cache"
SITE_TEMPLATE_DIR: Path = BASE_DIR / "site_template"
OUTPUT_DIR: Path = BASE_DIR / "output"
