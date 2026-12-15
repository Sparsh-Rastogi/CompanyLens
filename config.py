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
# Distributing agents across models avoids bottlenecking all calls on one 8K-TPM bucket.
FAST_MODEL: str = os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b")
EXTRACTION_MODEL: str = os.getenv("GROQ_EXTRACTION_MODEL", "qwen/qwen3.8-27b")
SMART_MODEL: str = os.getenv("GROQ_SMART_MODEL", "openai/gpt-oss-120b")

# Rate-limit & concurrency settings for Groq free tier (per-model semaphore)
MAX_CONCURRENT_LLM_CALLS: int = int(os.getenv("MAX_CONCURRENT_LLM_CALLS", "1"))
LLM_MIN_DELAY_SECONDS: float = float(os.getenv("LLM_MIN_DELAY_SECONDS", "1.0"))
LLM_MAX_RETRIES: int = int(os.getenv("LLM_MAX_RETRIES", "4"))
LLM_INITIAL_BACKOFF_SECONDS: float = float(os.getenv("LLM_INITIAL_BACKOFF_SECONDS", "4.0"))
LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "1200"))
LLM_TEMPERATURE: float = 0.1

# Search, scraping & cache settings
MAX_SEARCH_RESULTS: int = int(os.getenv("MAX_SEARCH_RESULTS", "5"))
MAX_CONCURRENT_SEARCHES: int = int(os.getenv("MAX_CONCURRENT_SEARCHES", "4"))
MAX_SNIPPET_CHARS: int = int(os.getenv("MAX_SNIPPET_CHARS", "300"))
MAX_PAGE_CHARS: int = int(os.getenv("MAX_PAGE_CHARS", "900"))
MAX_SCRAPE_PAGES_PER_AGENT: int = int(os.getenv("MAX_SCRAPE_PAGES_PER_AGENT", "3"))
MAX_PROMPT_SEARCH_CHARS: int = int(os.getenv("MAX_PROMPT_SEARCH_CHARS", "4000"))
SCRAPE_TIMEOUT_SECONDS: float = float(os.getenv("SCRAPE_TIMEOUT_SECONDS", "4.5"))
CACHE_TTL_HOURS: int = int(os.getenv("CACHE_TTL_HOURS", "24"))

# Directories
CACHE_DIR: Path = BASE_DIR / "cache"
SITE_TEMPLATE_DIR: Path = BASE_DIR / "site_template"
OUTPUT_DIR: Path = BASE_DIR / "output"
