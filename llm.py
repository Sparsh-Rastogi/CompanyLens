"""Groq LLM helper: JSON mode, URL verification, Pydantic validation, and retry."""

from __future__ import annotations

import asyncio
from datetime import date
import json
import re
from typing import Any, Dict, List, Optional, Set, Type, TypeVar

from groq import AsyncGroq, RateLimitError
from pydantic import BaseModel, ValidationError

import config

T = TypeVar("T", bound=BaseModel)

SHARED_GROUNDING_RULES = """
STRICT RULES:
1. Use ONLY the search results provided in the prompt. Never rely on outside knowledge or memory for facts.
2. Every fact/claim/item with a "sources" field MUST include at least one source copied verbatim from the provided search results:
   {"url": "<exact URL from search results>", "title": "<title from search results>", "accessed": "<YYYY-MM-DD>"}.
3. Never invent, modify, shorten, or guess URLs.
4. If the provided search results do not clearly support a field, set that optional field to null (or [] for lists).
5. Return valid JSON ONLY, conforming strictly to the provided JSON Schema.
""".strip()

_client: Optional[AsyncGroq] = None
_default_semaphore: Optional[asyncio.Semaphore] = None


def get_client() -> AsyncGroq:
    """Return a shared AsyncGroq client configured with GROQ_API_KEY."""
    global _client
    if not config.GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to your .env file (see .env.example)."
        )
    if _client is None:
        _client = AsyncGroq(api_key=config.GROQ_API_KEY)
    return _client


def get_semaphore() -> asyncio.Semaphore:
    """Return the module-level concurrency semaphore for Groq rate limits."""
    global _default_semaphore
    if _default_semaphore is None:
        _default_semaphore = asyncio.Semaphore(config.MAX_CONCURRENT_LLM_CALLS)
    return _default_semaphore


def schema_json(schema: Type[BaseModel]) -> str:
    """Return a compact JSON schema string to embed in prompts."""
    return json.dumps(schema.model_json_schema(), separators=(",", ":"))


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _normalize_url_lookup(allowed_urls: Set[str]) -> Dict[str, str]:
    """Map normalized URLs -> exact canonical URLs from search results."""
    lookup: Dict[str, str] = {}
    for url in allowed_urls:
        clean = url.strip()
        if not clean:
            continue
        lookup[clean] = clean
        lookup[clean.rstrip("/")] = clean
    return lookup


def _filter_sources_list(
    raw_sources: Any,
    url_lookup: Dict[str, str],
    default_title_by_url: Optional[Dict[str, str]] = None,
) -> List[Dict[str, str]]:
    if not isinstance(raw_sources, list):
        return []
    today = date.today().isoformat()
    kept: List[Dict[str, str]] = []
    seen: Set[str] = set()
    for entry in raw_sources:
        if isinstance(entry, str):
            candidate_url = entry.strip()
            title = ""
            accessed = today
        elif isinstance(entry, dict):
            candidate_url = str(entry.get("url") or "").strip()
            title = str(entry.get("title") or "").strip()
            accessed = str(entry.get("accessed") or today).strip() or today
        else:
            continue

        canonical = url_lookup.get(candidate_url) or url_lookup.get(candidate_url.rstrip("/"))
        if not canonical or canonical in seen:
            continue
        seen.add(canonical)
        if default_title_by_url and default_title_by_url.get(canonical):
            title = default_title_by_url[canonical]
        kept.append(
            {
                "url": canonical,
                "title": title or canonical,
                "accessed": accessed,
            }
        )
    return kept


def sanitize_payload(
    data: Any,
    allowed_urls: Optional[Set[str]],
    default_title_by_url: Optional[Dict[str, str]] = None,
) -> Any:
    """Enforce 'no source, no claim' by stripping unverified URLs and dropping unsourced nodes."""
    if allowed_urls is None:
        return data

    url_lookup = _normalize_url_lookup(allowed_urls)

    def _walk(node: Any) -> Any:
        if isinstance(node, list):
            cleaned_items = []
            for item in node:
                cleaned = _walk(item)
                if cleaned is not None:
                    cleaned_items.append(cleaned)
            return cleaned_items

        if isinstance(node, dict):
            # If this object represents a Claim / sourced entity (has a "sources" key)
            has_sources_key = "sources" in node
            out: Dict[str, Any] = {}
            for k, v in node.items():
                if k == "sources":
                    out[k] = _filter_sources_list(v, url_lookup, default_title_by_url)
                else:
                    out[k] = _walk(v)

            if has_sources_key:
                # Top-level wrappers (e.g. Financials) can have empty sources while holding other fields;
                # only drop Claim / Person / Product / Competitor / NewsItem objects!
                is_sourced_claim_node = any(
                    key in out
                    for key in ("value", "headline", "how_they_differ", "role", "description")
                )
                if is_sourced_claim_node and len(out.get("sources", [])) == 0:
                    return None
                if "value" in out and (
                    out["value"] is None or str(out["value"]).strip() == ""
                ):
                    return None
            return out

        return node

    return _walk(data)


def _extract_retry_after(exc: Exception) -> Optional[float]:
    response = getattr(exc, "response", None)
    if response is None:
        return None
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    retry_after = headers.get("retry-after") or headers.get("Retry-After")
    if retry_after is None:
        return None
    try:
        return float(retry_after)
    except (TypeError, ValueError):
        return None


async def _call_groq_with_backoff(
    messages: List[Dict[str, str]],
    model: str,
    semaphore: asyncio.Semaphore,
) -> str:
    client = get_client()
    delay = config.LLM_INITIAL_BACKOFF_SECONDS

    for attempt in range(config.LLM_MAX_RETRIES + 1):
        try:
            async with semaphore:
                if config.LLM_MIN_DELAY_SECONDS > 0:
                    await asyncio.sleep(config.LLM_MIN_DELAY_SECONDS)
                completion = await client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=config.LLM_TEMPERATURE,
                    response_format={"type": "json_object"},
                )
            content = completion.choices[0].message.content or ""
            return content
        except RateLimitError as exc:
            if attempt >= config.LLM_MAX_RETRIES:
                raise
            wait_for = _extract_retry_after(exc) or delay
            await asyncio.sleep(wait_for)
            delay *= 2
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            if status_code == 413 and attempt < config.LLM_MAX_RETRIES:
                # Trim the largest user message when hitting a per-request TPM cap
                for msg in messages:
                    if msg.get("role") == "user" and len(msg.get("content", "")) > 4000:
                        msg["content"] = msg["content"][: int(len(msg["content"]) * 0.7)] + "\n[truncated for token limit]"
                wait_for = _extract_retry_after(exc) or delay
                await asyncio.sleep(wait_for)
                delay *= 2
                continue
            if status_code in {429, 500, 502, 503, 504} and attempt < config.LLM_MAX_RETRIES:
                wait_for = _extract_retry_after(exc) or delay
                await asyncio.sleep(wait_for)
                delay *= 2
                continue
            raise
    raise RuntimeError("Exceeded maximum Groq retries")


async def ask(
    system: str,
    prompt: str,
    schema: Type[T],
    allowed_urls: Optional[Set[str]] = None,
    model: Optional[str] = None,
    semaphore: Optional[asyncio.Semaphore] = None,
    title_by_url: Optional[Dict[str, str]] = None,
) -> T:
    """Call Groq in JSON mode, sanitize URLs against allowed_urls, and validate via Pydantic.

    Retries once if JSON parsing or Pydantic validation fails, feeding the error back.
    """
    chosen_model = model or config.SMART_MODEL
    sem = semaphore or get_semaphore()

    full_system = (
        f"{system.strip()}\n\n"
        f"{SHARED_GROUNDING_RULES}\n\n"
        f"JSON SCHEMA:\n{schema_json(schema)}"
    )
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": full_system},
        {"role": "user", "content": prompt},
    ]

    last_error: Optional[Exception] = None
    for parse_attempt in range(2):
        raw_reply = await _call_groq_with_backoff(messages, chosen_model, sem)
        cleaned_text = _strip_code_fences(raw_reply)
        try:
            parsed = json.loads(cleaned_text)
            sanitized = sanitize_payload(
                parsed,
                allowed_urls=allowed_urls,
                default_title_by_url=title_by_url,
            )
            return schema.model_validate(sanitized)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
            if parse_attempt == 0:
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous JSON output failed validation with this error:\n"
                            f"{exc}\n\n"
                            "Fix the JSON so it strictly matches the JSON Schema and uses ONLY "
                            "URLs from the search results. Return JSON only."
                        ),
                    }
                )
    raise RuntimeError(f"LLM failed to produce valid {schema.__name__}: {last_error}")
