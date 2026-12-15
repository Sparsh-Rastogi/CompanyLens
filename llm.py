"""Groq LLM helper: JSON mode, URL verification, Pydantic validation, per-model throttling, and live logs."""

from __future__ import annotations

import asyncio
from datetime import date
import json
import re
import time
from typing import Any, Dict, List, Optional, Set, Type, TypeVar

from groq import AsyncGroq, RateLimitError
from pydantic import BaseModel, ValidationError

import config
import progress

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
_model_semaphores: Dict[str, asyncio.Semaphore] = {}


def get_client() -> AsyncGroq:
    """Return a shared AsyncGroq client configured with GROQ_API_KEY."""
    global _client
    if not config.GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to your .env file (see .env.example)."
        )
    if _client is None:
        _client = AsyncGroq(api_key=config.GROQ_API_KEY, timeout=45.0)
    return _client


def get_semaphore(model: Optional[str] = None) -> asyncio.Semaphore:
    """Return a per-model concurrency semaphore so distinct model TPM buckets run concurrently."""
    key = model or config.SMART_MODEL
    if key not in _model_semaphores:
        _model_semaphores[key] = asyncio.Semaphore(config.MAX_CONCURRENT_LLM_CALLS)
    return _model_semaphores[key]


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
            has_sources_key = "sources" in node
            out: Dict[str, Any] = {}
            for k, v in node.items():
                if k == "sources":
                    out[k] = _filter_sources_list(v, url_lookup, default_title_by_url)
                else:
                    out[k] = _walk(v)

            if has_sources_key:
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
        return min(float(retry_after) + 0.5, 90.0)
    except (TypeError, ValueError):
        return None


async def _call_groq_with_backoff(
    messages: List[Dict[str, str]],
    model: str,
    semaphore: asyncio.Semaphore,
    label: str,
) -> str:
    client = get_client()
    delay = config.LLM_INITIAL_BACKOFF_SECONDS
    current_model = model
    tried_models: Set[str] = {model}

    def _model_max_tokens(m: str) -> int:
        # Qwen on Groq free tier enforces a 1,000 OTPM limit; reasoning models (gpt-oss) need headroom.
        return 850 if "qwen" in m.lower() else 3000

    max_tokens = _model_max_tokens(current_model)

    def _next_fallback() -> Optional[str]:
        candidates = [config.FAST_MODEL, config.EXTRACTION_MODEL, config.SMART_MODEL]
        for cand in candidates:
            if cand and cand not in tried_models:
                tried_models.add(cand)
                return cand
        return None

    for attempt in range(config.LLM_MAX_RETRIES + 1):
        try:
            active_sem = get_semaphore(current_model) if current_model != model else semaphore
            async with active_sem:
                if config.LLM_MIN_DELAY_SECONDS > 0:
                    await asyncio.sleep(config.LLM_MIN_DELAY_SECONDS)
                t0 = time.monotonic()
                progress.log("llm", f"{label} -> {current_model}")
                completion = await client.chat.completions.create(
                    model=current_model,
                    messages=messages,
                    temperature=config.LLM_TEMPERATURE,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                )
                elapsed = time.monotonic() - t0
                progress.log("llm", f"{label} <- ok ({elapsed:.1f}s)")
            return completion.choices[0].message.content or ""
        except RateLimitError as exc:
            if attempt >= config.LLM_MAX_RETRIES:
                progress.log("llm", f"{label} FAILED after {attempt} rate-limit retries: {exc}")
                raise
            err_str = str(exc).lower()
            wait_for = _extract_retry_after(exc) or delay
            if "otpm" in err_str or "output tokens per minute" in err_str:
                fallback = _next_fallback()
                if fallback:
                    progress.log(
                        "llm",
                        f"{label} hit OTPM cap on {current_model}; failing over to {fallback}",
                    )
                    current_model = fallback
                    max_tokens = _model_max_tokens(current_model)
                    await asyncio.sleep(1.0)
                    continue
                max_tokens = max(500, int(max_tokens * 0.7))
            elif wait_for > 15.0:
                fallback = _next_fallback()
                if fallback:
                    progress.log(
                        "llm",
                        f"{label} rate-limited on {current_model} (wait {wait_for:.0f}s); failing over to {fallback}",
                    )
                    current_model = fallback
                    max_tokens = _model_max_tokens(current_model)
                    await asyncio.sleep(1.0)
                    continue
            progress.log(
                "llm",
                f"{label} rate-limited (429) on {current_model}; sleeping {wait_for:.1f}s (retry {attempt + 1}/{config.LLM_MAX_RETRIES})",
            )
            await asyncio.sleep(wait_for)
            delay = min(delay * 2, 45.0)
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            if status_code == 400 and "json_validate_failed" in str(exc).lower() and attempt < config.LLM_MAX_RETRIES:
                max_tokens = max(max_tokens, 4000)
                fallback = _next_fallback()
                if fallback:
                    progress.log(
                        "llm",
                        f"{label} hit json_validate_failed on {current_model}; failing over to {fallback}",
                    )
                    current_model = fallback
                    max_tokens = _model_max_tokens(current_model)
                else:
                    progress.log("llm", f"{label} hit json_validate_failed; retrying with higher max_tokens")
                await asyncio.sleep(0.5)
                continue
            if status_code == 413 and attempt < config.LLM_MAX_RETRIES:
                for msg in messages:
                    if msg.get("role") == "user" and len(msg.get("content", "")) > 3000:
                        msg["content"] = (
                            msg["content"][: int(len(msg["content"]) * 0.65)]
                            + "\n[truncated for token limit]"
                        )
                wait_for = _extract_retry_after(exc) or delay
                progress.log(
                    "llm",
                    f"{label} payload too large (413); trimmed prompt, sleeping {wait_for:.1f}s",
                )
                await asyncio.sleep(wait_for)
                delay = min(delay * 2, 30.0)
                continue
            if status_code in {429, 500, 502, 503, 504} and attempt < config.LLM_MAX_RETRIES:
                wait_for = _extract_retry_after(exc) or delay
                progress.log(
                    "llm",
                    f"{label} HTTP {status_code} on {model}; sleeping {wait_for:.1f}s (retry {attempt + 1}/{config.LLM_MAX_RETRIES})",
                )
                await asyncio.sleep(wait_for)
                delay = min(delay * 2, 45.0)
                continue
            progress.log("llm", f"{label} error: {exc}")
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
    """Call Groq in JSON mode, sanitize URLs against allowed_urls, and validate via Pydantic."""
    chosen_model = model or config.SMART_MODEL
    # When callers pass a shared semaphore, still isolate per-model buckets when semaphore is None
    sem = semaphore or get_semaphore(chosen_model)
    label = schema.__name__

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
        raw_reply = await _call_groq_with_backoff(messages, chosen_model, sem, label)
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
                progress.log("llm", f"{label} JSON/schema validation retry: {str(exc)[:120]}")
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
