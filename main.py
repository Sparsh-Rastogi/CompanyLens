"""CompanyLens CLI entry point.

Usage:
    python main.py "Razorpay"
    python main.py               # prompts interactively
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys
import time
from typing import Any, Coroutine, TypeVar

from agents import assembler, business, financials, news, profile, resolver
import progress
import renderer

T = TypeVar("T")


async def _timed_agent(name: str, coro: Coroutine[Any, Any, T]) -> T:
    t0 = time.monotonic()
    progress.log("agent", f"{name} started")
    try:
        res = await coro
        progress.log("agent", f"{name} completed in {time.monotonic() - t0:.1f}s")
        return res
    except Exception as exc:
        progress.log("agent", f"{name} failed after {time.monotonic() - t0:.1f}s: {exc}")
        raise


async def run(company_name: str, output_root: Path | None = None) -> Path:
    """Run the full multi-agent pipeline for a company and write the static site."""
    total_t0 = time.monotonic()

    progress.log("0/3", f"Resolving company entity for {company_name!r}...")
    entity = await resolver.run(company_name)
    ticker_label = f" | Ticker: {entity.ticker}" if entity.ticker else " | Private"
    progress.log("0/3", f"Resolved -> {entity.name}{ticker_label} ({entity.description})")

    progress.log("1/3", "Running Profile, Business, News, and Financials agents in parallel...")
    results = await asyncio.gather(
        _timed_agent("Profile", profile.run(entity)),
        _timed_agent("Business", business.run(entity)),
        _timed_agent("News", news.run(entity)),
        _timed_agent("Financials", financials.run(entity)),
        return_exceptions=True,
    )

    progress.log("2/3", "Assembling report & running critic checks...")
    report = await assembler.run(entity, results)
    if report.warnings:
        progress.log("2/3", f"{len(report.warnings)} warning(s) noted by critic")

    progress.log("3/3", "Rendering static website...")
    index_path = renderer.write(report, output_root=output_root)
    progress.log("done", f"Completed in {time.monotonic() - total_t0:.1f}s -> {index_path}")
    return index_path


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CompanyLens: generate a source-grounded static company report."
    )
    parser.add_argument(
        "company",
        nargs="?",
        help="Company name to research (e.g. 'Razorpay', 'Atlassian', 'Meta').",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    company_name = (args.company or "").strip()
    if not company_name:
        company_name = input("Enter company name: ").strip()
    if not company_name:
        print("Error: company name cannot be empty.", file=sys.stderr)
        return 1

    asyncio.run(run(company_name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
