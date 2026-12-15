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

import config
from agents import assembler, business, financials, news, profile, resolver
import renderer


async def run(company_name: str, output_root: Path | None = None) -> Path:
    """Run the full multi-agent pipeline for a company and write the static site."""
    sem = asyncio.Semaphore(config.MAX_CONCURRENT_LLM_CALLS)

    print(f"[0/3] Resolving company entity for: {company_name!r}...")
    entity = await resolver.run(company_name, semaphore=sem)
    ticker_label = f" | Ticker: {entity.ticker}" if entity.ticker else " | Private"
    print(f"      -> {entity.name}{ticker_label}")
    print(f"      -> {entity.description}")

    print("[1/3] Running Profile, Business, News, and Financials agents in parallel...")
    results = await asyncio.gather(
        profile.run(entity, semaphore=sem),
        business.run(entity, semaphore=sem),
        news.run(entity, semaphore=sem),
        financials.run(entity, semaphore=sem),
        return_exceptions=True,
    )

    agent_labels = ("Profile", "Business", "News", "Financials")
    for label, res in zip(agent_labels, results):
        if isinstance(res, Exception):
            print(f"      [warn] {label} agent failed: {res}")
        else:
            print(f"      [ok]   {label} agent completed")

    print("[2/3] Assembling report & running critic checks...")
    report = await assembler.run(entity, results, semaphore=sem)
    if report.warnings:
        print(f"      -> {len(report.warnings)} warning(s) noted by critic")

    print("[3/3] Rendering static website...")
    index_path = renderer.write(report, output_root=output_root)
    print(f"Done: open {index_path}")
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
