# CompanyLens

Enter a company name. A team of AI agents researches it in parallel, a critic checks the results, and a static website (plain HTML/CSS/JS) displays the final source-grounded report.

## Architecture

1. **Agent 0 (`agents/resolver.py`)**: Resolves an arbitrary company query into a single `Entity` (canonical name, website, optional ticker, description).
2. **Agents I–IV (parallel via `asyncio.gather` + semaphore)**:
   - **Agent I (`agents/profile.py`)**: Founding history, HQ, CEO, founders, leadership team, parent company, employee count.
   - **Agent II (`agents/business.py`)**: Business summary, named products, industries, business model, differentiated competitors.
   - **Agent III (`agents/news.py`)**: Recent news from the past 12 months, categorized and sorted newest-first.
   - **Agent IV (`agents/financials.py`)**: Public stock metrics and price history via `yfinance` (+ IPO search), or funding rounds and valuation for private companies.
3. **Agent V (`agents/assembler.py`)**: Merges results, enforces **"no source, no claim"** (every URL must come verbatim from real search results), runs deterministic + LLM consistency checks, retries a conflicting agent once, and records unresolved warnings.
4. **Renderer (`renderer.py`)**: Copies `site_template/` into `output/<company-slug>/`, writes `data.js` (`window.COMPANY = ...`), and updates `output/index.html`.

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env
# Add your GROQ_API_KEY (and optional TAVILY_API_KEY) to .env

python main.py "Razorpay"
```

Then open `output/razorpay/index.html` (or `output/index.html`) directly in your browser.
