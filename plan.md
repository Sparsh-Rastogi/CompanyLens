# Company Analyzer: Agentic AI Project Plan

> Enter a company name. A team of AI agents researches it in parallel, a critic checks the results, and a static website (plain HTML/CSS/JS) displays the final report. LLM: Groq (free tier).

---

## 1. Goals and Non-Goals

**Goals**
- Take a company name and produce a clean, shareable, static report site.
- Show a clear multi-agent pattern: fan-out (parallel agents), fan-in (assembler), critic and retry.
- Every claim has a source URL ("no source, no claim"), and every URL must come from real search results.
- Keep the stack small and free: Python for the pipeline, plain HTML/CSS/JS for the website.

**Non-Goals (for v1)**
- No user accounts, database, or login.
- No React, Node.js, or build tools.
- No live/real-time updating. Each report is a snapshot with a "generated on" date.
- No LLM-generated website layout. The layout is a fixed template.

---

## 2. Architecture

```
User input (company name)
        |
        v
  Agent 0: Entity Resolver  --> picks ONE company (name, website, ticker if any)
        |
        v   (run in parallel with asyncio, throttled by a semaphore)
 +------------+------------+------------+------------+
 | Agent I    | Agent II   | Agent III  | Agent IV   |
 | Profile    | Business   | News       | Financials |
 +------------+------------+------------+------------+
   each agent:  search (Tavily/ddgs) -> Groq extracts JSON -> validate
        |
        v
  Agent V: Assembler + Critic
     - merge into one schema
     - validate with Pydantic
     - detect conflicts (e.g. two different CEOs)
     - send a retry request to the responsible agent if needed
        |
        v
  Renderer (Python, deterministic): writes data.js into the site folder
        |
        v
  Static site (index.html + style.css + app.js) reads data.js and displays it
```

Why this shape:
- Agents I-IV do not depend on each other, so they run in parallel.
- The schema is the contract between research and display.
- The website is not an LLM agent. A fixed template is faster, cheaper, and never breaks.

### The key Groq difference: we do the searching ourselves

Groq hosts fast open models, but it does not give us a web search tool we can rely on. Its earlier built-in search systems (`groq/compound`, `groq/compound-mini`) were decommissioned in September 2026. So every agent follows a **search-then-read** pattern:

1. **Search:** our code calls a search API and gets back real pages (title, URL, text snippet).
2. **Read:** we pass those results to the Groq model and ask it to extract facts into JSON.
3. **Verify:** our code checks that every source URL in the model's answer exists in the search results we gave it. Anything else is dropped.

This is stronger than trusting the model to cite, because hallucinated URLs get rejected by code, not by hope.

---

## 3. Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Language (pipeline) | Python 3.11+ | Best ecosystem for LLM work |
| LLM | Groq API (`groq` SDK) | Free tier, very fast, no card needed |
| Web search | Tavily (free tier, needs key) with `ddgs` (DuckDuckGo, no key) as fallback | Gives us real URLs to cite |
| Stock data | `yfinance` | Free, no API key, covers prices, market cap, revenue |
| Validation | `pydantic` | Schema enforcement for free |
| Parallelism | `asyncio` | Built in, no framework needed |
| CLI | `argparse` (or just `input()`) | Zero dependencies |
| Frontend | HTML + CSS + vanilla JS | No build step, opens in any browser |
| Hosting | GitHub Pages or Netlify drop | Free static hosting |

**Python dependencies (`requirements.txt`)**
```
groq
tavily-python
ddgs
pydantic
yfinance
python-dotenv
```

**Environment variables (`.env`)**
```
GROQ_API_KEY=gsk_...
TAVILY_API_KEY=tvly-...     # optional; without it, ddgs is used
```

Get keys at console.groq.com/keys and tavily.com.

**What we deliberately skip:** LangGraph/LangChain (plain asyncio is enough), Jinja2 (JS renders from data), React, Node, databases, Docker.

### Choosing the Groq model
Groq retires models regularly (for example, Llama 3.3 70B Versatile and Qwen 3.6 27B have been deprecated), so:
- Put the model names in `config.py` only, never hardcode them elsewhere.
- Pick from the current list at console.groq.com/docs/models. Requirements: **JSON mode** and a context window of at least ~32K tokens.
- Use one stronger model for extraction-heavy agents and the critic, and optionally a smaller/faster one for Agent 0.
- Check the changelog at console.groq.com/docs/changelog before each work session if something suddenly returns errors.

---

## 4. Folder Structure

```
company-analyzer/
├── plan.md
├── README.md
├── requirements.txt
├── .env                      # GROQ_API_KEY, TAVILY_API_KEY
├── main.py                   # entry point: python main.py "Razorpay"
├── config.py                 # model names, limits, paths
├── schema.py                 # Pydantic models (the contract)
├── llm.py                    # Groq call helper: JSON mode, validation, retry, backoff
├── search.py                 # search helper: Tavily -> ddgs fallback, returns clean results
├── agents/
│   ├── resolver.py           # Agent 0
│   ├── profile.py            # Agent I
│   ├── business.py           # Agent II
│   ├── news.py               # Agent III
│   ├── financials.py         # Agent IV (yfinance + search for private cos)
│   └── assembler.py          # Agent V (merge + critic)
├── renderer.py               # writes data.js into the output folder
├── cache/                    # saved search results (avoids repeat API calls)
├── site_template/            # the fixed frontend
│   ├── index.html
│   ├── style.css
│   └── app.js
└── output/
    └── razorpay/             # one folder per company
        ├── index.html
        ├── style.css
        ├── app.js
        └── data.js           # window.COMPANY = { ... }
```

---

## 5. Data Schema (the contract)

Every fact is a `Claim`: a value plus at least one source. If an agent cannot source it, it returns `null`.

```python
# schema.py (sketch)
from pydantic import BaseModel, HttpUrl
from typing import Optional, List

class Source(BaseModel):
    url: HttpUrl
    title: str
    accessed: str                # ISO date

class Claim(BaseModel):
    value: str
    sources: List[Source]        # must have at least 1

class Entity(BaseModel):         # output of Agent 0
    name: str
    website: Optional[str]
    ticker: Optional[str]        # None for private companies
    description: str             # one line, used to confirm the right company

class Person(BaseModel):
    name: str
    role: str
    sources: List[Source]

class Profile(BaseModel):        # Agent I
    founded: Optional[Claim]
    origin_story: Optional[Claim]
    headquarters: Optional[Claim]
    ceo: Optional[Claim]
    founders: List[Person]
    leadership_team: List[Person]
    parent_company: Optional[Claim]
    employee_count: Optional[Claim]

class Product(BaseModel):
    name: str
    description: str
    sources: List[Source]

class Competitor(BaseModel):
    name: str
    how_they_differ: str         # e.g. "Paytm focuses on consumer wallet; Razorpay on payment APIs"
    sources: List[Source]

class Business(BaseModel):       # Agent II
    summary: Claim
    products: List[Product]      # e.g. Jira, Confluence for Atlassian
    industries: List[str]        # domains / sectors
    business_model: Optional[Claim]
    competitors: List[Competitor]

class NewsItem(BaseModel):       # Agent III
    date: str
    headline: str
    summary: str
    category: str                # deal | product | leadership | restructuring | legal | other
    sources: List[Source]

class Financials(BaseModel):     # Agent IV
    is_public: bool
    exchange: Optional[str]
    ticker: Optional[str]
    currency: Optional[str]
    price: Optional[float]
    market_cap: Optional[float]
    revenue_latest: Optional[Claim]
    ipo: Optional[Claim]         # date, price, exchange
    funding_rounds: List[Claim]  # for private companies
    valuation: Optional[Claim]
    price_history: List[dict]    # [{date, close}] for a simple chart
    sources: List[Source]
    as_of: str

class Report(BaseModel):         # Agent V output
    entity: Entity
    profile: Profile
    business: Business
    news: List[NewsItem]
    financials: Financials
    generated_on: str
    warnings: List[str]          # conflicts or missing data found by the critic
```

---

## 6. The Agents

All agents (except the financial numbers in Agent IV) use the same loop: **make 2-4 search queries, collect results, send trimmed results to Groq, get JSON back, verify URLs.**

### Agent 0: Entity Resolver
- **Job:** turn "Meta" or "Mercury" into one specific company.
- **Search:** one query such as `"<name> company"`.
- **Output:** `Entity` (name, website, ticker if any, one-line description).
- **Behavior:** pick the most likely candidate. In v1, print the choice and continue. In v2, ask the user to confirm if confidence is low.

### Agent I: Profile and History
- **Finds:** founding year, origin story, headquarters, CEO, founders, leadership team, parent company, employee count.
- **Queries:** `"<company> history founded"`, `"<company> CEO leadership team"`, `"<company> headquarters parent company"`.
- **Prefer:** official site, Wikipedia, reputable news.
- **Output:** `Profile`.

### Agent II: Business and Competitors
- **Finds:** what the company actually does, with named examples (Jira and Confluence for Atlassian), industries served, business model, 3-5 competitors with *how they differ*.
- **Queries:** `"<company> products"`, `"<company> business model"`, `"<company> competitors alternatives"`.
- **Key instruction:** be specific. "Razorpay builds payment gateway APIs for businesses; Paytm is mainly a consumer wallet and payments app."
- **Output:** `Business`.

### Agent III: News and Updates
- **Finds:** news from roughly the last 12 months: acquisitions, partnerships, funding, product launches, leadership changes, restructuring, legal events.
- **Queries:** `"<company> acquisition"`, `"<company> news <current year>"`, `"<company> layoffs restructuring"`. Use Tavily's news/time-filter option if available.
- **Rules:** newest first, each item dated and sourced, 5-10 items.
- **Output:** `List[NewsItem]`.

### Agent IV: Financials
- **Public company:** pull numbers from `yfinance` (price, market cap, revenue, exchange, price history). The LLM does NOT recall numbers. It only helps find IPO details via search.
- **Private company:** use search for funding rounds, investors, and valuation. Set `is_public = false`.
- **Output:** `Financials` with an `as_of` timestamp.

### Agent V: Assembler and Critic
1. Merge outputs of Agents 0-IV into a `Report`.
2. Validate with Pydantic. Reject any claim with zero sources.
3. Run consistency checks (rule-based first, LLM second):
   - CEO named in Profile vs. CEO mentioned in News
   - Founding year conflicts
   - Ticker/exchange conflicts
   - Dates in the future
4. If a conflict is found, re-run the responsible agent once with a note describing the conflict. After that, keep the best-sourced value and add a line to `warnings`.
5. Deduplicate sources.

### Renderer (not an LLM agent)
- Writes `data.js` containing `window.COMPANY = {...}`.
- Copies `site_template/` into `output/<company-slug>/`.

> **Why `data.js` and not `data.json`?** Browsers block `fetch()` on local `file://` pages. A `<script src="data.js">` works everywhere, including when you double-click `index.html`.

---

## 7. Shared Helpers

### `search.py`
```python
# search.py (sketch)
def search(query: str, max_results: int = 5) -> list[dict]:
    """
    1. Check cache/ for this query. Return it if found.
    2. Try Tavily. If no key or it fails, fall back to ddgs.
    3. Return [{ "title", "url", "snippet" }], with each snippet cut to ~500 chars.
    4. Save to cache/.
    """
```

### `llm.py`
```python
# llm.py (sketch)
async def ask(system: str, prompt: str, schema: type[BaseModel], allowed_urls: set[str]):
    """
    1. Call Groq chat completions with response_format={"type": "json_object"}.
    2. Parse JSON, validate with Pydantic.
    3. Remove any source whose URL is not in allowed_urls.
    4. Drop claims left with zero sources.
    5. On 429 (rate limit): wait with exponential backoff, then retry.
    6. On invalid JSON/schema: retry once, passing the error message back to the model.
    """
```

**Shared rules in every agent's system prompt**
- Use ONLY the search results provided. Do not use outside knowledge for facts.
- Every fact needs a source URL copied exactly from the results.
- If the results do not support a fact, return `null`.
- Return JSON only, matching the provided schema.
- Include the JSON schema in the prompt, since JSON mode guarantees valid JSON but not your structure.

---

## 8. Orchestration (`main.py`)

```python
# main.py (sketch)
sem = asyncio.Semaphore(2)       # limit concurrent Groq calls to stay under rate limits

async def run(company_name: str):
    entity = await resolver.run(company_name)

    results = await asyncio.gather(
        profile_agent.run(entity),
        business_agent.run(entity),
        news_agent.run(entity),
        financials_agent.run(entity),
        return_exceptions=True,
    )

    report = await assembler.run(entity, results)
    renderer.write(report)
    print("Done: open output/<slug>/index.html")
```

`return_exceptions=True` means one failed agent does not kill the whole run. A failed section shows "Data unavailable" on the site.

---

## 9. Groq Free Tier: Limits and How We Handle Them

Groq's free tier needs no credit card, but it is capped by requests per minute, requests per day, and tokens per minute/day. The limits are per organization and per model, and they change, so check your exact numbers on the Limits page in the Groq console.

| Problem | What we do |
|---|---|
| Requests per minute cap | `asyncio.Semaphore` + small delay between calls |
| 429 errors | Exponential backoff in `llm.py` (read the `retry-after` header if present) |
| Tokens per minute/day cap | Keep search snippets short, 3-5 results per query, avoid sending whole web pages |
| Repeated runs wasting quota | Cache search results in `cache/` and finished reports in `output/` |
| Model gets retired | Model names live only in `config.py` |

A full report should need roughly 10-15 Groq calls (1 resolver + 3-4 per agent group + critic), which fits comfortably inside the free tier for a handful of companies per day.

---

## 10. Website (HTML / CSS / JS)

**Design goals:** simple, clean, readable, mobile friendly.

**Layout (single page, sections in this order)**
1. **Header:** company name, one-line description, website link, "Generated on" date
2. **Overview cards:** HQ, founded, CEO, parent company, employees
3. **Story:** origin and history
4. **What they do:** products with examples, industries
5. **Competitors:** table (name | how they differ)
6. **Leadership:** team grid
7. **Latest news:** timeline, newest first, category badges
8. **Financials:**
   - public: price, market cap, revenue, exchange, simple price chart
   - private: funding rounds, valuation, investors
9. **Sources:** numbered list of all links
10. **Footer:** warnings (if any) and a disclaimer ("AI-generated, verify before relying on it")

**Frontend rules**
- `app.js` reads `window.COMPANY` and builds the sections with plain DOM code (template literals).
- Citations appear as small numbered links like [1], [2] that jump to the Sources list.
- Price chart: inline SVG line chart written in vanilla JS (no chart library), or add Chart.js via CDN later if desired.
- Use CSS variables for colors and add `prefers-color-scheme` for dark mode.
- Use CSS Grid and Flexbox for layout, with no CSS framework.
- Always escape text before inserting it into the DOM to avoid injected HTML from scraped content.

---

## 11. Milestones

**Milestone 1: Vertical slice** (start here)
- [ ] Project setup, `.env`, `requirements.txt`
- [ ] `config.py`, `schema.py` (`Source`, `Claim`, `Entity`, `Profile`)
- [ ] `search.py` (Tavily + ddgs fallback + cache)
- [ ] `llm.py` (Groq, JSON mode, URL verification, backoff)
- [ ] Agent 0 + Agent I
- [ ] Renderer + static template showing only the Profile section
- [ ] Run end to end for one company

**Milestone 2: All agents**
- [ ] Agent II (business, competitors)
- [ ] Agent III (news)
- [ ] Agent IV (yfinance + private company fallback)
- [ ] Run Agents I-IV in parallel with a semaphore
- [ ] Add all sections to the website

**Milestone 3: Assembler and critic**
- [ ] Source requirement enforcement
- [ ] Conflict detection and one retry loop
- [ ] `warnings` shown on the site

**Milestone 4: Polish**
- [ ] Responsive CSS and dark mode
- [ ] Price chart
- [ ] Progress logs in the terminal
- [ ] README with screenshots
- [ ] Deploy a few example reports to GitHub Pages
- [ ] Simple landing `index.html` listing all generated companies

**Test set of companies (covers the edge cases)**
- Atlassian (public, product-heavy)
- Razorpay (private, India, compare with Paytm)
- Meta (ambiguous name)
- Tata Motors (has parent company)
- A tiny startup (low data, tests graceful failure)

---

## 12. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Hallucinated facts or URLs | Search-then-read, code-level URL verification, "no source, no claim", critic step |
| Open models are weaker at following schemas | JSON mode, schema in prompt, Pydantic validation, one retry with the error |
| Groq free-tier rate limits | Semaphore, backoff, caching, short prompts |
| Groq model deprecated | Model names only in `config.py`; check the changelog |
| Search API limits (Tavily free credits) | Cache results; `ddgs` fallback |
| Wrong company picked | Agent 0 with a confirmation line (v2: user confirmation) |
| Stale data | `generated_on` / `as_of` dates shown on the site |
| One agent fails | `return_exceptions=True`, show "Data unavailable" for that section |
| Private company has no stock data | `is_public=false` path with funding/valuation |
| Conflicting info across sources | Critic flags it; site shows a warning |

---

## 13. Future Ideas (after v1)

- User confirmation step when entity resolution is uncertain
- Fetch full page text for the top 1-2 results when snippets are not enough
- Compare mode: two companies side by side
- Export report as PDF
- "Key takeaways" summary generated from the validated data
- Simple web form that triggers the pipeline (needs a small server, so keep this for later)

---

## 14. Quick Start (target workflow)

```bash
pip install -r requirements.txt
# create .env with GROQ_API_KEY (and optionally TAVILY_API_KEY)
python main.py "Razorpay"
# open output/razorpay/index.html in your browser
```