<p align="center">
  <img src="docs/seal.svg" width="72" height="72" alt="NYC 311 seal" />
</p>

<h1 align="center">NYC 311 Service Intake</h1>

<p align="center">
  Turn a resident's plain-language complaint into the right NYC agency and a filed service ticket.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.1-009688?logo=fastapi&logoColor=white">
  <img alt="React" src="https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black">
  <img alt="Postgres + pgvector" src="https://img.shields.io/badge/Postgres-pgvector-4169E1?logo=postgresql&logoColor=white">
  <img alt="Vite" src="https://img.shields.io/badge/Vite-5-646CFF?logo=vite&logoColor=white">
</p>

---

A retrieval-augmented intake layer for NYC 311. A resident describes a problem
in their own words — a broken parapet, a seized car, a hotel-license question —
and the system embeds the query, classifies it against the 18 official 311
categories, narrows the candidate pool, cosine-ranks articles from
`portal.311.nyc.gov`, and drafts a ticket routed to the owning agency
(HPD/DOB, DSNY, DOT, DOHMH, …). The frontend renders the routing as a live
"docket" that moves from **Intake → Routed → Filed**.

> [!NOTE]
> This is a concept/research project, not an official City of New York product.
> The knowledge base is crawled from the public `portal.311.nyc.gov` site.

## Screenshots

| Intake | Routed | Filed | Knowledge base |
|:---:|:---:|:---:|:---:|
| ![Intake state](docs/screenshot-intake.png) | ![Routed state](docs/screenshot-routed.png) | ![Filed state](docs/screenshot-filed.png) | ![Ledger](docs/screenshot-ledger.png) |

| Article detail |
|:---:|
| ![Article detail](docs/screenshot-article.png) |

The docket on the left is the single source of truth: borough, category, routed
agency, article number, and status. The three panels on the right walk the
resident through **Describe → Route → Resolve**. All screenshots are from the
live React app against a 1,980-article pgvector knowledge base crawled from
`portal.311.nyc.gov`.

## How it works

```
resident describes problem
        │
        ▼
┌──────────────┐   embed (text-embedding-3-large)   ┌─────────────────┐
│  React intake │ ───────────────────────────────▶ │  pgvector index  │
│  (Vite :5173) │                                   │  articles table  │
└──────┬───────┘   classify (gpt-4o-mini, up to 2   └────────┬────────┘
       │            of 18 categories, narrow pool)          │ cosine <=> top-k
       ▼                                                    ▼
┌──────────────┐   hits + classification + agency_for()  ┌──────────────┐
│  FastAPI :8000│ ◀───────────────────────────────────── │  retrievers   │
│  /api/search  │                                         │  hybrid-rerank│
│  /api/tickets │                                         │  + naive/cat  │
└──────┬───────┘                                         └──────────────┘
       │ POST /api/tickets → persist Ticket (filed)
       ▼
   docket → FILED, ticket_number TKT-####
```

Four retrieval strategies live in `data/retrievers.py`:

- **`hybrid-reranked`** (API default) — hybrid BM25+cosine retrieves top-20,
  then `gpt-4o-mini` reranks to the top-k. One LLM call per query, spent
  reordering candidates (high signal) instead of excluding them. Best
  strategy on the eval: recall@5 0.927, MRR 0.833 (beats naive on every
  metric at equal LLM cost).
- **`hybrid`** — dense cosine + BM25 full-text fused via Reciprocal Rank
  Fusion (pure Postgres, no LLM calls). Strong on direct queries; weaker
  on noisy conversational ones where BM25's exact-term bias hurts.
- **`naive`** — embed the query, cosine `<=>` over the whole `articles` table.
- **`category-enhanced`** — `gpt-4o-mini` classifies the query into up to 2 of
  the 18 categories, the candidate pool is filtered by `category IN (...)`
  (and subcategory when one is picked), then cosine-ranks inside that pool.
  Abstains → falls back to full-table search. Worst recall (0.705): a wrong
  classification excludes the correct article unrecoverably.

Agency routing (`api/agency.py`) is a deterministic rule map from article title
→ NYC agency initials; the frontend never guesses agencies, it only renders
what the server returns.

## Project structure

```
311/
├─ api/              FastAPI service (articles, search, tickets routers)
│  ├─ routers/       articles.py, search.py, tickets.py
│  ├─ agency.py      title → agency initials rule map
│  └─ schemas.py     Pydantic shapes the frontend renders
├─ data/             Knowledge-base pipeline
│  ├─ crawl.py       scrape portal.311.nyc.gov → clean → embed → upsert
│  ├─ retrievers.py  naive + cat-enhanced + hybrid + hybrid-reranked
│  ├─ golden.py      generate the golden eval dataset
│  ├─ evaluate.py    recall@k, MRR, LLM-as-judge over both strategies
│  ├─ auto_eval.py   self-improving loop that revises the classifier prompt
│  ├─ golden.json    50 articles × {direct_query, noisy_query}
│  └─ results/       per-run JSON + log artifacts (gitignored)
├─ frontend/         React 18 + TS + Vite intake UI
│  └─ src/components/  Docket, DescribeField (ARIA combobox), Ledger, …
├─ shared/           SQLAlchemy models (Article, Ticket) + session
├─ migrations/       Alembic (articles, embeddings, tickets)
├─ docker-compose.yml  pgvector/pgvector:pg17 on :54320
├─ index.html        single-file static prototype of the intake UI
└─ pyproject.toml    uv workspace, Python 3.12
```

## Prerequisites

- **Python 3.12** managed with [`uv`](https://docs.astral.sh/uv/)
- **Node 18+** for the frontend
- **Docker** (for Postgres + pgvector)
- An **OpenAI API key** — embeddings (`text-embedding-3-large`) and the
  classifier/judge (`gpt-4o-mini`, `gpt-4o`)
- An **Ollama** endpoint — only the crawler uses it (`nemotron-3-nano`) to strip
  nav/CTA noise from article HTML. The API and frontend never call Ollama.

> [!IMPORTANT]
> Create a `.env` at the repo root before running anything — see the
> [Configuration](#configuration) section for the keys. `.env` is gitignored.

## Quickstart

```bash
# 1. Postgres + pgvector
docker compose up -d postgres

# 2. Python env (uv)
uv sync
uv run alembic upgrade head

# 3. Crawl the knowledge base (one-time; uses Ollama + OpenAI)
uv run python -m data.crawl

# 4. API  —  http://localhost:8000
uv run uvicorn api.app:app --reload --port 8000

# 5. Frontend  —  http://localhost:5173 (proxies /api → :8000)
cd frontend && npm install && npm run dev
```

Open `http://localhost:5173`, type a complaint like
*"There's a crane blocking the crosswalk in front of my building in Astoria and
no one seems to have a permit"*, and watch the docket route to HPD/DOB.

<details>
<summary>Just want to see the UI without the stack?</summary>

The repo also ships a self-contained **single-file prototype** at `index.html`
with a 50-article demo dataset baked in — no API, no DB, no keys required:

```bash
python3 -m http.server 5073
# open http://localhost:5073/index.html
```

</details>

## API reference

All routes are prefixed `/api`. Errors carry `detail` plus a `what_to_do` hint
(in the `X-What-To-Do` header for raised `HTTPException`s, and in the body for
unhandled exceptions).

| Method | Path | Purpose |
|---|---|---|
| `GET`  | `/api/health` | liveness |
| `GET`  | `/api/categories` | all `(category, [subcategories], article_count)` |
| `GET`  | `/api/articles` | list/filter by `category`, `subcategory`, `q`, `limit`, `offset` |
| `GET`  | `/api/articles/{ka}` | single article, full `help_text` |
| `GET`  | `/api/search` | `q`, `k`, `strategy=naive\|category-enhanced\|hybrid\|hybrid-reranked` (default `hybrid-reranked`) |
| `POST` | `/api/tickets` | body `TicketIn` → `TicketOut` (persists, allocates `TKT-####`) |
| `GET`  | `/api/tickets/{ticket_number}` | fetch a filed ticket |

See [`api/README.md`](api/README.md) for details.

## Retrieval evaluation

`data/evaluate.py` runs both retrievers against `golden.json` (200 articles ×
2 query types = 400 queries, stratified across the 18 top-level categories)
with `gpt-4o-mini` as the LLM-as-judge. Each entry has a terse `direct_query`
and a `noisy_query` written in a real resident's first-person complaint voice
— with wrong-but-related agency misdirection — so the noisy set actually
stress-tests the retriever. The harness is built on
[`pydantic-evals`](https://ai.pydantic.dev/evals/) (`Dataset`/`Case`, custom
`Evaluator`s for the deterministic metrics, the built-in `LLMJudge`); the
shared logic lives in `data/eval_core.py` so `data/auto_eval.py` calls it
in-process. It parallelises across cases (`--workers`, default 8) and preloads
article `help_text` in a single batched query so the judge never hits the DB
per hit. Each strategy runs over all 400 cases (the strategy is the identity
of the report, not inferred from classifier output), so category-enhanced
abstentions stay in the `category_enhanced` bucket.

```bash
uv run python -m data.evaluate --k 5
# → data/results/run-<timestamp>.{json,log}  (+ pydantic-evals report tables)
# use --strategies naive,hybrid,hybrid-reranked to run a subset (cost control)
```

Latest run (k=5, 400 queries, judge = `gpt-4o-mini`, 0–1 scale):

| Strategy | recall@5 | MRR | top-cat correct | judge correct | judge avg (0–1) |
|---|---:|---:|---:|---:|---:|
| `naive`               | 0.905 | 0.781 | 0.885 | 0.860 | 0.858 |
| `category-enhanced`   | 0.705 | 0.623 | 0.745 | 0.682 | 0.682 |
| `hybrid`              | 0.855 | 0.731 | 0.818 | 0.825 | 0.828 |
| **`hybrid-reranked`** | **0.927** | **0.833** | **0.907** | **0.882** | **0.881** |

> [!NOTE]
> `hybrid_reranked` beats naive on every metric at the same per-query LLM
> cost (one `gpt-4o-mini` call) — the LLM reranks 20 candidates instead of
> classifying the query (which, when wrong, excludes the answer).

> [!TIP]
> `data/auto_eval.py` is a self-improving loop: it runs the eval, extracts
> classifier failures (wrong-category vs. correct-category-but-miss), asks
> `gpt-4o` to revise the classifier prompt, validates on a capped failure
> subset (`--max-subset`, default 60), then gates on a full eval. The winning
> prompt is persisted to `data/classifier_prompt.json` so the improvement is
> durable. Run with `--workers` to parallelise both the eval and subset eval.

```bash
uv run python -m data.auto_eval --max-iters 5 --workers 8
```

## Configuration

Environment variables (load from `.env`):

| Var | Used by | Purpose |
|---|---|---|
| `DATABASE_URL` | api, data, shared | `postgresql://nyc311:nyc311@localhost:54320/nyc311` |
| `POSTGRES_DB` / `POSTGRES_USER` / `POSTGRES_PASSWORD` | docker-compose | bootstraps the pgvector container |
| `OPENAI_API_KEY` | api, data | embeddings + classifier + judge |
| `OPENAI_EMBED_MODEL` | data | default `text-embedding-3-large` (3072-dim) |
| `OLLAMA_BASE_URL` / `OLLAMA_API_KEY` | crawl.py | Ollama Cloud endpoint for HTML cleanup |
| `OLLAMA_EXTRACT_MODEL` | crawl.py | default `nemotron-3-nano:30b` |

## Commands

| Command | What it does |
|---|---|
| `docker compose up -d postgres` | start pgvector on :54320 |
| `uv run alembic upgrade head` | apply migrations |
| `uv run python -m data.crawl` | crawl + embed articles into Postgres |
| `uv run python -m data.evaluate --k 5` | run the retrieval eval harness |
| `uv run python -m data.auto_eval` | self-improve the classifier prompt |
| `uv run python -m data.golden --n 200 --force` | regenerate the golden dataset |
| `uv run uvicorn api.app:app --reload --port 8000` | start the API |
| `npm run dev` (in `frontend/`) | Vite dev server on :5173 |
| `npm run build` (in `frontend/`) | type-check + production build to `dist/` |

## Notes

- The frontend is intentionally dumb: it only displays what the API returns.
  Agency inference, category lists, and ticket allocation all live server-side.
- Accessibility is a first-class concern — `DescribeField` implements the
  WAI-ARIA combobox pattern, `Docket` status changes announce via
  `aria-live="polite"`, `Ledger` is a real `<table>` with `aria-sort`, and
  `prefers-reduced-motion` is honored globally.
- The crawler is polite: a `Mozilla/5.0 (compatible; nyc311-crawler/0.1)` UA,
  0.5s request delay, 8 HTTP / 4 LLM workers, and a thread-safe progress line
  that adapts to TTY vs. file logging.