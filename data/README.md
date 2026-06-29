# data/

Data acquisition + QA harness for the NYC 311 knowledge base.

Layout:

- `crawl.py` — scrapes portal.311.nyc.gov, embeds articles into Postgres (pgvector).
- `retrievers.py` — naive cosine search and category-enhanced search over the `articles` table.
- `golden.py` — generates the golden evaluation dataset (`golden.json`).
- `evaluate.py` — runs both retrievers against the golden set with LLM-as-judge.
- `golden.json` — tracked dataset of (article → {direct_query, noisy_query}) pairs.
- `results/` — generated per-run JSON + log artifacts (gitignored).