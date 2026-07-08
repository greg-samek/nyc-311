# data/

Data acquisition + QA harness for the NYC 311 knowledge base.

Layout:

- `crawl.py` — scrapes portal.311.nyc.gov, embeds articles into Postgres (pgvector).
- `retrievers.py` — naive cosine search and category-enhanced search over the `articles` table.
- `golden.py` — generates the golden evaluation dataset (`golden.json`).
- `evaluate.py` — CLI that runs both retrievers against the golden set with LLM-as-judge (thin wrapper around `eval_core.py`).
- `eval_core.py` — shared eval core (pydantic-evals `Dataset`/`Case`, custom `Evaluator`s, built-in `LLMJudge`, summary + log rendering); called in-process by both `evaluate.py` and `auto_eval.py`.
- `golden.json` — tracked dataset of (article → {direct_query, noisy_query}) pairs.
- `results/` — generated per-run JSON + log artifacts (gitignored).

## Golden query generation

`golden.py` stratified-samples `--n` articles across the 18 top-level
categories, then asks `gpt-4o-mini` to mint two queries per article:

- `direct_query` — terse, on-terminology, names the agency where appropriate,
  clearly retrieves the article.
- `noisy_query` — same underlying need, but written in the first-person
  complaint voice of a real NYC resident. Includes a concrete scenario detail
  (building type, neighborhood, family situation), uses real NYC agency
  abbreviations (HPD, DOF, DOT, DEP, DSNY, DCWP), and introduces plausible
  misdirection by naming a wrong-but-related agency or using slightly wrong
  terminology. Avoids clean-paraphrase patterns ("How do I report X in NYC?")
  so the noisy set actually stress-tests the retriever the way real user input
  does.

Reproducible via `--seed` (default 42); use `--force` to overwrite an existing
`golden.json`.