# api/

FastAPI service backing the NYC 311 intake UI.

## Run

From the project root, with the virtualenv active and `.env` loaded:

```bash
uvicorn api.app:app --reload --port 8000
```

The API serves under `/api`. The Vite dev server (in `../frontend`) proxies
`/api` here, so the frontend talks to it without CORS in dev.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| `GET`  | `/api/health` | liveness |
| `GET`  | `/api/categories` | all `(category, [subcategories], article_count)` |
| `GET`  | `/api/articles?category=&subcategory=&q=&limit=&offset=` | list/filter |
| `GET`  | `/api/articles/{ka}` | single article, full `help_text` |
| `GET`  | `/api/search?q=&k=&strategy=naive\|category-enhanced\|hybrid\|hybrid-reranked` | wraps `data.retrievers` (default `hybrid-reranked`) |
| `POST` | `/api/tickets` | body `TicketIn` → `TicketOut` (persists) |
| `GET`  | `/api/tickets/{ticket_number}` | fetch a filed ticket |

Errors carry `detail` and a `what_to_do` hint (via the `X-What-To-Do` header
on raised HTTPException; the global handler adds a `what_to_do` field for
unhandled exceptions).

## Dependencies

- `nyc311-shared` (editable, `../shared`) — SQLAlchemy models + session.
- `data.retrievers` — naive, category-enhanced, hybrid (BM25+cosine), and hybrid-reranked (hybrid + LLM rerank) search over pgvector.
- `OPENAI_API_KEY` in `.env` — embeddings + classifier/reranker for the search strategies.
- Postgres on `DATABASE_URL` (see `docker-compose.yml`).