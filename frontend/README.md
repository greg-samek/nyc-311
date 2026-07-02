# frontend/

React + TypeScript + Vite UI for the NYC 311 intake experience.

## Run

```bash
npm install
npm run dev
```

The dev server runs on `http://localhost:5173` and proxies `/api` to the
FastAPI backend at `http://localhost:8000` (see `vite.config.ts`). Start the
API first (see `../api/README.md`).

## Scripts

| Command | Purpose |
|---|---|
| `npm run dev` | Vite dev server with HMR |
| `npm run build` | Type-check + production build to `dist/` |
| `npm run typecheck` | TypeScript only |

## Structure

- `src/tokens.css` — design tokens (color, type, spacing). Single source of truth.
- `src/components.css` — component styles, all driven by tokens.
- `src/components/` — Docket, DescribeField (ARIA combobox), CategoryChips, MatchedTickets, Resources, Ledger, Toast, Button, Masthead, Seal.
- `src/routes/` — Home (intake + ledger), ArticleDetail (`/articles/:ka`), TicketDetail (`/tickets/:id`), NotFound.

## Accessibility

- `DescribeField` implements the WAI-ARIA combobox pattern with `listbox`/`option` roles, `aria-expanded`, `aria-activedescendant`, and full keyboard support.
- `Docket` status changes are announced via `aria-live="polite"`.
- `Ledger` is a real `<table>` with `<caption>`, `aria-sort` on sortable headers.
- All interactive elements are native `<button>`/`<a>`/`<input>` with visible `:focus-visible` rings.
- `prefers-reduced-motion` is honored globally.