import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import type { Article, Category } from "../api";

type SortKey = "ka_number" | "title" | "category";
type SortDir = "ascending" | "descending";

interface LedgerProps {
  articles: Article[];
  categories: Category[];
  selectedKa: string | null;
  onSelect: (a: Article) => void;
}

export function Ledger({ articles, categories, selectedKa, onSelect }: LedgerProps) {
  const [sortKey, setSortKey] = useState<SortKey>("title");
  const [sortDir, setSortDir] = useState<SortDir>("ascending");

  const sorted = useMemo(() => {
    const dir = sortDir === "ascending" ? 1 : -1;
    return [...articles].sort((a, b) => {
      const av = (a[sortKey] ?? "").toString();
      const bv = (b[sortKey] ?? "").toString();
      return av.localeCompare(bv) * dir;
    });
  }, [articles, sortKey, sortDir]);

  const onSort = (key: SortKey) => {
    if (key === sortKey) {
      setSortDir((d) => (d === "ascending" ? "descending" : "ascending"));
    } else {
      setSortKey(key);
      setSortDir("ascending");
    }
  };

  const th = (key: SortKey, label: string) => {
    const isSorted = sortKey === key;
    return (
      <th scope="col" aria-sort={isSorted ? sortDir : "none"}>
        <button type="button" className="sort-btn" onClick={() => onSort(key)} aria-label={`Sort by ${label}`}>
          {label}
          <span aria-hidden="true">{isSorted ? (sortDir === "ascending" ? " ▲" : " ▼") : ""}</span>
        </button>
      </th>
    );
  };

  return (
    <section className="ledger-wrap">
      <div className="ledger-head">
        <h3>Knowledge base</h3>
        <span className="ledger-cnt mono">
          {articles.length} of {categories.reduce((n, c) => n + c.article_count, 0)} articles
        </span>
      </div>
      <table className="ledger">
        <caption className="sr-only">
          NYC 311 knowledge base articles. Click a row to route the docket to that article.
        </caption>
        <thead>
          <tr>
            {th("ka_number", "Article")}
            {th("title", "Title")}
            {th("category", "Category")}
            <th scope="col">Subcategory</th>
          </tr>
        </thead>
        <tbody>
          {sorted.length === 0 && (
            <tr>
              <td colSpan={4} className="ledger-empty">
                No articles match these filters.
              </td>
            </tr>
          )}
          {sorted.map((a) => (
            <tr
              key={a.ka_number}
              className={a.ka_number === selectedKa ? "active" : ""}
              onClick={() => onSelect(a)}
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  onSelect(a);
                }
              }}
            >
              <td className="ka mono">{a.ka_number}</td>
              <td className="ti">
                {a.ka_number ? <Link to={`/articles/${a.ka_number}`} onClick={(e) => e.stopPropagation()}>{a.title}</Link> : a.title}
              </td>
              <td className="cat mono">{a.category}</td>
              <td className="sub mono">{a.subcategories.join(", ")}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}