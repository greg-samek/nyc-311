import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import type { Article, ApiError } from "../api";
import { api } from "../api";
import { Masthead } from "../components/Masthead";
import { Button } from "../components/Button";

function paragraphs(text: string): string[] {
  return text
    .split(/\n{2,}/)
    .map((p) => p.trim())
    .filter(Boolean);
}

export function ArticleDetail() {
  const { ka } = useParams<{ ka: string }>();
  const [article, setArticle] = useState<Article | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<ApiError | null>(null);

  useEffect(() => {
    if (!ka) return;
    setLoading(true);
    setErr(null);
    api
      .article(ka)
      .then((a) => setArticle(a))
      .catch((e: ApiError) => setErr(e))
      .finally(() => setLoading(false));
  }, [ka]);

  return (
    <>
      <Masthead />
      <section className="detail">
        <Link to="/" className="back-link">← Back to intake</Link>
        {loading && <p className="detail-loading">Loading article…</p>}
        {err && (
          <div className="detail-error">
            <h2>{err.detail}</h2>
            {err.what_to_do && <p>{err.what_to_do}</p>}
            <Link to="/"><Button variant="ghost">Browse the knowledge base</Button></Link>
          </div>
        )}
        {article && (
          <article className="article">
            <div className="article-stamp mono">{article.ka_number}</div>
            <h2 className="article-title">{article.title}</h2>
            <dl className="article-meta mono">
              <div><dt>Agency</dt><dd>{article.agency}</dd></div>
              <div><dt>Category</dt><dd>{article.category}</dd></div>
              <div><dt>Subcategories</dt><dd>{article.subcategories.join(", ")}</dd></div>
            </dl>
            {article.parent_ka && (
              <Link
                className="article-parent-link"
                to={`/articles/${article.parent_ka}`}
              >
                ↑ Part of {article.parent_title || article.parent_ka}
              </Link>
            )}
            {article.help_text && (
              <div className="article-help">
                <h3 className="article-help-h">What you need to know</h3>
                <div className="article-help-body">
                  {paragraphs(article.help_text).map((p, i) => (
                    <p key={i}>{p}</p>
                  ))}
                </div>
              </div>
            )}
            {article.children.length > 0 && (
              <div className="article-children">
                <h3 className="article-children-h">In this article</h3>
                <ul className="article-children-list">
                  {article.children.map((child) => (
                    <li key={child.ka_number}>
                      <Link to={`/articles/${child.ka_number}`}>{child.title || child.ka_number}</Link>
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {article.url && (
              <a className="article-source" href={article.url} target="_blank" rel="noreferrer">
                Read on portal.311.nyc.gov →
              </a>
            )}
          </article>
        )}
      </section>
    </>
  );
}