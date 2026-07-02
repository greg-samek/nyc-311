import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import type { Ticket, ApiError } from "../api";
import { api } from "../api";
import { Masthead } from "../components/Masthead";
import { Button } from "../components/Button";

export function TicketDetail() {
  const { ticketNumber } = useParams<{ ticketNumber: string }>();
  const [ticket, setTicket] = useState<Ticket | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<ApiError | null>(null);

  useEffect(() => {
    if (!ticketNumber) return;
    setLoading(true);
    setErr(null);
    api
      .ticket(ticketNumber)
      .then(setTicket)
      .catch((e: ApiError) => setErr(e))
      .finally(() => setLoading(false));
  }, [ticketNumber]);

  return (
    <>
      <Masthead />
      <section className="detail">
        <Link to="/" className="back-link">← Back to intake</Link>
        {loading && <p className="detail-loading">Loading ticket…</p>}
        {err && (
          <div className="detail-error">
            <h2>{err.detail}</h2>
            {err.what_to_do && <p>{err.what_to_do}</p>}
            <Link to="/"><Button variant="ghost">File a new ticket</Button></Link>
          </div>
        )}
        {ticket && (
          <article className="ticket-detail">
            <div className="article-stamp mono">{ticket.ticket_number}</div>
            <h2 className="article-title">Service Ticket {ticket.ticket_number}</h2>
            <p className="ticket-status-line">
              Status: <span className={`status-pill status-${ticket.status}`}>{ticket.status.replace("_", " ")}</span>
            </p>
            <dl className="article-meta mono">
              <div><dt>Agency</dt><dd>{ticket.agency ?? "311 General"}</dd></div>
              <div><dt>Category</dt><dd>{ticket.category ?? "—"}</dd></div>
              <div><dt>Borough</dt><dd>{ticket.borough ?? "—"}</dd></div>
              <div><dt>Article</dt><dd>{ticket.ka_number ? <Link to={`/articles/${ticket.ka_number}`}>{ticket.ka_number}</Link> : "—"}</dd></div>
              <div><dt>Filed</dt><dd>{new Date(ticket.created_at).toLocaleString("en-US")}</dd></div>
              <div><dt>Updated</dt><dd>{new Date(ticket.updated_at).toLocaleString("en-US")}</dd></div>
            </dl>
            {ticket.query && (
              <div className="article-help">
                <h3 className="article-help-h">What you reported</h3>
                <p className="article-help-body">{ticket.query}</p>
              </div>
            )}
            <p className="article-source">Keep this ticket number to check status later.</p>
          </article>
        )}
      </section>
    </>
  );
}