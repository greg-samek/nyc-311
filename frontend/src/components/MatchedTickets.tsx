import { Link } from "react-router-dom";
import type { SearchHit } from "../api";
import { Button } from "./Button";

interface MatchedTicketsProps {
  hits: SearchHit[];
  selectedKa: string | null;
  onRoute: (hit: SearchHit) => void;
}

export function MatchedTickets({ hits, selectedKa, onRoute }: MatchedTicketsProps) {
  if (hits.length === 0) {
    return (
      <div className="match-empty">
        <div className="match-empty-h">No match yet</div>
        <div>Add a few more details above, or pick a category to narrow the search.</div>
      </div>
    );
  }
  return (
    <div className="matches">
      {hits.map((h) => {
        const selected = h.ka_number === selectedKa;
        return (
          <article key={h.ka_number} className="ticket">
            <span className="ticket-stamp mono">{h.ka_number}</span>
            <div className="ticket-body">
              <div className="ticket-title">
                {h.ka_number ? <Link to={`/articles/${h.ka_number}`}>{h.title}</Link> : h.title}
              </div>
              <div className="ticket-meta mono">
                <span className="ticket-agency">→ {h.agency}</span>
                <span>{h.category}</span>
                <span>{h.subcategories.join(", ")}</span>
              </div>
            </div>
            <div className="ticket-actions">
              <Button variant={selected ? "solid" : "ghost"} onClick={() => onRoute(h)}>
                {selected ? "Selected" : "Route here"}
              </Button>
            </div>
          </article>
        );
      })}
    </div>
  );
}