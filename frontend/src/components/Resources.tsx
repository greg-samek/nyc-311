import { Link } from "react-router-dom";
import type { SearchHit } from "../api";

interface ResourcesProps {
  selected: SearchHit | null;
}

export function Resources({ selected }: ResourcesProps) {
  const items = selected
    ? [
        {
          title: `Read the ${selected.ka_number} article`,
          desc: `Open the full knowledge base entry for ${selected.title?.toLowerCase() ?? "this service"}.`,
          go: <Link to={`/articles/${selected.ka_number ?? ""}`}>view article →</Link>,
        },
        {
          title: `Call ${selected.agency} directly`,
          desc: `Speak to a caseworker about ${selected.title?.toLowerCase() ?? "your issue"}.`,
          go: <a href="tel:311">311 →</a>,
        },
        {
          title: "Track your ticket online",
          desc: "Use your ticket number to follow status and add photos.",
          go: <span className="mono">portal.311.nyc.gov →</span>,
        },
        {
          title: "Get free legal help",
          desc: "If this is a housing or consumer issue, you may qualify for Legal Aid.",
          go: <a href="https://www.legalaidnyc.org/" target="_blank" rel="noreferrer">Legal Aid Society →</a>,
        },
      ]
    : [
        { title: "Call 311", desc: "Free, 24/7, in 200+ languages. Outside NYC: 212-NEW-YORK.", go: <a href="tel:311">tel:311</a> },
        { title: "portal.311.nyc.gov", desc: "Browse all services, file and track tickets online.", go: <a href="https://portal.311.nyc.gov/" target="_blank" rel="noreferrer">open site →</a> },
        { title: "NYC ID / Access NYC", desc: "Check benefits and eligibility you may qualify for.", go: <a href="https://access.nyc.gov/" target="_blank" rel="noreferrer">access.nyc.gov →</a> },
        { title: "Emergency: 911", desc: "Use 911 for immediate danger, not 311.", go: <a href="tel:911">tel:911</a> },
      ];

  return (
    <div className="res-list">
      {items.map((r) => (
        <div key={r.title} className="res">
          <div>
            <div className="res-title">{r.title}</div>
            <div className="res-desc">{r.desc}</div>
          </div>
          <div className="res-go">{r.go}</div>
        </div>
      ))}
    </div>
  );
}