import { useEffect, useId, useRef, useState } from "react";
import type { SearchHit } from "../api";

interface DescribeFieldProps {
  value: string;
  onChange: (v: string) => void;
  onQuery: (q: string) => void;
  hits: SearchHit[];
  loading: boolean;
  onPick: (hit: SearchHit) => void;
  hint: string;
}

export function DescribeField({
  value,
  onChange,
  onQuery,
  hits,
  loading,
  onPick,
  hint,
}: DescribeFieldProps) {
  const listId = useId();
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const blurTimer = useRef<number | null>(null);

  useEffect(() => {
    const q = value.trim();
    if (q.length >= 2) {
      onQuery(q);
      setOpen(true);
    } else {
      setOpen(false);
    }
    setActive(-1);
  }, [value, onQuery]);

  const close = () => {
    setOpen(false);
    setActive(-1);
  };

  const handleBlur = () => {
    // Delay so a click on an option fires before we close.
    blurTimer.current = window.setTimeout(close, 120);
  };
  const handleFocus = () => {
    if (blurTimer.current) window.clearTimeout(blurTimer.current);
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (!open || hits.length === 0) {
      if (e.key === "Escape") close();
      return;
    }
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setActive((i) => (i + 1) % hits.length);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActive((i) => (i - 1 + hits.length) % hits.length);
    } else if (e.key === "Enter") {
      e.preventDefault();
      const idx = active >= 0 ? active : 0;
      const h = hits[idx];
      if (h) {
        onPick(h);
        close();
      }
    } else if (e.key === "Escape") {
      e.preventDefault();
      close();
    }
  };

  const activeId = hits[active] ? `${listId}-opt-${active}` : undefined;

  return (
    <div className="field">
      <label htmlFor={`${listId}-input`} className="field-label">
        What's happening, and where?
      </label>
      <textarea
        id={`${listId}-input`}
        className="field-input"
        value={value}
        placeholder="e.g. There's a crane blocking the crosswalk in front of my building in Astoria and no one seems to have a permit."
        role="combobox"
        aria-autocomplete="list"
        aria-expanded={open && hits.length > 0}
        aria-controls={listId}
        aria-activedescendant={activeId}
        aria-haspopup="listbox"
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={onKeyDown}
        onBlur={handleBlur}
        onFocus={handleFocus}
      />
      {open && (hits.length > 0 || loading) && (
        <ul id={listId} className="ac" role="listbox" aria-label="Suggested articles">
          {loading && <li className="ac-empty">Searching the knowledge base…</li>}
          {!loading &&
            hits.map((h, i) => (
              <li
                key={h.ka_number ?? i}
                id={`${listId}-opt-${i}`}
                role="option"
                aria-selected={i === active}
                className={`ac-item${i === active ? " active" : ""}`}
                onMouseDown={(e) => {
                  e.preventDefault();
                  onPick(h);
                  close();
                }}
                onMouseEnter={() => setActive(i)}
              >
                <div className="ac-item-title">{h.title}</div>
                <div className="ac-item-meta mono">
                  {h.ka_number} · {h.category} → {h.agency}
                </div>
              </li>
            ))}
        </ul>
      )}
      <div className="field-hint">{hint}</div>
    </div>
  );
}