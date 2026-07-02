import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import type { Article, Category, SearchHit, Ticket, ApiError } from "../api";
import { api } from "../api";
import { Masthead } from "../components/Masthead";
import { Docket } from "../components/Docket";
import type { Stage } from "../components/Docket";
import { DescribeField } from "../components/DescribeField";
import { CategoryChips } from "../components/CategoryChips";
import { MatchedTickets } from "../components/MatchedTickets";
import { Resources } from "../components/Resources";
import { Ledger } from "../components/Ledger";
import { Button } from "../components/Button";
import { ToastRegion, useToast } from "../components/Toast";

const BORO_WORDS = [
  "manhattan", "bronx", "brooklyn", "queens", "staten island",
  "astoria", "harlem", "village", "williamsburg", "greenpoint",
  "bedford", "inwood", "washington heights", "long island city",
  "sunset park", "crown heights", "flatbush", "jackson heights",
];

function inferBorough(text: string): string {
  const lc = text.toLowerCase();
  for (const w of BORO_WORDS) if (lc.includes(w)) return w.replace(/\b\w/g, (c) => c.toUpperCase());
  return "";
}

export function Home() {
  const [categories, setCategories] = useState<Category[]>([]);
  const [allArticles, setAllArticles] = useState<Article[]>([]);
  const [desc, setDesc] = useState("");
  const [cat, setCat] = useState("");
  const [sub, setSub] = useState("");
  const [searchHits, setSearchHits] = useState<SearchHit[]>([]);
  const [searching, setSearching] = useState(false);
  const [selectedKa, setSelectedKa] = useState<string | null>(null);
  const [filed, setFiled] = useState(false);
  const [filedTicket, setFiledTicket] = useState<Ticket | null>(null);
  const [filterQ, setFilterQ] = useState("");
  const [filterCat, setFilterCat] = useState("");
  const [filterSub, setFilterSub] = useState("");

  const { show, toasts } = useToast();
  const searchTimer = useRef<number | null>(null);

  useEffect(() => {
    api.categories().then(setCategories).catch((e: ApiError) => show(e.detail, true));
    api.articles({ limit: 500 }).then(setAllArticles).catch((e: ApiError) => show(e.detail, true));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Debounced search.
  const runSearch = useCallback(
    (q: string) => {
      if (searchTimer.current) window.clearTimeout(searchTimer.current);
      if (q.trim().length < 2) {
        setSearchHits([]);
        setSearching(false);
        return;
      }
      setSearching(true);
      searchTimer.current = window.setTimeout(() => {
        api
          .search(q, 6, "category-enhanced")
          .then((r) => setSearchHits(r.hits))
          .catch((e: ApiError) => show(e.detail, true))
          .finally(() => setSearching(false));
      }, 180);
    },
    [show],
  );

  const onQuery = useCallback((q: string) => runSearch(q), [runSearch]);

  const onPickHit = (h: SearchHit) => {
    setSelectedKa(h.ka_number);
    if (h.category) setCat(h.category);
    setDesc((d) => (d.trim() ? d : h.title ?? d));
    show(`Routed to ${h.agency}`);
  };

  const onRouteHit = (h: SearchHit) => onPickHit(h);

  const onChip = (c: string) => {
    setCat(c);
    setSub("");
  };

  const onLedgerSelect = (a: Article) => {
    setSelectedKa(a.ka_number);
    if (a.category) setCat(a.category);
    show(`Selected ${a.ka_number}`);
  };

  // Filter the matched-tickets panel: union of search hits and category-filtered articles.
  const matchedHits = useMemo<SearchHit[]>(() => {
    const byKa = new Map<string, SearchHit>();
    searchHits.forEach((h) => h.ka_number && byKa.set(h.ka_number, h));
    if (cat) {
      allArticles
        .filter((a) => a.category === cat && (!sub || a.subcategories.includes(sub)))
        .slice(0, 12)
        .forEach((a) => {
          if (a.ka_number && !byKa.has(a.ka_number)) {
            byKa.set(a.ka_number, {
              ka_number: a.ka_number,
              title: a.title,
              category: a.category,
              subcategories: a.subcategories,
              agency: a.agency,
              distance: 0,
              rank: 0,
            });
          }
        });
    }
    let list = [...byKa.values()];
    if (cat) list.sort((a, b) => (a.ka_number === selectedKa ? -1 : b.ka_number === selectedKa ? 1 : 0));
    return list.slice(0, 6);
  }, [searchHits, cat, sub, allArticles, selectedKa]);

  const selected = useMemo(
    () => matchedHits.find((h) => h.ka_number === selectedKa) ?? null,
    [matchedHits, selectedKa],
  );

  const borough = useMemo(() => inferBorough(desc), [desc]);
  const agency = selected?.agency ?? "";
  const stage: Stage = filed ? "filed" : selected ? "routed" : "intake";
  const canFile = Boolean(cat || selectedKa);

  const onFile = () => {
    if (!canFile) return;
    api
      .createTicket({
        ka_number: selectedKa,
        query: desc || undefined,
        category: cat || undefined,
        borough: borough || undefined,
      })
      .then((t) => {
        setFiled(true);
        setFiledTicket(t);
        show(`Ticket ${t.ticket_number} filed.`);
      })
      .catch((e: ApiError) => show(e.what_to_do ?? e.detail, true));
  };

  const onClear = () => {
    setDesc("");
    setCat("");
    setSub("");
    setSearchHits([]);
    setSelectedKa(null);
    setFiled(false);
    setFiledTicket(null);
    show("Draft cleared.");
  };

  // Ledger filters.
  const filteredArticles = useMemo(() => {
    let pool = allArticles;
    if (filterCat || cat) {
      const c = filterCat || cat;
      pool = pool.filter((a) => a.category === c);
    }
    if (filterSub || sub) {
      const s = filterSub || sub;
      pool = pool.filter((a) => a.subcategories.includes(s));
    }
    if (filterQ) {
      const q = filterQ.toLowerCase();
      pool = pool.filter((a) => `${a.title} ${a.ka_number} ${a.category}`.toLowerCase().includes(q));
    }
    return pool;
  }, [allArticles, filterCat, filterSub, filterQ, cat, sub]);

  const subsForCat = useMemo(
    () => categories.find((c) => c.category === (filterCat || cat))?.subcategories ?? [],
    [categories, filterCat, cat],
  );

  return (
    <>
      <Masthead />

      {/* Hero / thesis */}
      <section className="hero">
        <div className="eyebrow">
          <span className="dot" aria-hidden="true" />
          Service ticket intake · knowledge base of {allArticles.length} articles
        </div>
        <h2 className="hero-h2">
          Tell us what's wrong on your <em>block.</em>
        </h2>
        <p className="lede">
          Describe a problem in your building, on your street, or with a city service. We route it to the
          right NYC agency and draft the 311 ticket for you — no guesswork about which department owns what.
        </p>
        <div className="hero-start">
          <Button
            onClick={() => {
              document.getElementById("desc-input")?.scrollIntoView({ behavior: "smooth", block: "center" });
              (document.getElementById("desc-input") as HTMLTextAreaElement | null)?.focus();
            }}
          >
            Start a ticket
          </Button>
        </div>
      </section>

      {/* Intake grid */}
      <section className="intake" id="intake">
        <Docket
          borough={borough}
          category={cat}
          agency={agency}
          kaNumber={selectedKa ?? ""}
          ticketNumber={filedTicket?.ticket_number ?? ""}
          stage={stage}
          filed={filed}
          filedAt={filedTicket ? new Date(filedTicket.created_at).toLocaleString("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : ""}
          canFile={canFile && !filed}
          onFile={onFile}
          onClear={onClear}
        />

        <div className="work">
          <div className="panel">
            <div className="panel-head">
              <h3>Describe the problem</h3>
              <span className="step mono">Step 01 · intake</span>
            </div>
            <DescribeField
              value={desc}
              onChange={setDesc}
              onQuery={onQuery}
              hits={searchHits}
              loading={searching}
              onPick={onPickHit}
              hint={
                desc.trim().length
                  ? `reading ${desc.trim().length} chars`
                  : "Try naming a place, a building type, or a city agency you've heard of."
              }
            />
            <CategoryChips categories={categories} active={cat} onSelect={onChip} />
          </div>

          <div className="panel">
            <div className="panel-head">
              <h3>Matched services</h3>
              <span className="step mono">Step 02 · routing</span>
            </div>
            <MatchedTickets hits={matchedHits} selectedKa={selectedKa} onRoute={onRouteHit} />
          </div>

          <div className="panel">
            <div className="panel-head">
              <h3>Resources & next steps</h3>
              <span className="step mono">Step 03 · resolve</span>
            </div>
            <Resources selected={selected} />
            {filed && filedTicket && (
              <div className="filed-confirmation">
                <p>
                  Filed as <Link to={`/tickets/${filedTicket.ticket_number}`} className="mono">{filedTicket.ticket_number}</Link>.
                  Routed to <b>{filedTicket.agency ?? "311 General"}</b>.
                </p>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Ledger */}
      <section className="ledger-section">
        <div className="ledger-filters">
          <select
            aria-label="Filter category"
            value={filterCat}
            onChange={(e) => {
              setFilterCat(e.target.value);
              setFilterSub("");
            }}
          >
            <option value="">All categories</option>
            {categories.map((c) => (
              <option key={c.category} value={c.category}>{c.category}</option>
            ))}
          </select>
          <select
            aria-label="Filter subcategory"
            value={filterSub}
            onChange={(e) => setFilterSub(e.target.value)}
          >
            <option value="">All subcategories</option>
            {subsForCat.map((s) => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
          <input
            type="search"
            aria-label="Search knowledge base"
            placeholder="Search titles and article numbers…"
            value={filterQ}
            onChange={(e) => setFilterQ(e.target.value)}
          />
        </div>
        <Ledger
          articles={filteredArticles}
          categories={categories}
          selectedKa={selectedKa}
          onSelect={onLedgerSelect}
        />
      </section>

      <footer className="foot">
        <div>
          City of New York · <b>NYC Service Intake</b> · a concept interface
        </div>
        <div>Knowledge base: portal.311.nyc.gov · KA-#### = Knowledge Article</div>
      </footer>

      <ToastRegion toasts={toasts} />
    </>
  );
}