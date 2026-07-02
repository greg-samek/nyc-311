import type { Category } from "../api";

interface CategoryChipsProps {
  categories: Category[];
  active: string;
  onSelect: (cat: string) => void;
}

export function CategoryChips({ categories, active, onSelect }: CategoryChipsProps) {
  return (
    <div className="chips" role="group" aria-label="Filter by category">
      {categories.map((c) => {
        const pressed = c.category === active;
        return (
          <button
            key={c.category}
            type="button"
            className={`chip${pressed ? " active" : ""}`}
            aria-pressed={pressed}
            onClick={() => onSelect(pressed ? "" : c.category)}
          >
            <span>{c.category}</span>
            <span className="chip-count">{c.article_count}</span>
          </button>
        );
      })}
    </div>
  );
}