import { describe, expect, it, vi } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { Ledger } from "../src/components/Ledger";
import type { Article, Category } from "../src/api";

const articles: Article[] = [
  {
    ka_number: "KA-200",
    title: "Heat Complaint",
    category: "Housing",
    subcategories: ["Heat/Hot Water"],
    agency: "HPD",
    help_text: null,
    parent_ka: null,
    parent_title: null,
    children: [],
    url: null,
  },
  {
    ka_number: "KA-100",
    title: "Noise Complaint",
    category: "Noise",
    subcategories: ["Loud Music", "Construction"],
    agency: "NYPD",
    help_text: null,
    parent_ka: null,
    parent_title: null,
    children: [],
    url: null,
  },
];

const categories: Category[] = [
  { category: "Housing", subcategories: ["Heat/Hot Water"], article_count: 40 },
  { category: "Noise", subcategories: ["Loud Music", "Construction"], article_count: 12 },
];

function renderLedger(overrides: Partial<React.ComponentProps<typeof Ledger>> = {}) {
  return render(
    <MemoryRouter>
      <Ledger
        articles={articles}
        categories={categories}
        selectedKa={null}
        onSelect={vi.fn()}
        {...overrides}
      />
    </MemoryRouter>,
  );
}

function bodyRows() {
  return screen.getAllByRole("row").slice(1); // drop header row
}

describe("Ledger", () => {
  it("shows the article count against the total across categories", () => {
    renderLedger();
    expect(screen.getByText("2 of 52 articles")).toBeInTheDocument();
  });

  it("sorts by title ascending by default", () => {
    renderLedger();
    const rows = bodyRows();
    expect(within(rows[0]).getByText("Heat Complaint")).toBeInTheDocument();
    expect(within(rows[1]).getByText("Noise Complaint")).toBeInTheDocument();
  });

  it("toggles sort direction when the same header is clicked twice", async () => {
    const user = userEvent.setup();
    renderLedger();
    const titleHeader = screen.getByRole("button", { name: "Sort by Title" });

    await user.click(titleHeader); // descending
    expect(within(bodyRows()[0]).getByText("Noise Complaint")).toBeInTheDocument();

    await user.click(titleHeader); // back to ascending
    expect(within(bodyRows()[0]).getByText("Heat Complaint")).toBeInTheDocument();
  });

  it("switches sort column and resets to ascending", async () => {
    const user = userEvent.setup();
    renderLedger();
    await user.click(screen.getByRole("button", { name: "Sort by Article" }));
    const rows = bodyRows();
    expect(within(rows[0]).getByText("KA-100")).toBeInTheDocument();
    expect(within(rows[1]).getByText("KA-200")).toBeInTheDocument();
  });

  it("shows an empty-state row when there are no articles", () => {
    renderLedger({ articles: [] });
    expect(screen.getByText("No articles match these filters.")).toBeInTheDocument();
  });

  it("marks the row for the selected KA as active", () => {
    renderLedger({ selectedKa: "KA-100" });
    const row = screen.getByText("Noise Complaint").closest("tr");
    expect(row).toHaveClass("active");
  });

  it("calls onSelect when a row is clicked", async () => {
    const user = userEvent.setup();
    const onSelect = vi.fn();
    renderLedger({ onSelect });
    await user.click(bodyRows()[0]);
    expect(onSelect).toHaveBeenCalledWith(articles[0]);
  });

  it("calls onSelect on Enter/Space when a row has focus", () => {
    const onSelect = vi.fn();
    renderLedger({ onSelect });
    const row = bodyRows()[0];
    row.focus();
    row.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
    expect(onSelect).toHaveBeenCalledWith(articles[0]);
  });

  it("does not trigger row selection when the title link is clicked", async () => {
    const user = userEvent.setup();
    const onSelect = vi.fn();
    renderLedger({ onSelect });
    await user.click(screen.getByRole("link", { name: "Heat Complaint" }));
    expect(onSelect).not.toHaveBeenCalled();
  });

  it("links each article title to its detail page", () => {
    renderLedger();
    expect(screen.getByRole("link", { name: "Heat Complaint" })).toHaveAttribute("href", "/articles/KA-200");
  });
});
