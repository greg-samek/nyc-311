import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { MatchedTickets } from "../src/components/MatchedTickets";
import type { SearchHit } from "../src/api";

const hits: SearchHit[] = [
  {
    ka_number: "KA-100",
    title: "Noise Complaint",
    category: "Noise",
    subcategories: ["Loud Music", "Construction"],
    agency: "NYPD",
    distance: 0.1,
    rank: 1,
  },
  {
    ka_number: "KA-200",
    title: "Heat Complaint",
    category: "Housing",
    subcategories: ["Heat/Hot Water"],
    agency: "HPD",
    distance: 0.3,
    rank: 2,
  },
];

function renderWithRouter(ui: React.ReactElement) {
  return render(<MemoryRouter>{ui}</MemoryRouter>);
}

describe("MatchedTickets", () => {
  it("shows an empty-state message when there are no hits", () => {
    renderWithRouter(<MatchedTickets hits={[]} selectedKa={null} onRoute={vi.fn()} />);
    expect(screen.getByText("No match yet")).toBeInTheDocument();
  });

  it("renders a card per hit with agency, category, and subcategories", () => {
    renderWithRouter(<MatchedTickets hits={hits} selectedKa={null} onRoute={vi.fn()} />);
    expect(screen.getByText("KA-100")).toBeInTheDocument();
    expect(screen.getByText("→ NYPD")).toBeInTheDocument();
    expect(screen.getByText("Loud Music, Construction")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Noise Complaint" })).toHaveAttribute("href", "/articles/KA-100");
  });

  it("labels the selected hit's button 'Selected' and others 'Route here'", () => {
    renderWithRouter(<MatchedTickets hits={hits} selectedKa="KA-100" onRoute={vi.fn()} />);
    expect(screen.getByRole("button", { name: "Selected" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Route here" })).toBeInTheDocument();
  });

  it("calls onRoute with the clicked hit", async () => {
    const user = userEvent.setup();
    const onRoute = vi.fn();
    renderWithRouter(<MatchedTickets hits={hits} selectedKa={null} onRoute={onRoute} />);
    await user.click(screen.getAllByRole("button", { name: "Route here" })[0]);
    expect(onRoute).toHaveBeenCalledWith(hits[0]);
  });
});
