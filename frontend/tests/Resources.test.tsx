import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { Resources } from "../src/components/Resources";
import type { SearchHit } from "../src/api";

const hit: SearchHit = {
  ka_number: "KA-100",
  title: "Noise Complaint",
  category: "Noise",
  subcategories: ["Loud Music"],
  agency: "NYPD",
  distance: 0.1,
  rank: 1,
};

function renderWithRouter(selected: SearchHit | null) {
  return render(
    <MemoryRouter>
      <Resources selected={selected} />
    </MemoryRouter>,
  );
}

describe("Resources", () => {
  it("shows generic city resources when nothing is selected", () => {
    renderWithRouter(null);
    expect(screen.getByText("Call 311")).toBeInTheDocument();
    expect(screen.getByText("portal.311.nyc.gov")).toBeInTheDocument();
    expect(screen.getByText("NYC ID / Access NYC")).toBeInTheDocument();
    expect(screen.getByText("Emergency: 911")).toBeInTheDocument();
  });

  it("shows article-specific resources once a hit is selected", () => {
    renderWithRouter(hit);
    expect(screen.getByText("Read the KA-100 article")).toBeInTheDocument();
    expect(screen.getByText("Call NYPD directly")).toBeInTheDocument();
    expect(screen.getAllByText(/noise complaint/)).toHaveLength(2);

    const link = screen.getByRole("link", { name: "view article →" });
    expect(link).toHaveAttribute("href", "/articles/KA-100");
  });

  it("still renders the tracking and legal-aid items when a hit is selected", () => {
    renderWithRouter(hit);
    expect(screen.getByText("Track your ticket online")).toBeInTheDocument();
    expect(screen.getByText("Get free legal help")).toBeInTheDocument();
  });
});
