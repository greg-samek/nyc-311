import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { NotFound } from "../src/routes/NotFound";

describe("NotFound", () => {
  it("shows a not-found message and a link back to intake", () => {
    render(
      <MemoryRouter>
        <NotFound />
      </MemoryRouter>,
    );
    expect(screen.getByText("That page isn't in the system.")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Back to intake" })).toHaveAttribute("href", "/");
  });
});
